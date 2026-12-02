#include "ayolo_train.h"

#include "cuda.h"
#include "detect_layer.h"
#include "map.h"
#include "option_list.h"
#include "optimizer.h"
#include "proto_layer.h"
#include "stb_image.h"   // declarations only (stbi_info): src/image.c holds the implementation
#include "utils.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// The training driver of [detect] nets on the AYOLO_DATA loader (.planmcp/spec-m2d2-model-train.md; the contract of every function is in
// ayolo_train.h). Compiled without fast-math (Makefile).

void (*ayt_hook)(const char *point, size_t batch, void *arg) = 0;

#define AYT_MAGIC "AYST0001"
#define AYT_MARK 0x01020304u
#define AYT_HEADER 80

// ---------------------------------------------------------------- messages
static int ayt_fail(char *err, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static int ayt_fail(char *err, size_t n, const char *fmt, ...)
{
    va_list ap;
    if (err && n) {
        va_start(ap, fmt);
        vsnprintf(err, n, fmt, ap);
        va_end(ap);
    }
    return -1;
}

// ---------------------------------------------------------------- keys, arguments, counts
int ayt_parse_int(const char *s, long lo, long hi, long *out)
{
    long v = 0;
    const char *p;
    if (!s || !s[0]) return -1;
    for (p = s; *p; ++p) {
        int d = *p - '0';
        if (d < 0 || d > 9) return -1;
        if (v > (LONG_MAX - d) / 10) return -1;
        v = v * 10 + d;
    }
    if (v < lo || v > hi) return -1;
    *out = v;
    return 0;
}

double ayt_mosaic_for_batch(double m, size_t b, size_t max_batches, long close)
{
    if (close > 0 && (long long)b > (long long)max_batches - (long long)close) return 0;
    return m;
}

double ayt_net_params(network *net)
{
    double p = 0;
    int i;
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        if (l->type == CONVOLUTIONAL) p += (double)l->nweights + l->n + (l->batch_normalize ? l->n : 0);
    }
    return p;
}

double ayt_net_gflops(network *net)
{
    double m = 0;
    int i;
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        if (l->type == CONVOLUTIONAL) m += (double)l->nweights * l->out_h * l->out_w;
    }
    return 2 * m / 1e9;
}

int ayt_params_read(list *options, int plane, ayolo_params *P, char *err, size_t n)
{
    if (ayolo_params_read(options, P, err, n)) return -1;
    if (plane && !option_find(options, "area_thr")) P->area_thr = 0.01f;
    return 0;
}

// an integer key of the data cfg: absent = def, else strictly an integer from lo to hi
static int ayt_key(list *options, const char *key, long def, long lo, long hi, int *out, char *err, size_t n)
{
    char *s = option_find(options, (char *)key);
    long v = def;
    if (s && ayt_parse_int(s, lo, hi, &v)) return ayt_fail(err, n, "%s must be an integer from %ld to %ld", key, lo, hi);
    *out = (int)v;
    return 0;
}

int ayt_run_init(ayt_run *r, network *net, list *options, char *err, size_t n)
{
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    long def_threads = cores < 1 ? 1 : (cores > 32 ? 32 : cores);
    int i, head = -1, proto = -1;
    char *s;
    memset(r, 0, sizeof *r);
    for (i = 0; i < net->n; ++i) {
        if (net->layers[i].type == PROTO && proto < 0) proto = i;
        if (net->layers[i].type != DETECT) continue;
        if (head >= 0 && net->layers[i].max_boxes != net->layers[head].max_boxes) return ayt_fail(err, n, "the [detect] layers have different max");
        if (head < 0) head = i;
    }
    if (head < 0) return ayt_fail(err, n, "the net has no [detect] layer");
    r->w = net->w;
    r->h = net->h;
    r->num_boxes = net->layers[head].max_boxes;
    r->max_batches = net->max_batches;
    r->plane = proto >= 0;
    r->plane_first = proto >= 0 && net->layers[proto].truth_offset < net->layers[head].truth_offset;
    if (net->batch < 1 || net->subdivisions < 1 || (long long)net->batch * net->subdivisions > INT_MAX) return ayt_fail(err, n, "batch and subdivisions must be positive");
    r->imgs = net->batch * net->subdivisions;
    if (r->max_batches < 1) return ayt_fail(err, n, "max_batches must be at least 1");
    // ay_first = (batch - 1) * imgs is an int
    if ((long long)r->max_batches * r->imgs > INT_MAX) return ayt_fail(err, n, "max_batches * batch exceeds 2^31 - 1 images");
    if (!option_find(options, "classes")) return ayt_fail(err, n, "the data cfg has no key classes");
    if (ayt_key(options, "classes", 0, 1, INT_MAX, &r->classes, err, n)) return -1;
    if (ayt_key(options, "seed", 1, 0, INT_MAX, &r->seed, err, n)) return -1;
    if (ayt_key(options, "threads", def_threads, 1, 256, &r->threads, err, n)) return -1;
    if (r->threads > r->imgs) r->threads = r->imgs;
    if (ayt_key(options, "save_every", 1000, 0, INT_MAX, &r->save_every, err, n)) return -1;
    if (ayt_key(options, "log_every", 100, 1, INT_MAX, &r->log_every, err, n)) return -1;
    if (ayt_key(options, "close_mosaic", 0, 0, r->max_batches, &r->close_mosaic, err, n)) return -1;
    if (ayt_key(options, "val_every", 0, 0, INT_MAX, &r->val_every, err, n)) return -1;
    if (ayt_key(options, "valid_max", 500, 0, INT_MAX, &r->valid_max, err, n)) return -1;
    s = option_find(options, "iou_type");
    if (s && strcmp(s, "bbox") && strcmp(s, "segm")) return ayt_fail(err, n, "iou_type %s must be bbox or segm", s);
    r->segm = s && !strcmp(s, "segm");
    if (ayt_key(options, "mask_maxdets", 100, 1, INT_MAX, &r->mask_maxdets, err, n)) return -1;
    return ayt_params_read(options, r->plane, &r->params, err, n);
}

load_args ayt_batch_args(const ayt_run *r, size_t batch)
{
    load_args a;
    memset(&a, 0, sizeof a);
    a.type = AYOLO_DATA;
    a.threads = r->threads;
    a.paths = r->paths;
    a.n = r->imgs;
    a.m = r->m;
    a.w = r->w;
    a.h = r->h;
    a.classes = r->classes;
    a.num_boxes = r->num_boxes;
    a.ay_labels = r->labels;
    a.ay = r->params;
    a.ay.mosaic = (float)ayt_mosaic_for_batch(r->params.mosaic, batch, (size_t)r->max_batches, r->close_mosaic);
    a.ay_seed = (unsigned long long)r->seed;
    a.ay_first = (int)((batch - 1) * (size_t)r->imgs);
    a.ay_plane = r->plane;
    a.ay_plane_first = r->plane_first;
    return a;
}

// ---------------------------------------------------------------- the saved tensors of a net
// In layer order, in layer_tensors order, layers with dontsave left out (what save_weights writes), with the Adam moments that
// layer_tensor does not carry. Only [convolutional] layers may have saved tensors (spec D10).
typedef struct {
    layer *l;
    int k;                                  // index in layer_tensors of the layer (and so in l->ema)
    layer_tensor t;
    float *m, *v, *m_gpu, *v_gpu;
} ayt_tensor;

static int ayt_tensor_list(network *net, ayt_tensor **out, char *err, size_t n)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    ayt_tensor *list = 0;
    int i, k, count = 0, cap = 0;
    *out = 0;
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        int nt = layer_tensors(l, t, LAYER_TENSOR_MAX);
        if (!nt || l->dontsave) continue;
        if (l->type != CONVOLUTIONAL) {
            free(list);
            return ayt_fail(err, n, "layer %d has saved tensors and is not [convolutional]", i);
        }
        for (k = 0; k < nt; ++k) {
            ayt_tensor x;
            memset(&x, 0, sizeof x);
            x.l = l;
            x.k = k;
            x.t = t[k];
            if (!strcmp(t[k].name, "weights")) {
                x.m = l->m;
                x.v = l->v;
            } else if (!strcmp(t[k].name, "biases")) {
                x.m = l->bias_m;
                x.v = l->bias_v;
            } else if (!strcmp(t[k].name, "scales")) {
                x.m = l->scale_m;
                x.v = l->scale_v;
            }
#ifdef GPU
            if (!strcmp(t[k].name, "weights")) {
                x.m_gpu = l->m_gpu;
                x.v_gpu = l->v_gpu;
            } else if (!strcmp(t[k].name, "biases")) {
                x.m_gpu = l->bias_m_gpu;
                x.v_gpu = l->bias_v_gpu;
            } else if (!strcmp(t[k].name, "scales")) {
                x.m_gpu = l->scale_m_gpu;
                x.v_gpu = l->scale_v_gpu;
            }
#endif
            if (count == cap) {
                cap = cap ? 2 * cap : 256;
                list = realloc(list, (size_t)cap * sizeof *list);
                if (!list) return ayt_fail(err, n, "out of memory");
            }
            list[count++] = x;
        }
    }
    *out = list;
    return count;
}

static size_t ayt_state_bytes(const ayt_tensor *t, int nt, int ema, int moments)
{
    size_t len = AYT_HEADER + 8 * (size_t)nt + 8;
    int k;
    for (k = 0; k < nt; ++k) {
        size_t b = 4 * t[k].t.n;
        len += b;
        if (ema) len += b;
        if (moments && t[k].t.g) len += 2 * b;
    }
    return len;
}

long ayt_state_size(network *net)
{
    ayt_tensor *t;
    char err[256];
    int nt = ayt_tensor_list(net, &t, err, sizeof err);
    size_t len;
    if (nt < 0) return -1;
    len = ayt_state_bytes(t, nt, net->ema > 0, net->adam || net->adamw);
    free(t);
    return (long)len;
}

// the host copy of a tensor (host pointer h, device pointer d of a GPU net)
static void ayt_pull(network *net, const float *h, float *d, float *buf, size_t n)
{
#ifdef GPU
    if (net->gpu_index >= 0) {
        cuda_set_device(net->gpu_index);
        cuda_pull_array(d, buf, n);
        return;
    }
#endif
    (void)net;
    (void)d;
    memcpy(buf, h, n * sizeof(float));
}

static void ayt_push(network *net, float *h, float *d, const void *bytes, size_t n)
{
    if (h) memcpy(h, bytes, n * sizeof(float));
#ifdef GPU
    if (net->gpu_index >= 0) {
        float *buf = malloc(n * sizeof(float));
        if (!buf) error("ayt: out of memory");
        memcpy(buf, bytes, n * sizeof(float));
        cuda_set_device(net->gpu_index);
        cuda_push_array(d, buf, n);
        free(buf);
    }
#endif
    (void)net;
    (void)d;
}

static uint64_t ayt_fnv(uint64_t h, const void *p, size_t n)
{
    const unsigned char *s = p;
    size_t i;
    for (i = 0; i < n; ++i) {
        h ^= s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    FILE *f;
    uint64_t sum;
    int bad;
} ayt_writer;

static void ayt_put(ayt_writer *w, const void *p, size_t n)
{
    w->sum = ayt_fnv(w->sum, p, n);
    if (fwrite(p, 1, n, w->f) != n) w->bad = 1;
}

static void ayt_put32(ayt_writer *w, uint32_t v) { ayt_put(w, &v, 4); }
static void ayt_put64(ayt_writer *w, uint64_t v) { ayt_put(w, &v, 8); }

int ayt_state_save(network *net, const char *path, const ayt_meta *m, char *err, size_t n)
{
    ayt_tensor *t;
    ayt_writer w;
    float *buf = 0;
    size_t max = 1;
    int k, nt, ema = net->ema > 0, moments = net->adam || net->adamw;
    uint32_t imgs = (uint32_t)(net->batch * net->subdivisions);
    nt = ayt_tensor_list(net, &t, err, n);
    if (nt < 0) return -1;
    for (k = 0; k < nt; ++k) {
        if (t[k].t.n > max) max = t[k].t.n;
        if (ema && !(t[k].l->ema
#ifdef GPU
                     || t[k].l->ema_gpu
#endif
                     )) {
            free(t);
            return ayt_fail(err, n, "%s: the net sets ema but has no shadow", path);
        }
    }
    w.f = fopen(path, "wb");
    w.sum = 14695981039346656037ULL;
    w.bad = 0;
    if (!w.f) {
        free(t);
        return ayt_fail(err, n, "%s: cannot open for writing: %s", path, strerror(errno));
    }
    buf = malloc(max * sizeof(float));
    if (!buf) error("ayt: out of memory");
    ayt_put(&w, AYT_MAGIC, 8);
    ayt_put32(&w, AYT_MARK);
    ayt_put32(&w, (ema ? 1u : 0u) | (moments ? 2u : 0u));
    ayt_put64(&w, m->batch);
    ayt_put64(&w, (uint64_t)*net->seen);
    ayt_put64(&w, (uint64_t)*net->t);
    ayt_put64(&w, m->seed);
    ayt_put32(&w, imgs);
    ayt_put32(&w, (uint32_t)nt);
    ayt_put(&w, &m->avg_loss, 8);
    ayt_put(&w, &m->best_ap, 8);
    ayt_put64(&w, m->best_batch);
    for (k = 0; k < nt; ++k) ayt_put64(&w, (uint64_t)t[k].t.n);
    for (k = 0; k < nt; ++k) {
        size_t c = t[k].t.n, bytes = c * sizeof(float);
        ayt_pull(net, t[k].t.p, t[k].t.p_gpu, buf, c);
        ayt_put(&w, buf, bytes);
        if (ema) {
            float *h = t[k].l->ema ? t[k].l->ema[t[k].k] : 0, *d = 0;
#ifdef GPU
            d = t[k].l->ema_gpu ? t[k].l->ema_gpu[t[k].k] : 0;
#endif
            ayt_pull(net, h, d, buf, c);
            ayt_put(&w, buf, bytes);
        }
        if (moments && t[k].t.g) {
            ayt_pull(net, t[k].m, t[k].m_gpu, buf, c);
            ayt_put(&w, buf, bytes);
            ayt_pull(net, t[k].v, t[k].v_gpu, buf, c);
            ayt_put(&w, buf, bytes);
        }
    }
    {
        uint64_t sum = w.sum;
        ayt_put64(&w, sum);
    }
    free(buf);
    free(t);
    if (fflush(w.f)) w.bad = 1;
    if (fclose(w.f)) w.bad = 1;
    if (w.bad) return ayt_fail(err, n, "%s: write error: %s", path, strerror(errno));
    return 0;
}

static uint32_t ayt_get32(const unsigned char *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t ayt_get64(const unsigned char *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

// every check before the first byte of the net is touched
static int ayt_state_check(network *net, const char *path, const unsigned char *b, size_t len, const ayt_tensor *t, int nt, uint64_t seed, char *err, size_t n)
{
    uint32_t flags, imgs, ntensors, net_imgs = (uint32_t)(net->batch * net->subdivisions);
    uint64_t batch, seen, file_seed;
    int k, ema = net->ema > 0, moments = net->adam || net->adamw;
    size_t want;
    if (len < 8) return ayt_fail(err, n, "%s: truncated", path);
    if (memcmp(b, AYT_MAGIC, 8)) return ayt_fail(err, n, "%s: bad magic", path);
    if (len < 12) return ayt_fail(err, n, "%s: truncated", path);
    if (ayt_get32(b + 8) != AYT_MARK) return ayt_fail(err, n, "%s: byte order", path);
    if (len < AYT_HEADER + 8) return ayt_fail(err, n, "%s: truncated", path);
    flags = ayt_get32(b + 12);
    batch = ayt_get64(b + 16);
    seen = ayt_get64(b + 24);
    file_seed = ayt_get64(b + 40);
    imgs = ayt_get32(b + 48);
    ntensors = ayt_get32(b + 52);
    if (ntensors != (uint32_t)nt) return ayt_fail(err, n, "%s: tensor count %u, the net has %d (another cfg?)", path, ntensors, nt);
    if (len < AYT_HEADER + 8 * (size_t)nt + 8) return ayt_fail(err, n, "%s: truncated", path);
    for (k = 0; k < nt; ++k) {
        uint64_t c = ayt_get64(b + AYT_HEADER + 8 * (size_t)k);
        if (c != (uint64_t)t[k].t.n) return ayt_fail(err, n, "%s: tensor %d has %llu values, the net has %zu", path, k, (unsigned long long)c, t[k].t.n);
    }
    if ((flags & 1) && !ema) return ayt_fail(err, n, "%s: the state has an EMA but the net does not set ema", path);
    if (!(flags & 1) && ema) return ayt_fail(err, n, "%s: the state has no EMA but the net sets ema", path);
    if (!(flags & 2) != !moments) return ayt_fail(err, n, "%s: the state has %s moments, the net %s adam or adamw", path, (flags & 2) ? "Adam" : "no", moments ? "sets" : "does not set");
    want = ayt_state_bytes(t, nt, ema, moments);
    if (len < want) return ayt_fail(err, n, "%s: truncated", path);
    if (len > want) return ayt_fail(err, n, "%s: %zu bytes, expected %zu", path, len, want);
    if (ayt_fnv(14695981039346656037ULL, b, len - 8) != ayt_get64(b + len - 8)) return ayt_fail(err, n, "%s: checksum mismatch", path);
    if (flags & ~3u) return ayt_fail(err, n, "%s: unknown flags %u", path, flags);
    if (imgs != net_imgs) return ayt_fail(err, n, "%s: batch size imgs %u, the net has %u", path, imgs, net_imgs);
    if (batch > UINT64_MAX / imgs || seen != batch * imgs) return ayt_fail(err, n, "%s: seen %llu is not batch * imgs", path, (unsigned long long)seen);
    if (file_seed != seed) return ayt_fail(err, n, "%s: seed %llu, the data cfg says %llu", path, (unsigned long long)file_seed, (unsigned long long)seed);
    if (ayt_get64(b + 32) > INT_MAX) return ayt_fail(err, n, "%s: update count %llu is out of range", path, (unsigned long long)ayt_get64(b + 32));
    return 0;
}

int ayt_state_load(network *net, const char *path, ayt_meta *m, char *err, size_t n)
{
    ayt_tensor *t = 0;
    unsigned char *b = 0;
    FILE *f;
    long len;
    size_t at;
    int k, nt, ema = net->ema > 0, moments = net->adam || net->adamw, rc = -1;
    f = fopen(path, "rb");
    if (!f) return ayt_fail(err, n, "%s: cannot open", path);
    if (fseek(f, 0, SEEK_END) || (len = ftell(f)) < 0 || fseek(f, 0, SEEK_SET)) {
        fclose(f);
        return ayt_fail(err, n, "%s: cannot open", path);
    }
    b = malloc(len ? (size_t)len : 1);
    if (!b) {
        fclose(f);
        return ayt_fail(err, n, "%s: out of memory", path);
    }
    if (fread(b, 1, (size_t)len, f) != (size_t)len) {
        fclose(f);
        free(b);
        return ayt_fail(err, n, "%s: truncated", path);
    }
    fclose(f);
    nt = ayt_tensor_list(net, &t, err, n);
    if (nt >= 0 && ayt_state_check(net, path, b, (size_t)len, t, nt, m->seed, err, n) == 0) {
        m->flags = ayt_get32(b + 12);
        m->batch = ayt_get64(b + 16);
        m->seen = ayt_get64(b + 24);
        m->t = ayt_get64(b + 32);
        m->seed = ayt_get64(b + 40);
        m->imgs = ayt_get32(b + 48);
        m->ntensors = ayt_get32(b + 52);
        memcpy(&m->avg_loss, b + 56, 8);
        memcpy(&m->best_ap, b + 64, 8);
        m->best_batch = ayt_get64(b + 72);
        at = AYT_HEADER + 8 * (size_t)nt;
        for (k = 0; k < nt; ++k) {
            size_t c = t[k].t.n, bytes = c * sizeof(float);
            ayt_push(net, t[k].t.p, t[k].t.p_gpu, b + at, c);
            at += bytes;
            if (ema) {
                float *h = t[k].l->ema ? t[k].l->ema[t[k].k] : 0, *d = 0;
#ifdef GPU
                d = t[k].l->ema_gpu ? t[k].l->ema_gpu[t[k].k] : 0;
#endif
                ayt_push(net, h, d, b + at, c);
                at += bytes;
            }
            if (moments && t[k].t.g) {
                ayt_push(net, t[k].m, t[k].m_gpu, b + at, c);
                at += bytes;
                ayt_push(net, t[k].v, t[k].v_gpu, b + at, c);
                at += bytes;
            }
        }
        *net->seen = (size_t)m->seen;
        *net->t = (int)m->t;
        rc = 0;
    }
    free(t);
    free(b);
    return rc;
}

// ---------------------------------------------------------------- commit
static long ayt_file_size(const char *path)
{
    struct stat sb;
    if (stat(path, &sb)) return 0;
    return (long)sb.st_size;
}

int ayt_commit(const char *tmp, const char *final, long expected, char *err, size_t n)
{
    long got = ayt_file_size(tmp);
    int fd;
    if (got != expected) {
        unlink(tmp);
        return ayt_fail(err, n, "%s: wrote %ld bytes, expected %ld", final, got, expected);
    }
    fd = open(tmp, O_RDONLY);
    if (fd < 0 || fsync(fd)) {
        ayt_fail(err, n, "%s: cannot sync: %s", tmp, strerror(errno));
        if (fd >= 0) close(fd);
        unlink(tmp);
        return -1;
    }
    close(fd);
    if (rename(tmp, final)) {
        ayt_fail(err, n, "%s: cannot rename %s: %s", final, tmp, strerror(errno));
        unlink(tmp);
        return -1;
    }
    // the rename is on the disk only once the directory is: best effort (a file system that cannot sync a directory keeps the old name)
    {
        char dir[PATH_MAX], *slash;
        snprintf(dir, sizeof dir, "%s", final);
        slash = strrchr(dir, '/');
        if (!slash) snprintf(dir, sizeof dir, ".");
        else if (slash == dir) slash[1] = 0;
        else *slash = 0;
        fd = open(dir, O_RDONLY);
        if (fd >= 0) {
            fsync(fd);
            close(fd);
        }
    }
    return 0;
}

// ---------------------------------------------------------------- text files
// the whole file with a NUL after it, or NULL
static char *ayt_slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b = 0;
    long n;
    if (!f) return 0;
    if (!fseek(f, 0, SEEK_END) && (n = ftell(f)) >= 0 && !fseek(f, 0, SEEK_SET)) {
        b = malloc((size_t)n + 1);
        if (b && fread(b, 1, (size_t)n, f) != (size_t)n) {
            free(b);
            b = 0;
        } else if (b) {
            b[n] = 0;
            if (len) *len = (size_t)n;
        }
    }
    fclose(f);
    return b;
}

static int ayt_int_cmp(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return x < y ? -1 : x > y;
}

// the leading decimal integer of a line, ended by a TAB or the end of the line
static int ayt_line_id(const char *s, const char *e)
{
    long v = 0;
    const char *p = s;
    while (p < e && *p >= '0' && *p <= '9' && v <= INT_MAX) v = 10 * v + (*p++ - '0');
    if (p == s || (p < e && *p != '\t') || v > INT_MAX) return -1;
    return (int)v;
}

int ayt_subset_gt(const char *gt, const int *ids, int nids, const char *out, char *err, size_t n)
{
    size_t len = 0;
    char *b = ayt_slurp(gt, &len), *p, *end;
    char **line = 0;
    size_t *llen = 0, nl = 0, cap = 0;
    int *want = 0, *found = 0, nw = 0, i, rc = -1, ver;
    long NI, NC, NA, k, ki = 0, ka = 0;
    FILE *f = 0;
    if (!b) return ayt_fail(err, n, "%s: cannot open", gt);
    if (nids <= 0) {
        free(b);
        return ayt_fail(err, n, "%s: no image to keep", gt);
    }
    end = b + len;
    for (p = b; p < end;) {
        char *e = memchr(p, '\n', (size_t)(end - p));
        if (!e) e = end;
        if (nl == cap) {
            cap = cap ? 2 * cap : 1024;
            line = realloc(line, cap * sizeof *line);
            llen = realloc(llen, cap * sizeof *llen);
            if (!line || !llen) error("ayt: out of memory");
        }
        line[nl] = p;
        llen[nl] = (size_t)(e - p);
        ++nl;
        p = e + 1;
    }
    {
        char head[128];
        int used = 0;
        if (nl == 0 || llen[0] >= sizeof head) goto bad;
        memcpy(head, line[0], llen[0]);
        head[llen[0]] = 0;
        if (sscanf(head, "MAPGT\t%d\t%ld\t%ld\t%ld%n", &ver, &NI, &NC, &NA, &used) != 4 || head[used] || (ver != 1 && ver != 2)) goto bad;
        if (NI < 0 || NC < 0 || NA < 0 || (size_t)NI > nl || (size_t)NC > nl || (size_t)NA > nl || (size_t)(1 + NI + NC + NA) != nl) goto bad;
    }
    want = malloc((size_t)nids * sizeof *want);
    if (!want) error("ayt: out of memory");
    memcpy(want, ids, (size_t)nids * sizeof *want);
    qsort(want, (size_t)nids, sizeof *want, ayt_int_cmp);
    for (i = 0; i < nids; ++i)
        if (!nw || want[nw - 1] != want[i]) want[nw++] = want[i];
    found = calloc((size_t)nw, sizeof *found);
    if (!found) error("ayt: out of memory");
    for (k = 0; k < NI; ++k) {
        int id = ayt_line_id(line[1 + k], line[1 + k] + llen[1 + k]);
        int *hit;
        if (id < 0) goto bad;
        hit = bsearch(&id, want, (size_t)nw, sizeof *want, ayt_int_cmp);
        if (hit) {
            if (!found[hit - want]) ++ki;
            found[hit - want] = 1;
        }
    }
    for (i = 0; i < nw; ++i) {
        if (!found[i]) {
            ayt_fail(err, n, "%s: image id %d is not in the file", gt, want[i]);
            goto done;
        }
    }
    for (k = 0; k < NA; ++k) {
        size_t at = (size_t)(1 + NI + NC + k);
        int id = ayt_line_id(line[at], line[at] + llen[at]);
        if (id < 0) goto bad;
        if (bsearch(&id, want, (size_t)nw, sizeof *want, ayt_int_cmp)) ++ka;
    }
    if (!out) {   // the check only
        rc = 0;
        goto done;
    }
    f = fopen(out, "wb");
    if (!f) {
        ayt_fail(err, n, "%s: cannot open for writing: %s", out, strerror(errno));
        goto done;
    }
    fprintf(f, "MAPGT\t%d\t%ld\t%ld\t%ld\n", ver, ki, NC, ka);
    for (k = 1; k < (long)nl; ++k) {
        if (k <= NI || k > NI + NC) {   // an image or an annotation line: kept when its image is
            int id = ayt_line_id(line[k], line[k] + llen[k]);
            if (!bsearch(&id, want, (size_t)nw, sizeof *want, ayt_int_cmp)) continue;
        }
        fwrite(line[k], 1, llen[k], f);
        fputc('\n', f);
    }
    if (ferror(f) | fclose(f)) {
        ayt_fail(err, n, "%s: write error", out);
        unlink(out);
        goto done;
    }
    rc = 0;
    goto done;
bad:
    ayt_fail(err, n, "%s: not a ground-truth TSV (MAPGT header and line counts)", gt);
done:
    free(want);
    free(found);
    free(line);
    free(llen);
    free(b);
    return rc;
}

// ---------------------------------------------------------------- check (spec D22)
static int ayt_can_open(const char *path)
{
    FILE *f = fopen(path, "rb");   // file_error and load_image_stb exit with status 0: probe first
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void ayt_problem(FILE *errf, int *problems, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void ayt_problem(FILE *errf, int *problems, const char *fmt, ...)
{
    va_list ap;
    if (++*problems > 20) return;
    fputs("check: ", errf);
    va_start(ap, fmt);
    vfprintf(errf, fmt, ap);
    va_end(ap);
    fputc('\n', errf);
}

static const char *ayt_base_name(const char *path)
{
    const char *b = strrchr(path, '/');
    return b ? b + 1 : path;
}

int ayolo_check(const char *datacfg, FILE *out, FILE *errf)
{
    list *options, *plist;
    char *train, *packed, *classes, **paths = 0, **first = 0;
    ayolo_labels *L = 0;
    char err[512];
    long cls = 0;
    int ni, nc, no, segm, m, i, problems = 0, listed = 0, rc = 1;
    if (!ayt_can_open(datacfg)) {
        fprintf(errf, "check: cannot open %s\n", datacfg);
        return 1;
    }
    options = read_data_cfg((char *)datacfg);
    train = option_find(options, "train");
    packed = option_find(options, "packed");
    classes = option_find(options, "classes");
    if (!train || !packed) {
        fprintf(errf, "check: %s has no key %s\n", datacfg, train ? "packed" : "train");
        return 1;
    }
    if (!ayt_can_open(packed)) {
        fprintf(errf, "check: cannot open %s\n", packed);
        return 1;
    }
    if (ayolo_labels_read(packed, &L, err, sizeof err)) {
        fprintf(errf, "check: %s\n", err);
        return 1;
    }
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    if (classes && ayt_parse_int(classes, 1, INT_MAX, &cls)) {
        fprintf(errf, "check: classes must be an integer from 1 to %d\n", INT_MAX);
        goto done;
    }
    if (classes && cls != nc) {
        fprintf(errf, "check: classes: data %ld, packed file %d\n", cls, nc);
        goto done;
    }
    if (!ayt_can_open(train)) {
        fprintf(errf, "check: cannot open %s\n", train);
        goto done;
    }
    plist = get_paths(train);
    m = plist->size;
    if (m <= 0) {
        fprintf(errf, "check: the list %s holds no image\n", train);
        free_list(plist);
        goto done;
    }
    paths = (char **)list_to_array(plist);
    free_list(plist);
    first = calloc(ni > 0 ? (size_t)ni : 1, sizeof *first);   // the first path that used each packed image
    if (!first) error("ayt: out of memory");
    for (i = 0; i < m; ++i) {
        const char *p = paths[i], *name;
        int w, h, c, idx, pw, ph, f0, no0;
        if (!ayt_can_open(p)) {
            ayt_problem(errf, &problems, "cannot open %s", p);
        } else if (!stbi_info(p, &w, &h, &c)) {
            ayt_problem(errf, &problems, "%s: cannot read the image header", p);
        } else if ((idx = ayolo_labels_find(L, ayt_base_name(p))) < 0) {
            ayt_problem(errf, &problems, "%s: is not in the packed file", p);
        } else {
            ayolo_labels_image(L, idx, &name, &pw, &ph, &f0, &no0);
            if (w != pw || h != ph) {
                ayt_problem(errf, &problems, "%s: is %dx%d, the packed file says %dx%d", p, w, h, pw, ph);
            } else if (first[idx] && strcmp(first[idx], p)) {
                ayt_problem(errf, &problems, "%s: basename also used by %s", p, first[idx]);
            } else if (!first[idx]) {
                first[idx] = paths[i];
                ++listed;
            }
        }
    }
    if (problems) {
        fprintf(errf, "check: %d problems in %d images\n", problems, m);
    } else {
        if (out) {
            fprintf(out, "check: ok images=%d packed=%d unused=%d\n", m, ni, ni - listed);
            fflush(out);
        }
        rc = 0;
    }
    free_ptrs((void **)paths, m);
done:
    free(first);
    ayolo_labels_free(L);
    return rc;
}

// ---------------------------------------------------------------- the net the packed driver and bench accept
static int ayt_net_check(network *net, char *err, size_t n)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    int i;
    if (net->layers[net->n - 1].type != DETECT) return ayt_fail(err, n, "the last layer is not a [detect] head");
    if (!(net->adam || net->adamw)) return ayt_fail(err, n, "the packed driver needs adam=1 or adamw=1");
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        if (l->type != CONVOLUTIONAL && layer_tensors(l, t, LAYER_TENSOR_MAX) > 0)
            return ayt_fail(err, n, "layer %d: only [convolutional] layers may have saved tensors (the state holds the moments of no other)", i);
        if (l->type == DETECT && l->random) return ayt_fail(err, n, "[detect] random=1 (multi-scale) is not supported");
    }
    return 0;
}

// what the loader needs from the net and the packed file; the net's truth row must be the loader's row
static int ayt_check_data(network *net, const ayt_run *r, const ayolo_labels *L, char *err, size_t n)
{
    int ni, nc, no, segm, i, wp = 0, hp = 0, plane_floats, box_floats = 5 * r->num_boxes;
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    if (r->classes != nc) return ayt_fail(err, n, "classes: data %d, packed file %d", r->classes, nc);
    for (i = 0; i < net->n; ++i)
        if (net->layers[i].type == DETECT && net->layers[i].classes != r->classes) return ayt_fail(err, n, "classes: data %d, net %d", r->classes, net->layers[i].classes);
    if (r->plane && !segm) return ayt_fail(err, n, "the net has a plane, the packed file has no polygons");
    if (r->params.mosaic > 0 && (r->w != r->h || (r->w & 1))) return ayt_fail(err, n, "mosaic needs a square net of even side, this one is %dx%d", r->w, r->h);
    if (r->plane && mask_plane_size(r->w, r->h, &wp, &hp)) return ayt_fail(err, n, "the net size %dx%d is not a multiple of 4, the plane needs it", r->w, r->h);
    plane_floats = r->plane ? wp * hp : 0;
    if (net->truths != box_floats + plane_floats) return ayt_fail(err, n, "the net reads %d truth floats per image, a sample has %d", net->truths, box_floats + plane_floats);
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        int want = l->type == DETECT ? (r->plane_first ? plane_floats : 0) : l->type == PROTO ? (r->plane_first ? 0 : box_floats) : -1;
        if (want >= 0 && (l->truth_offset != want || l->truth_stride != net->truths))
            return ayt_fail(err, n, "layer %d reads the truth row at %d, a sample puts its block at %d", i, l->truth_offset, want);
    }
    return 0;
}

// the strip of darknet's cfg reader: every space, tab, CR and LF removed
static void ayt_squeeze(char *s)
{
    char *d = s;
    for (; *s; ++s)
        if (*s != ' ' && *s != '\t' && *s != '\n' && *s != '\r') *d++ = *s;
    *d = 0;
}

// dst = the net cfg with batch=1 and subdivisions=1 (for the validation child and the loader benchmark: parse_network_cfg allocates at the
// cfg's batch). *batch and *subdivisions (when not NULL) get the values of src.
static int ayt_batch1_cfg(const char *src, const char *dst, long *batch, long *subdivisions, char *err, size_t n)
{
    char *b = ayt_slurp(src, 0), *p, *e;
    long bt = 1, sd = 1;
    int in_net = 0;
    FILE *f;
    if (!b) return ayt_fail(err, n, "cannot open %s", src);
    f = fopen(dst, "wb");
    if (!f) {
        free(b);
        return ayt_fail(err, n, "cannot write %s: %s", dst, strerror(errno));
    }
    for (p = b; *p; p = e) {
        char *key;
        size_t len;
        e = strchr(p, '\n');
        len = e ? (size_t)(e - p) : strlen(p);
        e = e ? e + 1 : p + len;
        key = malloc(len + 1);
        if (!key) error("ayt: out of memory");
        memcpy(key, p, len);
        key[len] = 0;
        ayt_squeeze(key);
        if (key[0] == '[') {
            in_net = !strcmp(key, "[net]") || !strcmp(key, "[network]");
            fwrite(p, 1, len, f);
            fputc('\n', f);
            if (in_net) fputs("batch=1\nsubdivisions=1\n", f);
        } else if (in_net && !strncmp(key, "batch=", 6)) {
            bt = atol(key + 6);
        } else if (in_net && !strncmp(key, "subdivisions=", 13)) {
            sd = atol(key + 13);
        } else {
            fwrite(p, 1, len, f);
            fputc('\n', f);
        }
        free(key);
    }
    free(b);
    if (batch) *batch = bt;
    if (subdivisions) *subdivisions = sd;
    if (ferror(f) | fclose(f)) return ayt_fail(err, n, "%s: write error", dst);
    return 0;
}

// ---------------------------------------------------------------- the driver (spec D18 to D26)
// The guard of spec D11: load_image_stb ends the process with status 0 on a corrupt image, from a loader thread. Several loader threads can
// call exit() at the same moment, and exit() hands each registered handler to one thread only: a thread that finds none left ends the
// process with its own status while the first is still in the handler. So the handler is registered more often than there can be exiting
// threads (threads is at most 256) and never returns while a run is on: the first thread in prints and ends the process, the others wait.
#define AYT_GUARDS 300
static struct {
    int registered, running;
    size_t done;   // batches completed
    pthread_mutex_t lock;
} ayt_guard = {0, 0, 0, PTHREAD_MUTEX_INITIALIZER};

static void ayt_atexit(void)
{
    if (!ayt_guard.running) return;
    pthread_mutex_lock(&ayt_guard.lock);   // never unlocked: _exit ends every thread
    fflush(stdout);
    fprintf(stderr, "train: the process ended at batch %zu before the run was done\n", ayt_guard.done);
    fflush(stderr);
    _exit(1);
}

#define AYT_PATH 4096
#define AYT_LOG_HEADER "batch,epoch,loss,box,cls,mask,lr,mos,ips,wait,mem\n"
#define AYT_VAL_HEADER "batch,epoch,ap,ap50,secs,best\n"

typedef struct {
    const char *datacfg, *cfg, *self;
    int gpu;
    network *net;
    ayt_run run;
    ayolo_labels *labels;
    char *base, *backup;
    long weights_bytes;
    double heads;                    // layers with a cost: train_network's loss is the mean over them and the images
    size_t checkpoint;               // the batch of the last checkpoint of this run, 0 none
    double avg_loss, best_ap;
    size_t best_batch;
    FILE *log, *vlog;
    char state[AYT_PATH];
    // validation
    char *valid, *gt, *names, *mask_maxdets;
    int *val_ids, val_n;
    char **val_paths;
} ayt_job;

static int ayt_msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static int ayt_msg(const char *fmt, ...)
{
    va_list ap;
    fflush(stdout);
    fputs("train: ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
    return 1;
}

// <backup>/<base><suffix>
static void ayt_path(const ayt_job *J, char *out, const char *suffix) { snprintf(out, AYT_PATH, "%s/%s%s", J->backup, J->base, suffix); }

// the integer keys of the data cfg given with an empty value: darknet's reader drops such a line, which would silently take the default
static const char *const AYT_INT_KEYS[9] = {"classes", "seed", "threads", "save_every", "log_every", "close_mosaic", "val_every", "valid_max", "mask_maxdets"};
static const long AYT_INT_LO[9] = {1, 0, 1, 0, 1, 0, 0, 0, 1};

static int ayt_empty_keys(const char *datacfg)   // a bit per key of AYT_INT_KEYS
{
    char *b = ayt_slurp(datacfg, 0), *p, *e;
    int mask = 0, k;
    if (!b) return 0;
    for (p = b; p && *p; p = e) {
        e = strchr(p, '\n');
        if (e) *e++ = 0;
        ayt_squeeze(p);
        for (k = 0; k < 9; ++k) {
            size_t len = strlen(AYT_INT_KEYS[k]);
            if (!strncmp(p, AYT_INT_KEYS[k], len) && !strcmp(p + len, "=")) mask |= 1 << k;
        }
    }
    free(b);
    return mask;
}

static int ayt_empty_msg(int k, long max_batches)
{
    long hi = k == 2 ? 256 : k == 5 ? max_batches : INT_MAX;
    return ayt_msg("%s must be an integer from %ld to %ld", AYT_INT_KEYS[k], AYT_INT_LO[k], hi);
}

static int ayt_writable(const char *dir)
{
    char probe[AYT_PATH];
    int fd;
    snprintf(probe, sizeof probe, "%s/.ayt_probe_XXXXXX", dir);
    fd = mkstemp(probe);
    if (fd < 0) return 0;
    close(fd);
    unlink(probe);
    return 1;
}

static long ayt_weights_bytes(network *net)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    long len = 3 * (long)sizeof(int) + (long)sizeof(size_t);
    int i, k;
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        int nt;
        if (l->dontsave) continue;
        nt = layer_tensors(l, t, LAYER_TENSOR_MAX);
        for (k = 0; k < nt; ++k) len += 4 * (long)t[k].n;
    }
    return len;
}

// ---- checkpoints (spec D25)
static int ayt_write_weights(ayt_job *J, const char *tmp, char *err, size_t n)
{
    FILE *f = fopen(tmp, "wb");   // save_weights exits with status 0 on a file it cannot open
    if (!f) return ayt_fail(err, n, "cannot write %s: %s", tmp, strerror(errno));
    fclose(f);
    save_weights(J->net, (char *)tmp);
    return 0;
}

// writes the files (each to <name>.tmp), checks every size, then renames them in the given order. The weights files hold the EMA when the
// net has one; the state (state != 0, the last file) the raw weights, the moments and the shadow.
static int ayt_commit_all(ayt_job *J, size_t batch, int nfiles, char final[][AYT_PATH], int state)
{
    char tmp[3][AYT_PATH], err[AYT_PATH + 256] = "";
    long expected[3];
    int i, rc = 0, ema = J->net->ema > 0, nw = nfiles - (state ? 1 : 0);
    for (i = 0; i < nfiles; ++i) {
        if (snprintf(tmp[i], sizeof tmp[i], "%s.tmp", final[i]) >= (int)sizeof tmp[i]) return ayt_msg("%s: the path is too long", final[i]);
        expected[i] = i < nw ? J->weights_bytes : ayt_state_size(J->net);
    }
    if (ema) ema_swap(J->net);
    for (i = 0; i < nw && !rc; ++i) {
        rc = ayt_write_weights(J, tmp[i], err, sizeof err);
        if (!rc && ayt_hook) ayt_hook("commit", batch, tmp[i]);
    }
    if (ema) ema_swap(J->net);
    if (!rc && state) {
        ayt_meta m;
        memset(&m, 0, sizeof m);
        m.batch = batch;
        m.seed = (uint64_t)J->run.seed;
        m.avg_loss = J->avg_loss;
        m.best_ap = J->best_ap;
        m.best_batch = J->best_batch;
        rc = ayt_state_save(J->net, tmp[nw], &m, err, sizeof err);
        if (!rc && ayt_hook) ayt_hook("commit", batch, tmp[nw]);
    }
    // every size before the first rename: a short file leaves every final name as it was
    for (i = 0; i < nfiles && !rc; ++i)
        if (ayt_file_size(tmp[i]) != expected[i]) rc = ayt_fail(err, sizeof err, "%s: wrote %ld bytes, expected %ld", final[i], ayt_file_size(tmp[i]), expected[i]);
    for (i = 0; i < nfiles && !rc; ++i) rc = ayt_commit(tmp[i], final[i], expected[i], err, sizeof err);
    if (rc) {
        for (i = 0; i < nfiles; ++i) unlink(tmp[i]);
        return ayt_msg("%s", err);
    }
    return 0;
}

// _<batch>.weights, _last.weights, then _last.state: a kill before the last rename leaves the older, consistent resume point
static int ayt_checkpoint(ayt_job *J, size_t batch)
{
    char final[3][AYT_PATH], suffix[64];
    snprintf(suffix, sizeof suffix, "_%zu.weights", batch);
    ayt_path(J, final[0], suffix);
    ayt_path(J, final[1], "_last.weights");
    snprintf(final[2], AYT_PATH, "%s", J->state);
    if (ayt_commit_all(J, batch, 3, final, 1)) return 1;
    J->checkpoint = batch;
    return 0;
}

// the state alone, after a validation changed the best AP of a batch that has a checkpoint
static int ayt_commit_state(ayt_job *J, size_t batch)
{
    char final[1][AYT_PATH];
    snprintf(final[0], AYT_PATH, "%s", J->state);
    return ayt_commit_all(J, batch, 1, final, 1);
}

// ---- the log (spec D23)
// a fresh run replaces the CSV; a resume keeps its complete rows of batches up to `upto` and appends
static FILE *ayt_csv_open(const char *path, const char *header, int resume, size_t upto)
{
    char tmp[AYT_PATH + 8], *old = resume ? ayt_slurp(path, 0) : 0, *p, *e;
    int commas = 0, i;
    FILE *f;
    for (i = 0; header[i]; ++i) commas += header[i] == ',';
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    f = fopen(tmp, "wb");
    if (!f) {
        free(old);
        return 0;
    }
    fputs(header, f);
    for (p = old; p && (e = strchr(p, '\n')) != 0; p = e + 1) {
        unsigned long long b = 0;
        const char *q;
        int c = 0, digits = 0;
        for (q = p; q < e; ++q) c += *q == ',';
        for (q = p; q < e && *q >= '0' && *q <= '9'; ++q, ++digits) b = 10 * b + (unsigned long long)(*q - '0');
        if (c != commas || !digits || digits > 18 || *q != ',' || b > upto) continue;
        fwrite(p, 1, (size_t)(e - p) + 1, f);
    }
    free(old);
    if (ferror(f) | fclose(f)) return 0;
    if (rename(tmp, path)) return 0;
    return fopen(path, "ab");
}

// ---- validation (spec D26): a child `darknet detector map` on a batch-1 copy of the net cfg
// runs argv, its stdout into out[cap], its stderr appended to logpath; 0, or -1 with the reason in why
static int ayt_child(char *const argv[], const char *logpath, char *out, size_t cap, char *why, size_t nwhy)
{
    int fd[2], st = 0;
    size_t len = 0;
    pid_t pid;
    if (pipe(fd)) return ayt_fail(why, nwhy, "pipe: %s", strerror(errno));
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        close(fd[0]);
        close(fd[1]);
        return ayt_fail(why, nwhy, "fork: %s", strerror(errno));
    }
    if (pid == 0) {   // only calls that are safe between fork and exec
        int lf = open(logpath, O_WRONLY | O_CREAT | O_APPEND, 0666);
        dup2(fd[1], 1);
        if (lf >= 0) {
            dup2(lf, 2);
            close(lf);
        }
        close(fd[0]);
        close(fd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(fd[1]);
    for (;;) {
        char buf[4096];
        ssize_t got = read(fd[0], buf, sizeof buf);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        if (len + (size_t)got < cap) {
            memcpy(out + len, buf, (size_t)got);
            len += (size_t)got;
        }
    }
    out[len] = 0;
    close(fd[0]);
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    if (WIFSIGNALED(st)) return ayt_fail(why, nwhy, "%s: the child was killed by signal %d", argv[0], WTERMSIG(st));
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0)
        return ayt_fail(why, nwhy, "%s: the child exited with status %d%s (see %s)", argv[0], WEXITSTATUS(st), WEXITSTATUS(st) == 127 ? " (cannot run it)" : "", logpath);
    return 0;
}

// the value after the last '=' of an "Average Precision" line of the summary
static int ayt_summary_value(const char *line, const char *end, double *v)
{
    const char *eq = 0, *p;
    char num[64], *stop;
    size_t len;
    for (p = line; p < end; ++p)
        if (*p == '=') eq = p;
    if (!eq || !strstr(line, "Average Precision") || strstr(line, "Average Precision") >= end) return -1;
    len = (size_t)(end - eq - 1);
    if (!len || len >= sizeof num) return -1;
    memcpy(num, eq + 1, len);
    num[len] = 0;
    *v = strtod(num, &stop);
    while (*stop == ' ') ++stop;
    return stop == num || *stop ? -1 : 0;
}

// the files the validation child reads, written once, before the first batch
static int ayt_val_files(ayt_job *J)
{
    char list_path[AYT_PATH], tsv[AYT_PATH], data[AYT_PATH], vcfg[AYT_PATH], err[AYT_PATH + 256];
    FILE *f;
    int i;
    ayt_path(J, list_path, "_val.list");
    ayt_path(J, tsv, "_val.tsv");
    ayt_path(J, data, "_val.data");
    ayt_path(J, vcfg, "_val.cfg");
    f = fopen(list_path, "wb");
    if (!f) return ayt_msg("cannot write %s: %s", list_path, strerror(errno));
    for (i = 0; i < J->val_n; ++i) fprintf(f, "%s\n", J->val_paths[i]);
    if (ferror(f) | fclose(f)) return ayt_msg("%s: write error", list_path);
    if (ayt_subset_gt(J->gt, J->val_ids, J->val_n, tsv, err, sizeof err)) return ayt_msg("%s", err);
    if (ayt_batch1_cfg(J->cfg, vcfg, 0, 0, err, sizeof err)) return ayt_msg("%s", err);
    f = fopen(data, "wb");
    if (!f) return ayt_msg("cannot write %s: %s", data, strerror(errno));
    fprintf(f, "classes = %d\nnames = %s\nvalid = %s\ngt = %s\nresults = %s\niou_type = %s\n", J->run.classes, J->names, list_path, tsv, J->backup, J->run.segm ? "segm" : "bbox");
    if (J->mask_maxdets) fprintf(f, "mask_maxdets = %d\n", J->run.mask_maxdets);
    if (ferror(f) | fclose(f)) return ayt_msg("%s: write error", data);
    return 0;
}

// 0, or 1 when a checkpoint file could not be written (the run stops); a failed validation is reported and is not an error
static int ayt_validate(ayt_job *J, size_t batch)
{
    char data[AYT_PATH], vcfg[AYT_PATH], weights[AYT_PATH], best[AYT_PATH], log[AYT_PATH], out_name[AYT_PATH], gpu[32], why[AYT_PATH + 256] = "";
    char *out = malloc(65536), *argv[12];
    double t0 = what_time_is_it_now(), ap = 0, ap50 = 0, secs, epoch = (double)*J->net->seen / J->run.m;
    int n = 0, ok = 0, better = 0, ema = J->net->ema > 0;
    if (!out) error("ayt: out of memory");
    ayt_path(J, data, "_val.data");
    ayt_path(J, vcfg, "_val.cfg");
    ayt_path(J, weights, "_val.tmp");
    ayt_path(J, best, "_best.weights");
    ayt_path(J, log, "_val.log");
    snprintf(out_name, sizeof out_name, "%s_val", J->base);
    if (ema) ema_swap(J->net);
    ok = ayt_write_weights(J, weights, why, sizeof why) == 0;
    if (ema) ema_swap(J->net);
    if (ok && ayt_file_size(weights) != J->weights_bytes)
        ok = ayt_fail(why, sizeof why, "%s: wrote %ld bytes, expected %ld", weights, ayt_file_size(weights), J->weights_bytes) == 0;
    if (ok) {
        argv[n++] = (char *)J->self;
        argv[n++] = "detector";
        argv[n++] = "map";
        argv[n++] = data;
        argv[n++] = vcfg;
        argv[n++] = weights;
        argv[n++] = "-out";
        argv[n++] = out_name;
        if (J->gpu >= 0) {
            snprintf(gpu, sizeof gpu, "%d", J->gpu);
            argv[n++] = "-i";
            argv[n++] = gpu;
        } else {
            argv[n++] = "-nogpu";
        }
        argv[n] = 0;
        ok = ayt_child(argv, log, out, 65536, why, sizeof why) == 0;
    }
    if (ok) {
        char *l1 = out, *e1 = strchr(l1, '\n'), *l2 = e1 ? e1 + 1 : 0, *e2 = l2 ? strchr(l2, '\n') : 0;
        if (!e2 || ayt_summary_value(l1, e1, &ap) || ayt_summary_value(l2, e2, &ap50)) ok = ayt_fail(why, sizeof why, "%s: no AP and AP50 in the output (see %s)", J->self, log) == 0;
    }
    secs = what_time_is_it_now() - t0;
    if (ok && ap > J->best_ap) {
        if (rename(weights, best)) {
            free(out);
            return ayt_msg("%s: cannot rename %s: %s", best, weights, strerror(errno));
        }
        J->best_ap = ap;
        J->best_batch = batch;
        better = 1;
    }
    unlink(weights);
    if (ok) {
        printf("val batch %zu ap %.4f ap50 %.4f secs %.1f best %.4f\n", batch, ap, ap50, secs, J->best_ap);
        fprintf(J->vlog, "%zu,%.4f,%.4f,%.4f,%.2f,%.4f\n", batch, epoch, ap, ap50, secs, J->best_ap);
    } else {
        printf("val batch %zu FAILED: %s\n", batch, why);
        fprintf(J->vlog, "%zu,%.4f,,,%.2f,%.4f\n", batch, epoch, secs, J->best_ap);
    }
    fflush(stdout);
    fflush(J->vlog);
    free(out);
    // A better AP must survive a kill. At a batch with a checkpoint the state holds the best AP of before the validation: write it again.
    // At any other batch the state is older than the net: commit a checkpoint of this batch, so that the best weights and the best AP
    // that a resume reads belong together (review of M2d2, finding 3).
    if (better) return J->checkpoint == batch ? ayt_commit_state(J, batch) : ayt_checkpoint(J, batch);
    return 0;
}

// the validation keys, files and image ids (before anything is written)
static int ayt_val_setup(ayt_job *J, list *options)
{
    char err[AYT_PATH + 256], head[16] = "";
    list *plist;
    char **paths;
    int i, m, want;
    FILE *f;
    J->valid = option_find(options, "valid");
    J->gt = option_find(options, "gt");
    J->names = option_find(options, "names");
    J->mask_maxdets = option_find(options, "mask_maxdets");
    if (!J->valid) return ayt_msg("%s has no key valid", J->datacfg);
    if (!J->gt) return ayt_msg("%s has no key gt", J->datacfg);
    if (!J->names) return ayt_msg("%s has no key names", J->datacfg);
    if (!ayt_can_open(J->valid)) return ayt_msg("cannot open %s", J->valid);
    if (!ayt_can_open(J->gt)) return ayt_msg("cannot open %s", J->gt);
    if (!ayt_can_open(J->names)) return ayt_msg("cannot open %s", J->names);
    if (J->run.segm) {
        if (J->net->layers[J->net->n - 1].mask_n <= 0) return ayt_msg("iou_type segm needs a network with mask heads");
        f = fopen(J->gt, "rb");
        if (!f || !fgets(head, sizeof head, f) || strncmp(head, "MAPGT\t2\t", 8)) {
            if (f) fclose(f);
            return ayt_msg("iou_type segm needs a version 2 ground truth (tools/coco2tsv.py --segm): %s", J->gt);
        }
        fclose(f);
    }
    plist = get_paths(J->valid);
    m = plist->size;
    paths = (char **)list_to_array(plist);
    free_list(plist);
    want = J->run.valid_max > 0 && J->run.valid_max < m ? J->run.valid_max : m;
    J->val_ids = malloc((m > 0 ? (size_t)m : 1) * sizeof *J->val_ids);
    J->val_paths = malloc((m > 0 ? (size_t)m : 1) * sizeof *J->val_paths);
    if (!J->val_ids || !J->val_paths) error("ayt: out of memory");
    for (i = 0; i < m && J->val_n < want; ++i) {
        if (!paths[i][0]) continue;
        J->val_paths[J->val_n] = paths[i];
        J->val_ids[J->val_n++] = coco_image_id_from_path(paths[i]);
    }
    free(paths);
    if (!J->val_n) return ayt_msg("the list %s holds no image", J->valid);
    if (ayt_subset_gt(J->gt, J->val_ids, J->val_n, 0, err, sizeof err)) return ayt_msg("%s", err);
    return 0;
}

// 1 when every saved weight, bias and scale of the net is finite, else 0 with `where` naming the first bad tensor. The test reads the
// exponent bits, not the value: a NaN logit gives a finite loss (the clamp in the detect loss) and delta, weights and moments go NaN,
// so the loss alone cannot stop a diverged run (review of M2d2, finding 1).
static int ayt_weights_finite(network *net, char *where, size_t n)
{
    ayt_tensor *t;
    float *buf = 0;
    size_t cap = 0;
    char err[256];
    int nt = ayt_tensor_list(net, &t, err, sizeof err), k, ok = 1;
    if (nt < 0) return 1;   // refused by ayt_net_check before the first step
    for (k = 0; k < nt && ok; ++k) {
        size_t c = t[k].t.n, i;
        if (c > cap) {
            buf = realloc(buf, c * sizeof *buf);
            if (!buf) error("ayt: out of memory");
            cap = c;
        }
        ayt_pull(net, t[k].t.p, t[k].t.p_gpu, buf, c);
        for (i = 0; i < c; ++i) {
            uint32_t u;
            memcpy(&u, &buf[i], sizeof u);
            if (((u >> 23) & 255) == 255) {
                snprintf(where, n, "layer %d %s, value %zu", (int)(t[k].l - net->layers), t[k].t.name, i);
                ok = 0;
                break;
            }
        }
    }
    free(buf);
    free(t);
    return ok;
}

// ---- the loop (spec D20)
static int ayt_loop(ayt_job *J, size_t start, size_t last)
{
    ayt_run *r = &J->run;
    load_args args;
    data train, buffer;
    pthread_t loader;
    int loading = 0, rc = 0, k, window = 0;
    double sum[4] = {0}, time_sum = 0, wait_sum = 0;
    size_t s;
    memset(&loader, 0, sizeof loader);   // set below before the loop body runs (gcc cannot see it)
    if (start < last) {
        args = ayt_batch_args(r, start + 1);
        args.d = &buffer;
        loader = load_data(args);
        loading = 1;
    }
    for (s = start + 1; s <= last && !rc; ++s) {
        double t0 = what_time_is_it_now(), t1, wait, v[4], parts[DETECT_PARTS], images = r->imgs;
        float mos = (float)ayt_mosaic_for_batch(r->params.mosaic, s, (size_t)r->max_batches, r->close_mosaic);
        pthread_join(loader, 0);
        loading = 0;
        t1 = what_time_is_it_now();
        wait = t1 - t0;
        train = buffer;
        if (s < last) {   // double buffering: the next batch loads while this one trains
            args = ayt_batch_args(r, s + 1);
            args.d = &buffer;
            loader = load_data(args);
            loading = 1;
        }
        network_loss_parts_reset(J->net);
        v[0] = train_network(J->net, train);
        network_loss_parts(J->net, parts);
        free_data(train);
        for (k = 0; k < 3; ++k) v[k + 1] = parts[k] / (J->heads * images);
        if (ayt_hook) ayt_hook("loss", s, v);
        if (ayt_hook) ayt_hook("weights", s, J->net);   // the tests damage a weight here: the loss of this step is already read
        if (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(v[3])) {
            // the update of this step has run: the weights may be NaN, nothing is written (spec D9)
            if (J->checkpoint)
                ayt_msg("loss is not finite at batch %zu (box %g, cls %g, mask %g); stopping, the last checkpoint is %s (batch %zu)", s, v[1], v[2], v[3], J->state, J->checkpoint);
            else
                ayt_msg("loss is not finite at batch %zu (box %g, cls %g, mask %g); stopping, no checkpoint was written yet", s, v[1], v[2], v[3]);
            rc = 1;
            break;
        }
        // the weights, every step: nothing non-finite is written or reported as a good row (about 1 percent of a step on the largest model)
        {
            char where[128];
            if (!ayt_weights_finite(J->net, where, sizeof where)) {
                if (J->checkpoint)
                    ayt_msg("weights are not finite at batch %zu (%s); stopping, the last checkpoint is %s (batch %zu)", s, where, J->state, J->checkpoint);
                else
                    ayt_msg("weights are not finite at batch %zu (%s); stopping, no checkpoint was written yet", s, where);
                rc = 1;
                break;
            }
        }
        ayt_guard.done = s;
        J->avg_loss = J->avg_loss < 0 ? v[0] : .9 * J->avg_loss + .1 * v[0];
        time_sum += what_time_is_it_now() - t0;
        wait_sum += wait;
        for (k = 0; k < 4; ++k) sum[k] += v[k];
        ++window;
        if (s % (size_t)r->log_every == 0 || s == last) {
            double epoch = (double)*J->net->seen / r->m, lr = get_current_rate(J->net), ips = time_sum > 0 ? window * images / time_sum : 0, w = wait_sum / window;
            int mem = J->gpu >= 0 ? (int)(cuda_mem_used_mib() + .5) : -1;
            for (k = 0; k < 4; ++k) sum[k] /= window;
            printf("batch %zu/%zu epoch %.3f loss %.5f box %.5f cls %.5f mask %.5f lr %.6g mos %.2f ips %.1f wait %.3f mem %d\n", s, (size_t)r->max_batches, epoch, sum[0], sum[1], sum[2], sum[3], lr, mos, ips, w,
                   mem);
            fflush(stdout);
            fprintf(J->log, "%zu,%.4f,%.5f,%.5f,%.5f,%.5f,%.8g,%.3f,%.2f,%.4f,%d\n", s, epoch, sum[0], sum[1], sum[2], sum[3], lr, mos, ips, w, mem);
            if (fflush(J->log)) ayt_msg("warning: the log cannot be written: %s", strerror(errno));
            memset(sum, 0, sizeof sum);
            time_sum = wait_sum = 0;
            window = 0;
        }
        if ((r->save_every > 0 && s % (size_t)r->save_every == 0) || s == last) rc = ayt_checkpoint(J, s);
        if (!rc && r->val_every > 0 && (s % (size_t)r->val_every == 0 || s == (size_t)r->max_batches)) rc = ayt_validate(J, s);
    }
    if (loading) {
        pthread_join(loader, 0);
        free_data(buffer);
    }
    return rc;
}

static int ayt_train_job(ayt_job *J, const char *weights, int resume, int clear, long steps)
{
    static const char *required[4] = {"train", "packed", "classes", "backup"};
    list *options, *plist;
    char *train, *packed, *seed_s, err[AYT_PATH + 256];
    struct stat sb;
    long seed = 1, classes = 0;
    size_t start = 0, last;
    int i, k, empty, state_there;
    if (!ayt_can_open(J->datacfg)) return ayt_msg("cannot open %s", J->datacfg);
    options = read_data_cfg((char *)J->datacfg);
    empty = ayt_empty_keys(J->datacfg);
    for (k = 0; k < 9; ++k)
        if (k != 5 && (empty & (1 << k))) return ayt_empty_msg(k, 0);
    for (k = 0; k < 4; ++k)
        if (!option_find(options, (char *)required[k])) return ayt_msg("%s has no key %s", J->datacfg, required[k]);
    train = option_find(options, "train");
    packed = option_find(options, "packed");
    J->backup = option_find(options, "backup");
    if (stat(J->backup, &sb) || !S_ISDIR(sb.st_mode)) return ayt_msg("backup %s is not a directory", J->backup);
    if (!ayt_writable(J->backup)) return ayt_msg("backup %s is not writable: %s", J->backup, strerror(errno));
    // classes before the pre-flight, which reads it too; the seed seeds the RNG that draws the initial weights
    if (ayt_parse_int(option_find(options, "classes"), 1, INT_MAX, &classes)) return ayt_msg("classes must be an integer from 1 to %d", INT_MAX);
    seed_s = option_find(options, "seed");
    if (seed_s && ayt_parse_int(seed_s, 0, INT_MAX, &seed)) return ayt_msg("seed must be an integer from 0 to %d", INT_MAX);
    if (!ayt_can_open(J->cfg)) return ayt_msg("cannot open %s", J->cfg);
    if (weights && !ayt_can_open(weights)) return ayt_msg("cannot open %s", weights);
    J->base = basecfg((char *)J->cfg);
    if (strlen(J->backup) + strlen(J->base) > AYT_PATH - 64) return ayt_msg("the paths under %s are too long", J->backup);
    ayt_path(J, J->state, "_last.state");
    state_there = stat(J->state, &sb) == 0;
    if (resume && weights) return ayt_msg("-resume continues %s and takes no weights file", J->state);
    if (resume && clear) return ayt_msg("-resume and -clear exclude each other");
    if (!resume && state_there) return ayt_msg("%s exists: pass -resume to continue that run, or remove it", J->state);
    if (resume && !state_there) return ayt_msg("-resume: %s does not exist", J->state);
    if (steps < 0) return ayt_msg("-steps must be an integer from 1 to %d", INT_MAX);
    // the pre-flight: every image of the list (headers only)
    if (ayolo_check(J->datacfg, 0, stderr)) return ayt_msg("pre-flight failed");
#ifdef GPU
    if (J->gpu >= 0) cuda_set_device(J->gpu);
#else
    J->gpu = -1;
#endif
    gpu_index = J->gpu;
    srand((unsigned)seed);   // the same initial weights on the CPU and on every GPU build
    J->net = parse_network_cfg((char *)J->cfg);
    if (ayt_net_check(J->net, err, sizeof err)) return ayt_msg("%s", err);
    if (empty & (1 << 5)) return ayt_empty_msg(5, J->net->max_batches);
    if (ayt_run_init(&J->run, J->net, options, err, sizeof err)) return ayt_msg("%s", err);
    if (ayolo_labels_read(packed, &J->labels, err, sizeof err)) return ayt_msg("%s", err);
    if (ayt_check_data(J->net, &J->run, J->labels, err, sizeof err)) return ayt_msg("%s", err);
    plist = get_paths(train);
    J->run.m = plist->size;
    J->run.paths = (char **)list_to_array(plist);
    free_list(plist);
    if (J->run.m <= 0) return ayt_msg("the list %s holds no image", train);
    J->run.labels = J->labels;
    for (i = 0; i < J->net->n; ++i)
        if (J->net->layers[i].cost) J->heads += 1;
    J->weights_bytes = ayt_weights_bytes(J->net);
    if (J->run.val_every > 0 && ayt_val_setup(J, options)) return 1;
    J->avg_loss = J->best_ap = -1;
    if (resume) {
        ayt_meta m;
        memset(&m, 0, sizeof m);
        m.seed = (uint64_t)J->run.seed;
        if (ayt_state_load(J->net, J->state, &m, err, sizeof err)) return ayt_msg("%s", err);
        start = (size_t)m.batch;
        J->checkpoint = start;
        J->avg_loss = m.avg_loss;
        J->best_ap = m.best_ap;
        J->best_batch = (size_t)m.best_batch;
    } else {
        // a weights file continues the batch count of its `seen` (as train_detector); the moments and the update count start at zero
        if (weights) load_weights(J->net, (char *)weights);
        if (clear) *J->net->seen = 0;
        start = *J->net->seen / (size_t)J->run.imgs;
        *J->net->seen = start * (size_t)J->run.imgs;
        *J->net->t = 0;
    }
    if (start >= (size_t)J->run.max_batches) {
        printf("train: already at batch %zu of %d\n", start, J->run.max_batches);
        fflush(stdout);
        return 0;
    }
    last = steps > 0 && (size_t)steps < (size_t)J->run.max_batches - start ? start + (size_t)steps : (size_t)J->run.max_batches;
    ayt_guard.done = start;
    if (J->run.val_every > 0 && ayt_val_files(J)) return 1;
    {
        char path[AYT_PATH];
        ayt_path(J, path, "_log.csv");
        J->log = ayt_csv_open(path, AYT_LOG_HEADER, resume, start);
        if (!J->log) return ayt_msg("cannot write %s: %s", path, strerror(errno));
        if (J->run.val_every > 0) {
            ayt_path(J, path, "_val.csv");
            J->vlog = ayt_csv_open(path, AYT_VAL_HEADER, resume, start);
            if (!J->vlog) return ayt_msg("cannot write %s: %s", path, strerror(errno));
        }
    }
    if (ayt_loop(J, start, last)) return 1;
    if (last == (size_t)J->run.max_batches) {
        char final[1][AYT_PATH];
        ayt_path(J, final[0], "_final.weights");
        if (ayt_commit_all(J, last, 1, final, 0)) return 1;
        printf("train: finished at batch %zu\n", last);
    } else {
        printf("train: stopped at batch %zu (-steps)\n", last);
    }
    fflush(stdout);
    return 0;
}

int ayolo_train(const char *datacfg, const char *cfg, const char *weights, int gpu, int resume, int clear, long steps, const char *self)
{
    ayt_job *J = calloc(1, sizeof *J);
    int rc;
    if (!J) error("ayt: out of memory");
    J->datacfg = datacfg;
    J->cfg = cfg;
    J->self = self;
    J->gpu = gpu;
    if (!ayt_guard.registered) {
        int i;
        for (i = 0; i < AYT_GUARDS; ++i)
            if (atexit(ayt_atexit)) error("ayt: atexit failed");
        ayt_guard.registered = 1;
    }
    ayt_guard.done = 0;
    ayt_guard.running = 1;
    rc = ayt_train_job(J, weights && weights[0] ? weights : 0, resume, clear, steps);
    ayt_guard.running = 0;
    if (J->log) fclose(J->log);
    if (J->vlog) fclose(J->vlog);
    if (J->net) free_network(J->net);
    ayolo_labels_free(J->labels);
    if (J->run.paths) free_ptrs((void **)J->run.paths, J->run.m);
    free(J->val_ids);
    free(J->val_paths);
    free(J->base);
    free(J);
    return rc;
}

// ---------------------------------------------------------------- bench (spec D27)
static int ayt_bench_msg(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static int ayt_bench_msg(const char *fmt, ...)
{
    va_list ap;
    fflush(stdout);
    fputs("bench: ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    return 1;
}

// one batch of the loader; returns the seconds it took
static double ayt_load_seconds(const ayt_run *r, size_t batch)
{
    data d;
    load_args a = ayt_batch_args(r, batch);
    double t0 = what_time_is_it_now(), t1;
    pthread_t th;
    a.d = &d;
    th = load_data(a);
    pthread_join(th, 0);
    t1 = what_time_is_it_now();
    free_data(d);
    return t1 - t0;
}

int ayolo_bench(const char *datacfg, const char *cfg, long steps, long warmup, const char *loader, long epoch_images, int gpu, FILE *out)
{
    static const char *required[3] = {"train", "packed", "classes"};
    list *options, *plist;
    char *train, *packed, err[AYT_PATH + 256];
    network *net = 0;
    ayt_run r;
    ayolo_labels *L = 0;
    long counts[64], batch = 1, subdivisions = 1, s, total;
    int ncounts = 0, k;
    if (steps < 1 || warmup < 0 || epoch_images < 1 || steps > INT_MAX / 2 || warmup > INT_MAX / 2) return ayt_bench_msg("steps, warmup or epoch_images out of range");
    if (loader) {
        const char *p = loader;
        for (;;) {
            const char *q = strchr(p, ',');
            char num[16];
            size_t len = q ? (size_t)(q - p) : strlen(p);
            if (len >= sizeof num || ncounts >= 64) return ayt_bench_msg("-loader must be a list of thread counts from 1 to 256");
            memcpy(num, p, len);
            num[len] = 0;
            if (ayt_parse_int(num, 1, 256, &counts[ncounts])) return ayt_bench_msg("-loader must be a list of thread counts from 1 to 256");
            ++ncounts;
            if (!q) break;
            p = q + 1;
        }
        gpu = -1;
    }
    if (!ayt_can_open(datacfg)) return ayt_bench_msg("cannot open %s", datacfg);
    options = read_data_cfg((char *)datacfg);
    for (k = 0; k < 3; ++k)
        if (!option_find(options, (char *)required[k])) return ayt_bench_msg("%s has no key %s", datacfg, required[k]);
    train = option_find(options, "train");
    packed = option_find(options, "packed");
    if (!ayt_can_open(cfg)) return ayt_bench_msg("cannot open %s", cfg);
    if (!ayt_can_open(train)) return ayt_bench_msg("cannot open %s", train);
    if (!ayt_can_open(packed)) return ayt_bench_msg("cannot open %s", packed);
    if (ayolo_labels_read(packed, &L, err, sizeof err)) return ayt_bench_msg("%s", err);
#ifndef GPU
    gpu = -1;
#else
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    if (loader) {
        // the loader needs only the shapes: a batch-1 copy of the cfg, then the imgs of the cfg itself
        char tmp[PATH_MAX];
        const char *dir = getenv("TMPDIR");
        int fd, rc;
        snprintf(tmp, sizeof tmp, "%s/ayt_bench_XXXXXX", dir && *dir ? dir : "/tmp");
        fd = mkstemp(tmp);
        if (fd < 0) return ayt_bench_msg("cannot make a temporary file: %s", strerror(errno));
        close(fd);
        rc = ayt_batch1_cfg(cfg, tmp, &batch, &subdivisions, err, sizeof err);
        if (!rc) net = parse_network_cfg(tmp);
        unlink(tmp);
        if (rc) return ayt_bench_msg("%s", err);
    } else {
        net = parse_network_cfg((char *)cfg);
    }
    if (ayt_net_check(net, err, sizeof err)) return ayt_bench_msg("%s", err);
    if (ayt_run_init(&r, net, options, err, sizeof err)) return ayt_bench_msg("%s", err);
    if (ayt_check_data(net, &r, L, err, sizeof err)) return ayt_bench_msg("%s", err);
    plist = get_paths(train);
    r.m = plist->size;
    r.paths = (char **)list_to_array(plist);
    free_list(plist);
    r.labels = L;
    if (r.m <= 0) return ayt_bench_msg("the list %s holds no image", train);
    if (loader) {
        // imgs as the cfg's own batch and subdivisions give them (parse_network_cfg divides)
        if (subdivisions < 1 || batch < subdivisions || batch / subdivisions > INT_MAX / subdivisions) return ayt_bench_msg("batch and subdivisions of %s", cfg);
        r.imgs = (int)(batch / subdivisions * subdivisions);
    }
    total = warmup + steps;
    if ((long long)total * r.imgs > INT_MAX) return ayt_bench_msg("steps * batch exceeds 2^31 - 1 images");
    fprintf(out, "bench: net %s %dx%d batch %d subdivisions %ld classes %d plane %d params %.0f gflops %.3f\n", cfg, r.w, r.h, r.imgs, loader ? subdivisions : (long)net->subdivisions, r.classes, r.plane,
            ayt_net_params(net), ayt_net_gflops(net));
    fflush(out);
    if (loader) {
        int threads = r.threads;
        for (s = 1; s <= total; ++s) ayt_load_seconds(&r, (size_t)s);   // the files in the page cache before the first count
        for (k = 0; k < ncounts; ++k) {
            double seconds = 0;
            r.threads = counts[k] < r.imgs ? (int)counts[k] : r.imgs;
            for (s = 1; s <= total; ++s) {
                double t = ayt_load_seconds(&r, (size_t)s);
                if (s > warmup) seconds += t;
            }
            fprintf(out, "bench: loader threads %ld samples_per_s %.1f\n", counts[k], seconds > 0 ? (double)steps * r.imgs / seconds : 0.0);
            fflush(out);
        }
        r.threads = threads;
    } else {
        double step_sum = 0, step_min = 0, step_max = 0, wait_sum = 0, host_sum = 0, ips, mean;
        data work, buffer;
        pthread_t th;
        load_args a = ayt_batch_args(&r, 1);
        char dev[32] = "cpu";
        if (gpu >= 0) snprintf(dev, sizeof dev, "%d", gpu);
        fprintf(out, "bench: threads %d warmup %ld steps %ld gpu %s\n", r.threads, warmup, steps, dev);
        fflush(out);
        a.d = &buffer;
        th = load_data(a);
        for (s = 1; s <= total; ++s) {
            double t0 = what_time_is_it_now(), wait, step, parts[DETECT_PARTS];
            pthread_join(th, 0);
            wait = what_time_is_it_now() - t0;
            work = buffer;
            if (s < total) {
                a = ayt_batch_args(&r, (size_t)s + 1);
                a.d = &buffer;
                th = load_data(a);
            }
            network_loss_parts_reset(net);
            train_network(net, work);
            network_loss_parts(net, parts);
            free_data(work);
            step = what_time_is_it_now() - t0;
            if (s <= warmup) continue;
            step_sum += step;
            wait_sum += wait;
            host_sum += parts[6];
            if (s == warmup + 1 || step < step_min) step_min = step;
            if (step > step_max) step_max = step;
        }
        mean = step_sum / steps;
        ips = step_sum > 0 ? (double)steps * r.imgs / step_sum : 0;
        fprintf(out, "bench: images_per_s %.1f\n", ips);
        fprintf(out, "bench: step_s mean %.3f min %.3f max %.3f\n", mean, step_min, step_max);
        fprintf(out, "bench: wait_s mean %.4f\n", wait_sum / steps);
        fprintf(out, "bench: host_loss_s mean %.4f\n", host_sum / steps);
        fprintf(out, "bench: other_s mean %.4f\n", mean - wait_sum / steps - host_sum / steps);
        fprintf(out, "bench: gpu_mem_mib %.0f\n", gpu >= 0 ? cuda_mem_used_mib() : -1.0);
        fprintf(out, "bench: projected_hours epochs 50 %.1f epochs 100 %.1f images %ld\n", ips > 0 ? epoch_images * 50.0 / ips / 3600 : 0.0, ips > 0 ? epoch_images * 100.0 / ips / 3600 : 0.0, epoch_images);
        fflush(out);
    }
    free_ptrs((void **)r.paths, r.m);
    ayolo_labels_free(L);
    free_network(net);
    return 0;
}
