// COCO training data: the packed label file, the generator, the parameters, the sampler and the AYOLO_DATA loader.
// See .planmcp/spec-m2d1-train-data.md (D13 to D27) and src/ayolo_data.h.
//
// This file is compiled with -fno-fast-math -ffp-contract=off (Makefile, D32): the finiteness tests, the integer-valued divisions, the affine and
// the bilinear taps are specified to the rounding, and under -Ofast a division becomes a multiplication by the reciprocal and a test of a value that is
// later used in arithmetic is folded away.
#include "ayolo_data.h"
#include "option_list.h"
#include "proto_layer.h"
#include "rle.h"
#include "utils.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ================================================================ the packed label file
#define AY_MAX_IMAGES (1u << 24)
#define AY_MAX_CLASSES 65535u
#define AY_MAX_OBJECTS (1u << 26)
#define AY_MAX_SIDE 1048576u
#define AY_MAX_POLYS 65536u
#define AY_MAX_VALUES 1048576u      // values of one polygon
#define AY_MAX_COORD 1048576.0

typedef struct {
    const char *s;
    int idx;
} name_ref;

struct ayolo_labels {
    int ni, nc, no, segm;
    char *names;                // the NUL-terminated names, one after the other
    size_t *name_off;           // ni
    name_ref *sorted;           // ni, sorted by strcmp of the name
    uint32_t *w, *h;            // ni
    int *ofirst;                // ni + 1: the first object of image i
    uint16_t *cls;              // no
    double *box;                // 4 * no
    size_t *pfirst;             // no + 1: the first polygon of object o
    size_t np;                  // polygons in all
    uint64_t *poff;             // np + 1: the offset of a polygon in pool (in doubles)
    double *pool;
};

void ayolo_labels_free(ayolo_labels *L)
{
    if (!L) return;
    free(L->names);
    free(L->name_off);
    free(L->sorted);
    free(L->w);
    free(L->h);
    free(L->ofirst);
    free(L->cls);
    free(L->box);
    free(L->pfirst);
    free(L->poff);
    free(L->pool);
    free(L);
}

// ---- parse state
typedef struct {
    const char *name;
    const char *buf;
    size_t len, pos;
    int line;
    char *err;
    size_t errlen;
    ayolo_labels *L;
    // growable parts
    size_t names_len, names_cap, pool_len, pool_cap, poff_cap;
    int *table;                 // the open-addressing set of image names: index + 1, 0 = free
    size_t table_size;
} pc_t;

static int pc_fail(pc_t *c, int line, const char *fmt, ...)
{
    char reason[300];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(reason, sizeof reason, fmt, ap);
    va_end(ap);
    if (c->err && c->errlen) snprintf(c->err, c->errlen, "%s: line %d: %s", c->name, line, reason);
    return -1;
}

// the text of a field for a message: at most 24 bytes, never a byte that is not printable
static void show(const char *s, size_t n, char *out)
{
    size_t i, m = n > 24 ? 24 : n;
    for (i = 0; i < m; ++i) out[i] = (s[i] >= 0x20 && s[i] <= 0x7e) ? s[i] : '?';
    out[m] = 0;
}

// a canonical integer: "0" or [1-9][0-9]*, at most 19 digits, value <= max
static int canon(const char *s, size_t n, uint64_t max, uint64_t *out)
{
    uint64_t v = 0;
    size_t i;
    if (n == 0 || n > 19) return 0;
    if (s[0] == '0') {
        if (n != 1) return 0;
        *out = 0;
        return 1;
    }
    for (i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return 0;
        v = v * 10 + (uint64_t)(s[i] - '0');
    }
    if (v > max) return 0;
    *out = v;
    return 1;
}

// a real: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?, finite, |v| <= 2^20. code: 1 bad grammar, 2 not finite, 3 beyond 2^20
static int real(const char *s, size_t n, double *out, int *code)
{
    size_t i = 0;
    char small[96], *buf = small, *end;
    double v;
    if (i < n && s[i] == '-') ++i;
    if (i >= n) goto bad;
    if (s[i] == '0') ++i;
    else if (s[i] >= '1' && s[i] <= '9') {
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
    } else goto bad;
    if (i < n && s[i] == '.') {
        size_t d = ++i;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == d) goto bad;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        size_t d;
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
        d = i;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == d) goto bad;
    }
    if (i != n) goto bad;
    // strtod needs a NUL: copy the token
    if (n >= sizeof small) {
        buf = malloc(n + 1);
        if (!buf) goto bad;
    }
    memcpy(buf, s, n);
    buf[n] = 0;
    v = strtod(buf, &end);
    (void)end;
    if (buf != small) free(buf);
    if (!isfinite(v)) {
        *code = 2;
        return 0;
    }
    if (fabs(v) > AY_MAX_COORD) {
        *code = 3;
        return 0;
    }
    *out = v;
    return 1;
bad:
    *code = 1;
    return 0;
}

// the next TAB-separated field of [*p, end): its start and length; returns 0 when the line is used up
static int next_field(const char **p, const char *end, const char **f, size_t *n)
{
    const char *t;
    if (*p > end) return 0;
    t = memchr(*p, '\t', (size_t)(end - *p));
    *f = *p;
    if (t) {
        *n = (size_t)(t - *p);
        *p = t + 1;
    } else {
        *n = (size_t)(end - *p);
        *p = end + 1;
    }
    return 1;
}

// the next line of the buffer: its bounds, after the byte check and the LF check. Returns 0 on an error (already reported).
static int next_line(pc_t *c, const char **ls, const char **le)
{
    const char *p = c->buf + c->pos, *end = c->buf + c->len, *nl, *q;
    nl = memchr(p, '\n', (size_t)(end - p));
    *ls = p;
    *le = nl ? nl : end;
    c->line++;
    for (q = p; q < *le; ++q) {
        unsigned char ch = (unsigned char)*q;
        if (!((ch >= 0x20 && ch <= 0x7e) || ch == '\t')) {
            pc_fail(c, c->line, "bad byte 0x%02x", ch);
            return 0;
        }
    }
    if (!nl) {
        pc_fail(c, c->line, "file does not end with a newline");
        return 0;
    }
    c->pos = (size_t)(nl - c->buf) + 1;
    return 1;
}

static uint64_t fnv_bytes(uint64_t h, const void *p, size_t n)
{
    const unsigned char *b = p;
    size_t i;
    for (i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

static int cmp_name(const void *a, const void *b)
{
    return strcmp(((const name_ref *)a)->s, ((const name_ref *)b)->s);
}

// grow a buffer to hold `need` elements of `size` bytes, doubling
static int grow(void **p, size_t *cap, size_t need, size_t size)
{
    size_t nc = *cap ? *cap : 64;
    void *q;
    if (need <= *cap) return 1;
    while (nc < need) nc *= 2;
    q = realloc(*p, nc * size);
    if (!q) return 0;
    *p = q;
    *cap = nc;
    return 1;
}

static int parse_polygons(pc_t *c, const char **p, const char *le, uint64_t np, int line)
{
    ayolo_labels *L = c->L;
    uint64_t q;
    for (q = 0; q < np; ++q) {
        const char *f;
        size_t fn;
        size_t count = 0;
        const char *s, *fe;
        if (!next_field(p, le, &f, &fn)) return pc_fail(c, line, "bad object line");
        if (!grow((void **)&L->poff, &c->poff_cap, L->np + 2, sizeof(uint64_t))) return pc_fail(c, line, "out of memory");
        L->poff[L->np] = c->pool_len;
        s = f;
        fe = f + fn;
        for (;;) {
            const char *comma = memchr(s, ',', (size_t)(fe - s));
            size_t tl = comma ? (size_t)(comma - s) : (size_t)(fe - s);
            double v = 0;
            int code = 0;
            if (!real(s, tl, &v, &code)) {
                if (code == 1) return pc_fail(c, line, "polygon %llu: bad real", (unsigned long long)q);
                if (code == 2) return pc_fail(c, line, "polygon %llu: not finite", (unsigned long long)q);
                return pc_fail(c, line, "polygon %llu: |value| is beyond 1048576", (unsigned long long)q);
            }
            if (++count > AY_MAX_VALUES) return pc_fail(c, line, "polygon %llu: more than 1048576 values", (unsigned long long)q);
            if (!grow((void **)&L->pool, &c->pool_cap, c->pool_len + 1, sizeof(double))) return pc_fail(c, line, "out of memory");
            L->pool[c->pool_len++] = v;
            if (!comma) break;
            s = comma + 1;
        }
        if (count % 2) return pc_fail(c, line, "polygon %llu: odd number of values", (unsigned long long)q);
        if (count < 6) return pc_fail(c, line, "polygon %llu: fewer than 3 points", (unsigned long long)q);
        ++L->np;
    }
    return 0;
}

static int parse_object(pc_t *c, const char *ls, const char *le, int o, int w, int h)
{
    ayolo_labels *L = c->L;
    const char *p = ls, *f[7];
    size_t fn[7], k;
    uint64_t v, np;
    double box[4];
    char shown[32];
    int line = c->line;
    for (k = 0; k < 7; ++k)
        if (!next_field(&p, le, &f[k], &fn[k])) return pc_fail(c, line, "bad object line");
    if (fn[0] != 1 || f[0][0] != 'O') return pc_fail(c, line, "bad object line");
    // the polygon count first: it decides how many fields the line has
    if (!canon(f[6], fn[6], AY_MAX_POLYS, &np)) return pc_fail(c, line, "bad polygon count");
    if (np > 0 && !L->segm) return pc_fail(c, line, "polygons in a file without segm");
    {   // exactly np more fields
        const char *q = p;
        uint64_t more = 0;
        const char *ff;
        size_t ffn;
        while (q <= le && next_field(&q, le, &ff, &ffn)) {
            if (++more > np) break;
        }
        if (more != np) return pc_fail(c, line, "bad object line");
    }
    if (!canon(f[1], fn[1], 0xffffffffffffffffULL >> 1, &v) || v >= (uint64_t)L->nc) {
        show(f[1], fn[1], shown);
        return pc_fail(c, line, "class %s is not below %d", shown, L->nc);
    }
    for (k = 0; k < 4; ++k) {
        int code;
        if (!real(f[2 + k], fn[2 + k], &box[k], &code)) return pc_fail(c, line, "bad box");
    }
    if (!(box[0] >= 0 && box[0] < box[2] && box[2] <= (double)w && box[1] >= 0 && box[1] < box[3] && box[3] <= (double)h)) return pc_fail(c, line, "bad box");
    L->cls[o] = (uint16_t)v;
    memcpy(L->box + 4 * (size_t)o, box, sizeof box);
    L->pfirst[o] = L->np;
    if (parse_polygons(c, &p, le, np, line)) return -1;
    return 0;
}

static int parse_all(pc_t *c)
{
    ayolo_labels *L = c->L;
    const char *ls, *le, *p, *f[6];
    size_t fn[6], k;
    uint64_t ni, nc, no, segm, version;
    char shown[32];
    int i, objs = 0;
    size_t hdr_len;
    if (c->len == 0) return pc_fail(c, 1, "empty file");
    if (!next_line(c, &ls, &le)) return -1;
    p = ls;
    for (k = 0; k < 6; ++k)
        if (!next_field(&p, le, &f[k], &fn[k])) return pc_fail(c, 1, "bad header");
    if (p <= le) return pc_fail(c, 1, "bad header");   // a 7th field
    if (fn[0] != 3 || memcmp(f[0], "AYL", 3) != 0) return pc_fail(c, 1, "bad header");
    if (!canon(f[1], fn[1], 1, &version) || version != 1) {
        show(f[1], fn[1], shown);
        return pc_fail(c, 1, "unsupported version %s (expected 1)", shown);
    }
    if (!canon(f[2], fn[2], 1, &segm)) return pc_fail(c, 1, "segm must be 0 or 1");
    if (!canon(f[3], fn[3], AY_MAX_IMAGES, &ni)) return pc_fail(c, 1, "images must be an integer from 0 to 16777216");
    if (!canon(f[4], fn[4], AY_MAX_CLASSES, &nc) || nc < 1) return pc_fail(c, 1, "classes must be an integer from 1 to 65535");
    if (!canon(f[5], fn[5], AY_MAX_OBJECTS, &no)) return pc_fail(c, 1, "objects must be an integer from 0 to 67108864");
    hdr_len = c->pos;
    // the smallest image line is 10 bytes and the smallest object line 14: refuse before any allocation that the counts size
    if (ni * 10 + no * 14 + hdr_len > c->len) return pc_fail(c, 1, "file is too short for its counts");
    L->ni = (int)ni;
    L->nc = (int)nc;
    L->no = (int)no;
    L->segm = (int)segm;
    L->name_off = malloc((ni ? ni : 1) * sizeof(size_t));
    L->w = malloc((ni ? ni : 1) * sizeof(uint32_t));
    L->h = malloc((ni ? ni : 1) * sizeof(uint32_t));
    L->ofirst = malloc((ni + 1) * sizeof(int));
    L->cls = malloc((no ? no : 1) * sizeof(uint16_t));
    L->box = malloc((no ? no : 1) * 4 * sizeof(double));
    L->pfirst = malloc((no + 1) * sizeof(size_t));
    c->table_size = 16;
    while (c->table_size < 2 * ni) c->table_size *= 2;
    c->table = calloc(c->table_size, sizeof(int));
    if (!L->name_off || !L->w || !L->h || !L->ofirst || !L->cls || !L->box || !L->pfirst || !c->table) return pc_fail(c, 1, "out of memory");
    L->ofirst[0] = 0;
    for (i = 0;; ++i) {
        uint64_t w, h, n;
        size_t nl, slot;
        uint64_t hh;
        int line;
        if (c->pos >= c->len) {
            if ((uint64_t)i < ni) return pc_fail(c, c->line + 1, "file ends: expected image %d of %d", i + 1, (int)ni);
            break;
        }
        if (!next_line(c, &ls, &le)) return -1;
        line = c->line;
        if ((uint64_t)i >= ni) return pc_fail(c, line, "more images than the header says (%d)", (int)ni);
        p = ls;
        for (k = 0; k < 5; ++k)
            if (!next_field(&p, le, &f[k], &fn[k])) return pc_fail(c, line, "bad image line");
        if (p <= le || fn[0] != 1 || f[0][0] != 'I') return pc_fail(c, line, "bad image line");
        nl = fn[1];
        if (nl < 1 || nl > 255 || memchr(f[1], '/', nl)) return pc_fail(c, line, "bad image name");
        hh = fnv_bytes(14695981039346656037ULL, f[1], nl);
        for (slot = (size_t)(hh & (c->table_size - 1)); c->table[slot]; slot = (slot + 1) & (c->table_size - 1)) {
            const char *other = L->names + L->name_off[c->table[slot] - 1];
            if (strlen(other) == nl && memcmp(other, f[1], nl) == 0) return pc_fail(c, line, "duplicate image name");
        }
        if (!canon(f[2], fn[2], AY_MAX_SIDE, &w) || w < 1) return pc_fail(c, line, "bad width");
        if (!canon(f[3], fn[3], AY_MAX_SIDE, &h) || h < 1) return pc_fail(c, line, "bad height");
        if (!canon(f[4], fn[4], no - (uint64_t)objs, &n)) return pc_fail(c, line, "bad object count");
        if (!grow((void **)&L->names, &c->names_cap, c->names_len + nl + 1, 1)) return pc_fail(c, line, "out of memory");
        memcpy(L->names + c->names_len, f[1], nl);
        L->names[c->names_len + nl] = 0;
        L->name_off[i] = c->names_len;
        c->names_len += nl + 1;
        c->table[slot] = i + 1;
        L->w[i] = (uint32_t)w;
        L->h[i] = (uint32_t)h;
        for (k = 0; k < n; ++k) {
            if (c->pos >= c->len) return pc_fail(c, c->line + 1, "file ends: image %d has %d objects, found %d", i + 1, (int)n, (int)k);
            if (!next_line(c, &ls, &le)) return -1;
            if (parse_object(c, ls, le, objs, (int)w, (int)h)) return -1;
            ++objs;
        }
        L->ofirst[i + 1] = objs;
    }
    if ((uint64_t)objs != no) return pc_fail(c, c->line + 1, "the lines hold %d objects, the header says %d", objs, (int)no);
    L->pfirst[no] = L->np;
    if (!grow((void **)&L->poff, &c->poff_cap, L->np + 2, sizeof(uint64_t))) return pc_fail(c, c->line, "out of memory");
    L->poff[L->np] = c->pool_len;
    // exact sizes, the index sorted by name
    if (c->pool_len) {
        double *q = realloc(L->pool, c->pool_len * sizeof(double));
        if (q) L->pool = q;
    }
    L->sorted = malloc((ni ? ni : 1) * sizeof(name_ref));
    if (!L->sorted) return pc_fail(c, c->line, "out of memory");
    for (i = 0; i < L->ni; ++i) {
        L->sorted[i].s = L->names + L->name_off[i];
        L->sorted[i].idx = i;
    }
    qsort(L->sorted, (size_t)L->ni, sizeof(name_ref), cmp_name);
    return 0;
}

int ayolo_labels_parse(const char *name, const char *buf, size_t len, ayolo_labels **out, char *err, size_t errlen)
{
    pc_t c;
    int r;
    memset(&c, 0, sizeof c);
    c.name = name ? name : "";
    c.buf = buf;
    c.len = len;
    c.err = err;
    c.errlen = errlen;
    if (err && errlen) err[0] = 0;
    c.L = calloc(1, sizeof(ayolo_labels));
    if (!c.L) {
        if (err && errlen) snprintf(err, errlen, "%s: out of memory", c.name);
        *out = 0;
        return -1;
    }
    r = parse_all(&c);
    free(c.table);
    if (r) {
        ayolo_labels_free(c.L);
        *out = 0;
        return -1;
    }
    *out = c.L;
    return 0;
}

int ayolo_labels_read(const char *path, ayolo_labels **out, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    char *buf;
    long n;
    size_t got;
    int r;
    *out = 0;
    if (!f) {
        if (err && errlen) snprintf(err, errlen, "cannot open %s", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        if (err && errlen) snprintf(err, errlen, "cannot read %s", path);
        return -1;
    }
    buf = malloc((size_t)n ? (size_t)n : 1);
    if (!buf) {
        fclose(f);
        if (err && errlen) snprintf(err, errlen, "%s: out of memory", path);
        return -1;
    }
    got = n ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        if (err && errlen) snprintf(err, errlen, "cannot read %s", path);
        return -1;
    }
    r = ayolo_labels_parse(path, buf, (size_t)n, out, err, errlen);
    free(buf);
    return r;
}

int ayolo_labels_find(const ayolo_labels *L, const char *base)
{
    int lo = 0, hi;
    if (!L || !base) return -1;
    hi = L->ni - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2, c = strcmp(base, L->sorted[mid].s);
        if (c == 0) return L->sorted[mid].idx;
        if (c < 0) hi = mid - 1;
        else lo = mid + 1;
    }
    return -1;
}

void ayolo_labels_info(const ayolo_labels *L, int *ni, int *nc, int *no, int *segm)
{
    *ni = L->ni;
    *nc = L->nc;
    *no = L->no;
    *segm = L->segm;
}

void ayolo_labels_image(const ayolo_labels *L, int i, const char **name, int *w, int *h, int *first, int *nobj)
{
    *name = L->names + L->name_off[i];
    *w = (int)L->w[i];
    *h = (int)L->h[i];
    *first = L->ofirst[i];
    *nobj = L->ofirst[i + 1] - L->ofirst[i];
}

void ayolo_labels_object(const ayolo_labels *L, int o, int *cls, double box[4], int *npoly)
{
    *cls = L->cls[o];
    memcpy(box, L->box + 4 * (size_t)o, 4 * sizeof(double));
    *npoly = (int)(L->pfirst[o + 1] - L->pfirst[o]);
}

void ayolo_labels_poly(const ayolo_labels *L, int o, int q, const double **xy, int *k)
{
    size_t g = L->pfirst[o] + (size_t)q;
    *xy = L->pool + L->poff[g];
    *k = (int)((L->poff[g + 1] - L->poff[g]) / 2);
}

uint64_t ayolo_labels_hash(const ayolo_labels *L)
{
    uint64_t h = 14695981039346656037ULL;
    int i, o, q, v;
    int32_t head[4];
    head[0] = L->ni;
    head[1] = L->nc;
    head[2] = L->no;
    head[3] = L->segm;
    h = fnv_bytes(h, head, sizeof head);
    for (i = 0; i < L->ni; ++i) {
        const char *name = L->names + L->name_off[i];
        int32_t dims[3];
        dims[0] = (int32_t)L->w[i];
        dims[1] = (int32_t)L->h[i];
        dims[2] = L->ofirst[i + 1] - L->ofirst[i];
        h = fnv_bytes(h, name, strlen(name) + 1);
        h = fnv_bytes(h, dims, sizeof dims);
    }
    for (o = 0; o < L->no; ++o) {
        uint32_t c = L->cls[o], np = (uint32_t)(L->pfirst[o + 1] - L->pfirst[o]);
        h = fnv_bytes(h, &c, sizeof c);
        h = fnv_bytes(h, L->box + 4 * (size_t)o, 4 * sizeof(double));
        h = fnv_bytes(h, &np, sizeof np);
        for (q = 0; q < (int)np; ++q) {
            size_t g = L->pfirst[o] + (size_t)q;
            uint32_t k = (uint32_t)((L->poff[g + 1] - L->poff[g]) / 2);
            h = fnv_bytes(h, &k, sizeof k);
            for (v = 0; v < (int)(2 * k); ++v) h = fnv_bytes(h, &L->pool[L->poff[g] + (uint64_t)v], sizeof(double));
        }
    }
    return h;
}

// ================================================================ the generator (splitmix64, D15)
#define AY_GAMMA 0x9E3779B97F4A7C15ULL

static uint64_t mix64(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t ayolo_next(uint64_t *st)
{
    *st += AY_GAMMA;
    return mix64(*st);
}

double ayolo_u01(uint64_t *st)
{
    return (double)(ayolo_next(st) >> 11) * (1.0 / 9007199254740992.0);
}

int ayolo_below(uint64_t *st, int n)
{
    double u = ayolo_u01(st);
    int v;
    if (n < 1) return 0;
    v = (int)floor(u * (double)n);
    return v > n - 1 ? n - 1 : v;
}

uint64_t ayolo_state(uint64_t seed, uint64_t j)
{
    return mix64(seed + (j + 1) * AY_GAMMA);
}

// ================================================================ parameters (D20)
ayolo_params ayolo_params_default(void)
{
    ayolo_params P;
    P.mosaic = 1.0f;
    P.scale = 0.5f;
    P.translate = 0.1f;
    P.flip_lr = 0.5f;
    P.hsv_h = 0.015f;
    P.hsv_s = 0.7f;
    P.hsv_v = 0.4f;
    P.area_thr = 0.1f;
    return P;
}

int ayolo_params_check(const ayolo_params *P, char *err, size_t n)
{
    struct { const char *name; float v, hi; int below; } f[8];
    int i;
    f[0].name = "mosaic";    f[0].v = P->mosaic;    f[0].hi = 1.0f; f[0].below = 0;
    f[1].name = "scale";     f[1].v = P->scale;     f[1].hi = 1.0f; f[1].below = 1;
    f[2].name = "translate"; f[2].v = P->translate; f[2].hi = 0.5f; f[2].below = 0;
    f[3].name = "flip_lr";   f[3].v = P->flip_lr;   f[3].hi = 1.0f; f[3].below = 0;
    f[4].name = "hsv_h";     f[4].v = P->hsv_h;     f[4].hi = 1.0f; f[4].below = 0;
    f[5].name = "hsv_s";     f[5].v = P->hsv_s;     f[5].hi = 1.0f; f[5].below = 0;
    f[6].name = "hsv_v";     f[6].v = P->hsv_v;     f[6].hi = 1.0f; f[6].below = 0;
    f[7].name = "area_thr";  f[7].v = P->area_thr;  f[7].hi = 1.0f; f[7].below = 0;
    for (i = 0; i < 8; ++i) {
        int ok = isfinite(f[i].v) && f[i].v >= 0.0f && (f[i].below ? f[i].v < f[i].hi : f[i].v <= f[i].hi);
        if (!ok) {
            if (err && n) {
                if (f[i].below) snprintf(err, n, "%s must be from 0 to below %g", f[i].name, (double)f[i].hi);
                else snprintf(err, n, "%s must be from 0 to %g", f[i].name, (double)f[i].hi);
            }
            return -1;
        }
    }
    return 0;
}

int ayolo_params_read(list *options, ayolo_params *P, char *err, size_t n)
{
    static const char *keys[8] = {"mosaic", "scale", "translate", "flip_lr", "hsv_h", "hsv_s", "hsv_v", "area_thr"};
    float *fld[8];
    int i;
    *P = ayolo_params_default();
    fld[0] = &P->mosaic; fld[1] = &P->scale; fld[2] = &P->translate; fld[3] = &P->flip_lr;
    fld[4] = &P->hsv_h; fld[5] = &P->hsv_s; fld[6] = &P->hsv_v; fld[7] = &P->area_thr;
    for (i = 0; i < 8; ++i) {
        char *s = option_find(options, (char *)keys[i]), *end;
        double v;
        if (!s) continue;
        v = strtod(s, &end);
        if (end == s || *end != 0) {
            if (err && n) snprintf(err, n, "%s is not a number: %s", keys[i], s);
            return -1;
        }
        *fld[i] = (float)v;
    }
    return ayolo_params_check(P, err, n);
}

// ================================================================ the source over a list of paths (D22, D23)
static const char *base_name(const char *path)
{
    const char *b = strrchr(path, '/');
    return b ? b + 1 : path;
}

static int paths_entry(void *ctx, int p, char *err, size_t n)
{
    ayolo_paths *s = ctx;
    int idx;
    if (p < 0 || p >= s->m) {
        snprintf(err, n, "position %d is outside the list of %d images", p, s->m);
        return -1;
    }
    idx = ayolo_labels_find(s->L, base_name(s->paths[p]));
    if (idx < 0) {
        snprintf(err, n, "%s is not in the packed file", s->paths[p]);
        return -1;
    }
    return idx;
}

static int paths_load(void *ctx, int p, image *out, char *err, size_t n)
{
    ayolo_paths *s = ctx;
    const char *path;
    const char *name;
    int idx, w, h, first, nobj;
    FILE *f;
    image im;
    if (p < 0 || p >= s->m) {
        snprintf(err, n, "position %d is outside the list of %d images", p, s->m);
        return -1;
    }
    path = s->paths[p];
    f = fopen(path, "rb");   // load_image_stb exits with status 0 on a file it cannot read: probe first
    if (!f) {
        snprintf(err, n, "cannot open %s", path);
        return -1;
    }
    fclose(f);
    idx = ayolo_labels_find(s->L, base_name(path));
    if (idx < 0) {
        snprintf(err, n, "%s is not in the packed file", path);
        return -1;
    }
    ayolo_labels_image(s->L, idx, &name, &w, &h, &first, &nobj);
    im = load_image_color((char *)path, 0, 0);   // a corrupt but openable image still ends in load_image_stb's exit (spec section 5)
    if (!im.data || im.c != 3 || im.w != w || im.h != h) {
        snprintf(err, n, "image %s is %dx%d, the packed file says %dx%d", path, im.w, im.h, w, h);
        free_image(im);
        return -1;
    }
    *out = im;
    return 0;
}

void ayolo_source_paths(ayolo_source *s, ayolo_paths *store, const ayolo_labels *L, char **paths, int m)
{
    store->L = L;
    store->paths = paths;
    store->m = m;
    s->n = m;
    s->entry = paths_entry;
    s->load = paths_load;
    s->ctx = store;
}

// ================================================================ the sampler (D15 to D19, D23)
#define AY_BORDER (114.0f / 255.0f)

typedef struct {
    int pos, packed, w, h;
    long nw, nh, padx, pady;
    double rx, ry;
} tile_t;

typedef struct {
    double s, tx, ty, cx, cy, W;
    int flip;
} aff_t;

// q = s (p - c) + t, then the flip q.x = W - q.x (D17)
static void aff_map(const aff_t *A, double px, double py, double *qx, double *qy)
{
    double x = A->s * (px - A->cx) + A->tx;
    double y = A->s * (py - A->cy) + A->ty;
    if (A->flip) x = A->W - x;
    *qx = x;
    *qy = y;
}

static double dmin(double a, double b) { return a < b ? a : b; }
static double dmax(double a, double b) { return a > b ? a : b; }

// ---- one Sutherland-Hodgman pass of a polygon against `axis >= bound` (ge) or `axis <= bound`; returns the new point count (at most 2n)
static int sh_pass(const double *in, int n, int axis, double bound, int ge, double *out)
{
    int i, m = 0;
    for (i = 0; i < n; ++i) {
        const double *a = in + 2 * (size_t)((i + n - 1) % n), *b = in + 2 * (size_t)i;
        int ina = ge ? a[axis] >= bound : a[axis] <= bound;
        int inb = ge ? b[axis] >= bound : b[axis] <= bound;
        double hit[2] = {0, 0};
        if (ina != inb) {
            double t = (bound - a[axis]) / (b[axis] - a[axis]);
            hit[0] = a[0] + t * (b[0] - a[0]);
            hit[1] = a[1] + t * (b[1] - a[1]);
            hit[axis] = bound;
        }
        if (inb) {
            if (!ina) {
                out[2 * (size_t)m] = hit[0];
                out[2 * (size_t)m + 1] = hit[1];
                ++m;
            }
            out[2 * (size_t)m] = b[0];
            out[2 * (size_t)m + 1] = b[1];
            ++m;
        } else if (ina) {
            out[2 * (size_t)m] = hit[0];
            out[2 * (size_t)m + 1] = hit[1];
            ++m;
        }
    }
    return m;
}

// The polygon of n points (in, 2n doubles) clipped to [x1,x2] x [y1,y2]: left, right, top, bottom. Returns a malloc'd copy of the result
// and its point count in *m (NULL with *m = 0 when nothing is left, or on out of memory: *m = -1).
static double *sh_clip(const double *in, int n, double x1, double y1, double x2, double y2, int *m)
{
    size_t cap = 16 * (size_t)n + 16;
    double *a = malloc(2 * cap * sizeof(double)), *b = malloc(2 * cap * sizeof(double)), *res;
    int k;
    *m = 0;
    if (!a || !b) {
        free(a);
        free(b);
        *m = -1;
        return 0;
    }
    k = sh_pass(in, n, 0, x1, 1, a);
    if (k) k = sh_pass(a, k, 0, x2, 0, b);
    if (k) k = sh_pass(b, k, 1, y1, 1, a);
    if (k) k = sh_pass(a, k, 1, y2, 0, b);
    free(a);
    if (!k) {
        free(b);
        return 0;
    }
    res = realloc(b, 2 * (size_t)k * sizeof(double));
    *m = k;
    return res ? res : b;
}

// ---- the colours (D18)
static void hsv_apply(float *x, size_t plane, double gh, double gs, double gv)
{
    size_t i;
    for (i = 0; i < plane; ++i) {
        double r = x[i], g = x[plane + i], b = x[2 * plane + i];
        double mx = dmax(r, dmax(g, b)), mn = dmin(r, dmin(g, b)), d = mx - mn;
        double h = 0, s = mx > 0 ? d / mx : 0, v = mx, hp, f, p, q, t;
        int sector;
        if (d > 0) {
            if (mx == r) {
                h = (g - b) / d;
                if (h < 0) h += 6;
            } else if (mx == g) h = (b - r) / d + 2;
            else h = (r - g) / d + 4;
            h /= 6;
        }
        h = h * gh;
        h -= floor(h);
        s = dmin(s * gs, 1.0);
        v = dmin(v * gv, 1.0);
        hp = h * 6;
        sector = (int)floor(hp);
        if (sector > 5) sector = 0;
        f = hp - sector;
        p = v * (1 - s);
        q = v * (1 - s * f);
        t = v * (1 - s * (1 - f));
        switch (sector) {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
        }
        x[i] = (float)r;
        x[plane + i] = (float)g;
        x[2 * plane + i] = (float)b;
    }
}

// ---- the taps of one axis of a tile: for every output index the covered flag, the two source indices and the weight of the second
typedef struct {
    unsigned char *ok;
    int *i0, *i1;
    float *f;
    int first, last;     // the first and the last covered index, -1 when none
} axis_t;

static void axis_taps(axis_t *ax, int n, int flip, double dim, double t, double s, double c, double pad, long len, double r, double canvas, int srclen)
{
    int i;
    ax->first = ax->last = -1;
    for (i = 0; i < n; ++i) {
        double q = i + 0.5, p;
        if (flip) q = dim - q;
        p = (q - t) / s + c;
        if (pad <= p && p < pad + (double)len && 0.0 <= p && p < canvas) {
            double a = (p - pad) / r - 0.5, fl = floor(a);
            long i0 = (long)fl, i1 = i0 + 1;
            if (i0 < 0) i0 = 0;
            if (i0 > srclen - 1) i0 = srclen - 1;
            if (i1 < 0) i1 = 0;
            if (i1 > srclen - 1) i1 = srclen - 1;
            ax->ok[i] = 1;
            ax->i0[i] = (int)i0;
            ax->i1[i] = (int)i1;
            ax->f[i] = (float)(a - fl);
            if (ax->first < 0) ax->first = i;
            ax->last = i;
        } else ax->ok[i] = 0;
    }
}

static void render_tile(float *x, int W, int H, const image *im, const tile_t *tl, const aff_t *A, double Cw, double Ch, axis_t *ax, axis_t *ay)
{
    int i, j, c, w = im->w, h = im->h;
    axis_taps(ax, W, A->flip, A->W, A->tx, A->s, A->cx, (double)tl->padx, tl->nw, tl->rx, Cw, w);
    axis_taps(ay, H, 0, 0.0, A->ty, A->s, A->cy, (double)tl->pady, tl->nh, tl->ry, Ch, h);
    if (ax->first < 0 || ay->first < 0) return;
    for (j = ay->first; j <= ay->last; ++j) {
        float fy, gy;
        if (!ay->ok[j]) continue;
        fy = ay->f[j];
        gy = 1.0f - fy;
        for (c = 0; c < 3; ++c) {
            const float *pl = im->data + (size_t)c * w * h;
            const float *r0 = pl + (size_t)ay->i0[j] * w, *r1 = pl + (size_t)ay->i1[j] * w;
            float *dst = x + ((size_t)c * H + j) * W;
            for (i = ax->first; i <= ax->last; ++i) {
                float fx, gx, h0, h1;
                if (!ax->ok[i]) continue;
                fx = ax->f[i];
                gx = 1.0f - fx;
                h0 = gx * r0[ax->i0[i]] + fx * r0[ax->i1[i]];
                h1 = gx * r1[ax->i0[i]] + fx * r1[ax->i1[i]];
                dst[i] = gy * h0 + fy * h1;
            }
        }
    }
}

// ---- the survivors: a row and the clipped parts of its object
typedef struct {
    int cls;
    double box[4];
    int np;
    int *k;
    double **xy;
} row_t;

static void row_free(row_t *r)
{
    int q;
    for (q = 0; q < r->np; ++q) free(r->xy[q]);
    free(r->xy);
    free(r->k);
    memset(r, 0, sizeof *r);
}

static int sample_fail(char *err, size_t errlen, const char *fmt, ...)
{
    va_list ap;
    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

int ayolo_sample_u(const ayolo_labels *L, const ayolo_source *src, int p0, int W, int H, const ayolo_params *P, const double *u, int max, float *x, float *rows, float *plane,
                   ayolo_stats *stats, char *err, size_t errlen)
{
    ayolo_stats local;
    tile_t tl[4];
    aff_t A;
    int k, nt, mosaic, nset, S, i, j, q, wp = 0, hp = 0, rc = -1, nrows = 0, cap_rows, total_obj = 0;
    long Cw, Ch;
    double Rx1, Ry1, Rx2, Ry2, thr;
    row_t *rw = 0;
    axis_t ax, ay;
    char msg[256];
    image im;
    if (!stats) stats = &local;
    memset(stats, 0, sizeof *stats);
    memset(&ax, 0, sizeof ax);
    memset(&ay, 0, sizeof ay);
    if (!L || !src || !P || !u || !x) return sample_fail(err, errlen, "a null argument");
    if (W <= 0 || H <= 0) return sample_fail(err, errlen, "the net size %dx%d is not positive", W, H);
    if (max < 0) return sample_fail(err, errlen, "max %d is negative", max);
    if (max > 0 && !rows) return sample_fail(err, errlen, "rows is NULL");
    if (src->n <= 0 || !src->entry || !src->load) return sample_fail(err, errlen, "the source holds no image");
    if (p0 < 0 || p0 >= src->n) return sample_fail(err, errlen, "p0 %d is outside the %d positions of the source", p0, src->n);
    for (k = 0; k < 13; ++k) {
        double v = u[k];
        if (!(v >= 0.0 && v < 1.0)) return sample_fail(err, errlen, "u[%d] = %g is outside [0, 1)", k, v);
    }
    if (ayolo_params_check(P, msg, sizeof msg)) return sample_fail(err, errlen, "%s", msg);
    if (plane) {
        if (mask_plane_size(W, H, &wp, &hp)) return sample_fail(err, errlen, "a plane needs a net size that is a multiple of 4, this one is %dx%d", W, H);
        if (!L->segm) return sample_fail(err, errlen, "a plane needs a packed file with polygons, this one has none");
    }
    mosaic = u[0] < (double)P->mosaic;
    if (mosaic && (W != H || (W & 1))) return sample_fail(err, errlen, "mosaic needs a square net of even side, this one is %dx%d", W, H);
    nset = src->n;
    nt = mosaic ? 4 : 1;
    S = W;
    // ---- the tiles (D16)
    tl[0].pos = p0;
    for (k = 1; k < 4; ++k) {
        int pos = (int)floor(u[k] * (double)nset);
        tl[k].pos = pos > nset - 1 ? nset - 1 : pos;
    }
    for (k = 0; k < nt; ++k) {
        int e = src->entry(src->ctx, tl[k].pos, msg, sizeof msg);
        if (e < 0 || e >= L->ni) {
            if (e >= L->ni) snprintf(msg, sizeof msg, "the source maps position %d to image %d, the packed file holds %d", tl[k].pos, e, L->ni);
            return sample_fail(err, errlen, "%s", msg);
        }
        tl[k].packed = e;
        tl[k].w = (int)L->w[e];
        tl[k].h = (int)L->h[e];
        total_obj += L->ofirst[e + 1] - L->ofirst[e];
    }
    if (mosaic) {
        int a = (int)floor(u[4] * (double)S), b = (int)floor(u[5] * (double)S);
        long xc, yc;
        if (a > S - 1) a = S - 1;
        if (b > S - 1) b = S - 1;
        xc = S / 2 + a;
        yc = S / 2 + b;
        Cw = Ch = 2L * S;
        for (k = 0; k < 4; ++k) {
            long w = tl[k].w, h = tl[k].h, m = w > h ? w : h;
            tl[k].nw = (w * S + m - 1) / m;
            tl[k].nh = (h * S + m - 1) / m;
        }
        tl[0].padx = xc - tl[0].nw; tl[0].pady = yc - tl[0].nh;
        tl[1].padx = xc;            tl[1].pady = yc - tl[1].nh;
        tl[2].padx = xc - tl[2].nw; tl[2].pady = yc;
        tl[3].padx = xc;            tl[3].pady = yc;
    } else {
        long w = tl[0].w, h = tl[0].h;
        Cw = W;
        Ch = H;
        if ((long)W * h <= (long)H * w) {
            tl[0].nw = W;
            tl[0].nh = (h * W + w - 1) / w;
        } else {
            tl[0].nh = H;
            tl[0].nw = (w * H + h - 1) / h;
        }
        tl[0].padx = (W - tl[0].nw) / 2;
        tl[0].pady = (H - tl[0].nh) / 2;
    }
    for (k = 0; k < nt; ++k) {
        tl[k].rx = (double)tl[k].nw / (double)tl[k].w;
        tl[k].ry = (double)tl[k].nh / (double)tl[k].h;
    }
    // ---- the affine (D17)
    {
        double scale = P->scale, tr = P->translate;
        A.s = 1.0 - scale + 2.0 * scale * u[6];
        A.tx = (0.5 - tr + 2.0 * tr * u[7]) * (double)W;
        A.ty = (0.5 - tr + 2.0 * tr * u[8]) * (double)H;
        A.cx = (double)Cw / 2.0;
        A.cy = (double)Ch / 2.0;
        A.W = (double)W;
        A.flip = u[9] < (double)P->flip_lr;
    }
    thr = (double)P->area_thr;
    {   // the visible rectangle: [0,W] x [0,H] and the image of the canvas under the affine and the flip
        double ux, uy, vx, vy;
        aff_map(&A, 0.0, 0.0, &ux, &uy);
        aff_map(&A, (double)Cw, (double)Ch, &vx, &vy);
        Rx1 = dmax(dmin(ux, vx), 0.0);
        Rx2 = dmin(dmax(ux, vx), (double)W);
        Ry1 = dmax(dmin(uy, vy), 0.0);
        Ry2 = dmin(dmax(uy, vy), (double)H);
    }
    // ---- the pixels: the border, then each tile by inverse mapping
    {
        size_t n3 = (size_t)3 * (size_t)W * (size_t)H, e;
        for (e = 0; e < n3; ++e) x[e] = AY_BORDER;
    }
    ax.ok = malloc((size_t)W);
    ax.i0 = malloc((size_t)W * sizeof(int));
    ax.i1 = malloc((size_t)W * sizeof(int));
    ax.f = malloc((size_t)W * sizeof(float));
    ay.ok = malloc((size_t)H);
    ay.i0 = malloc((size_t)H * sizeof(int));
    ay.i1 = malloc((size_t)H * sizeof(int));
    ay.f = malloc((size_t)H * sizeof(float));
    cap_rows = max < total_obj ? max : total_obj;
    rw = calloc((size_t)(cap_rows > 0 ? cap_rows : 1), sizeof(row_t));
    if (!ax.ok || !ax.i0 || !ax.i1 || !ax.f || !ay.ok || !ay.i0 || !ay.i1 || !ay.f || !rw) {
        sample_fail(err, errlen, "out of memory");
        goto done;
    }
    for (k = 0; k < nt; ++k) {
        if (src->load(src->ctx, tl[k].pos, &im, msg, sizeof msg)) {
            sample_fail(err, errlen, "%s", msg);
            goto done;
        }
        if (im.c != 3 || im.w != tl[k].w || im.h != tl[k].h || !im.data) {
            sample_fail(err, errlen, "image %d is %dx%d, the packed file says %dx%d", tl[k].pos, im.w, im.h, tl[k].w, tl[k].h);
            free_image(im);
            goto done;
        }
        render_tile(x, W, H, &im, &tl[k], &A, (double)Cw, (double)Ch, &ax, &ay);
        free_image(im);
    }
    if (P->hsv_h > 0.0f || P->hsv_s > 0.0f || P->hsv_v > 0.0f) {
        double gh = 1.0 + (2.0 * u[10] - 1.0) * (double)P->hsv_h;
        double gs = 1.0 + (2.0 * u[11] - 1.0) * (double)P->hsv_s;
        double gv = 1.0 + (2.0 * u[12] - 1.0) * (double)P->hsv_v;
        hsv_apply(x, (size_t)W * (size_t)H, gh, gs, gv);
    }
    // ---- the objects (D19)
    if (max > 0) memset(rows, 0, (size_t)5 * (size_t)max * sizeof(float));
    stats->mosaic = mosaic;
    stats->objects = total_obj;
    for (k = 0; k < nt; ++k) {
        int e = tl[k].packed, o;
        for (o = L->ofirst[e]; o < L->ofirst[e + 1]; ++o) {
            double *b0 = L->box + 4 * (size_t)o;
            double X1 = tl[k].rx * b0[0] + (double)tl[k].padx, Y1 = tl[k].ry * b0[1] + (double)tl[k].pady;
            double X2 = tl[k].rx * b0[2] + (double)tl[k].padx, Y2 = tl[k].ry * b0[3] + (double)tl[k].pady;
            double w1 = dmin(X2, (double)Cw) - dmax(X1, 0.0), h1 = dmin(Y2, (double)Ch) - dmax(Y1, 0.0), a1, b2[4], w2, h2, a2;
            size_t np = L->pfirst[o + 1] - L->pfirst[o];
            int usepoly = plane && np > 0, nparts = 0, outside = 0, ok;
            double **parts = 0;
            int *pk = 0;
            a1 = w1 * h1;
            if (usepoly) {
                double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
                parts = calloc(np, sizeof(double *));
                pk = calloc(np, sizeof(int));
                if (!parts || !pk) {
                    free(parts);
                    free(pk);
                    sample_fail(err, errlen, "out of memory");
                    goto done;
                }
                for (q = 0; q < (int)np; ++q) {
                    size_t g = L->pfirst[o] + (size_t)q;
                    const double *xy = L->pool + L->poff[g];
                    int n = (int)((L->poff[g + 1] - L->poff[g]) / 2), m;
                    double *mapped = malloc(2 * (size_t)n * sizeof(double)), *cl;
                    if (!mapped) {
                        for (j = 0; j < nparts; ++j) free(parts[j]);
                        free(parts);
                        free(pk);
                        sample_fail(err, errlen, "out of memory");
                        goto done;
                    }
                    for (i = 0; i < n; ++i) {
                        double pxx = tl[k].rx * xy[2 * (size_t)i] + (double)tl[k].padx, pyy = tl[k].ry * xy[2 * (size_t)i + 1] + (double)tl[k].pady;
                        aff_map(&A, pxx, pyy, &mapped[2 * (size_t)i], &mapped[2 * (size_t)i + 1]);
                    }
                    cl = sh_clip(mapped, n, Rx1, Ry1, Rx2, Ry2, &m);
                    free(mapped);
                    if (m < 0) {
                        for (j = 0; j < nparts; ++j) free(parts[j]);
                        free(parts);
                        free(pk);
                        sample_fail(err, errlen, "out of memory");
                        goto done;
                    }
                    if (m == 0) continue;
                    for (i = 0; i < m; ++i) {
                        lo[0] = dmin(lo[0], cl[2 * (size_t)i]);
                        hi[0] = dmax(hi[0], cl[2 * (size_t)i]);
                        lo[1] = dmin(lo[1], cl[2 * (size_t)i + 1]);
                        hi[1] = dmax(hi[1], cl[2 * (size_t)i + 1]);
                    }
                    parts[nparts] = cl;
                    pk[nparts] = m;
                    ++nparts;
                }
                if (nparts == 0) outside = 1;
                b2[0] = lo[0]; b2[1] = lo[1]; b2[2] = hi[0]; b2[3] = hi[1];
            } else {
                double gx1, gy1, gx2, gy2;
                aff_map(&A, X1, Y1, &gx1, &gy1);
                aff_map(&A, X2, Y2, &gx2, &gy2);
                b2[0] = dmax(dmin(gx1, gx2), Rx1);
                b2[1] = dmax(dmin(gy1, gy2), Ry1);
                b2[2] = dmin(dmax(gx1, gx2), Rx2);
                b2[3] = dmin(dmax(gy1, gy2), Ry2);
            }
            w2 = b2[2] - b2[0];
            h2 = b2[3] - b2[1];
            a2 = w2 * h2;
            if (!outside && (w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0)) outside = 1;
            ok = 0;
            if (outside) ++stats->outside;
            else {
                ok = w2 > 2.0 && h2 > 2.0 && w2 < 100.0 * h2 && h2 < 100.0 * w2 && a2 > thr * a1 * A.s * A.s;
                if (!ok) ++stats->filtered;
            }
            if (ok && nrows < max) {
                row_t *r = &rw[nrows++];
                r->cls = L->cls[o];
                memcpy(r->box, b2, sizeof b2);
                r->np = usepoly ? nparts : 0;
                if (usepoly && nparts > 0) {
                    r->k = pk;
                    r->xy = parts;
                    parts = 0;
                    pk = 0;
                }
            } else if (ok) ++stats->cut;
            if (parts) {
                for (q = 0; q < nparts; ++q) free(parts[q]);
                free(parts);
            }
            free(pk);
        }
    }
    stats->kept = nrows;
    for (j = 0; j < nrows; ++j) {
        float *r = rows + 5 * (size_t)j;
        r[0] = (float)((rw[j].box[0] + rw[j].box[2]) / 2.0 / (double)W);
        r[1] = (float)((rw[j].box[1] + rw[j].box[3]) / 2.0 / (double)H);
        r[2] = (float)((rw[j].box[2] - rw[j].box[0]) / (double)W);
        r[3] = (float)((rw[j].box[3] - rw[j].box[1]) / (double)H);
        r[4] = (float)rw[j].cls;
    }
    if (plane) {
        mask_obj *mo = calloc((size_t)(nrows > 0 ? nrows : 1), sizeof(mask_obj));
        const char *why = "";
        int r;
        if (!mo) {
            sample_fail(err, errlen, "out of memory");
            goto done;
        }
        for (j = 0; j < nrows; ++j) {
            mo[j].npoly = rw[j].np;
            mo[j].xy = (const double *const *)rw[j].xy;
            mo[j].k = rw[j].k;
            mo[j].rle = 0;
        }
        r = mask_plane_build(plane, W, H, mo, nrows, &why);
        free(mo);
        if (r) {
            sample_fail(err, errlen, "the plane could not be built: %s", why);
            goto done;
        }
    }
    rc = 0;
done:
    if (rw) {
        for (j = 0; j < cap_rows; ++j) row_free(&rw[j]);
        free(rw);
    }
    free(ax.ok); free(ax.i0); free(ax.i1); free(ax.f);
    free(ay.ok); free(ay.i0); free(ay.i1); free(ay.f);
    return rc;
}

int ayolo_sample(const ayolo_labels *L, const ayolo_source *src, int p0, int W, int H, const ayolo_params *P, uint64_t *rng, int max, float *x, float *rows, float *plane,
                 ayolo_stats *stats, char *err, size_t errlen)
{
    double u[13];
    int k;
    for (k = 0; k < 13; ++k) u[k] = ayolo_u01(rng);
    return ayolo_sample_u(L, src, p0, W, H, P, u, max, x, rows, plane, stats, err, errlen);
}

// ================================================================ the loader (D24)
static void ay_die(const char *fmt, ...)
{
    va_list ap;
    fputs("ayolo: ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
    exit(1);
}

data load_data_ayolo(load_args a)
{
    data d;
    const ayolo_labels *L = (const ayolo_labels *)a.ay_labels;
    ayolo_source src;
    ayolo_paths store;
    char msg[512];
    int ni, nc, no, segm, wp = 0, hp = 0, ycols, j, W = a.w, H = a.h;
    memset(&d, 0, sizeof d);
    if (!L) ay_die("AYOLO_DATA needs ay_labels");
    if (a.m <= 0 || !a.paths) ay_die("the list of images is empty");
    if (a.n < 0 || a.num_boxes < 0) ay_die("n %d and max boxes %d must not be negative", a.n, a.num_boxes);
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    if (a.classes != nc) ay_die("classes: the net has %d, the packed file %d", a.classes, nc);
    if (a.ay_plane && !segm) ay_die("the net has a plane, the packed file has no polygons");
    if (ayolo_params_check(&a.ay, msg, sizeof msg)) ay_die("%s", msg);
    if (W <= 0 || H <= 0) ay_die("the net size %dx%d is not positive", W, H);
    if (a.ay.mosaic > 0.0f && (W != H || (W & 1))) ay_die("mosaic needs a square net of even side, this one is %dx%d", W, H);
    if (a.ay_plane && mask_plane_size(W, H, &wp, &hp)) ay_die("the net size %dx%d is not a multiple of 4, the plane needs it", W, H);
    ycols = 5 * a.num_boxes + (a.ay_plane ? wp * hp : 0);
    d.shallow = 0;
    d.w = W;
    d.h = H;
    d.X = make_matrix(a.n, 3 * W * H);
    d.y = make_matrix(a.n, ycols);
    ayolo_source_paths(&src, &store, L, a.paths, a.m);
    for (j = 0; j < a.n; ++j) {
        uint64_t st = ayolo_state((uint64_t)a.ay_seed, (uint64_t)(a.ay_first + j));
        int p0 = ayolo_below(&st, a.m);
        float *y = d.y.vals[j];
        float *rows = y + (a.ay_plane && a.ay_plane_first ? (size_t)wp * hp : 0);
        float *plane = a.ay_plane ? (a.ay_plane_first ? y : y + 5 * (size_t)a.num_boxes) : 0;
        ayolo_stats stats;
        if (ayolo_sample(L, &src, p0, W, H, &a.ay, &st, a.num_boxes, d.X.vals[j], rows, plane, &stats, msg, sizeof msg)) ay_die("%s", msg);
    }
    return d;
}
