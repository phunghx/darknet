// COCO box AP, a port of pycocotools 2.0.11 COCOeval (bbox). See src/map.h and
// .planmcp/spec-m2b-map.md; "cocoeval.py:N" is a line of that install.
//
// This file is compiled with -fno-fast-math -ffp-contract=off (Makefile): under
// -Ofast tp/npig may become tp*(1/npig) and move a searchsorted result against
// the recall thresholds.
#include "map.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

size_t map_limit_file = (size_t)1 << 30;
int map_limit_dets = 1 << 24;

#define MAP_MAX_IMAGES (1 << 24)
#define MAP_MAX_CATS (1 << 16)
#define MAP_MAX_ANNS (1 << 26)
#define MAP_NUM_MAX 64      // longest number token
#define MAP_JSON_DEPTH 32   // open [ and { at most
#define MAP_INT_LIM 2147483648.0

// ------------------------------------------------------------------ messages
static int map_fail(char *err, size_t errlen, const char *name, int has_off, size_t off, const char *fmt, ...)
{
    if (err && errlen) {
        char msg[480];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(msg, sizeof msg, fmt, ap);
        va_end(ap);
        if (has_off) snprintf(err, errlen, "%s: byte %zu: %s", name, off, msg);
        else snprintf(err, errlen, "%s: %s", name, msg);
    }
    return -1;
}

// ------------------------------------------------------------------ stable merge sort of indices
// right_first(ctx, r, l) is 1 when the element r, taken from the right run, must come before
// the element l of the left run: strictly, so equal elements keep their order.
typedef int (*map_rfirst_fn)(const void *ctx, int r, int l);

static void map_msort(int *a, int n, int *tmp, map_rfirst_fn right_first, const void *ctx)
{
    int *src = a, *dst = tmp, *t;
    long width;
    long i;
    for (width = 1; width < n; width *= 2) {
        for (i = 0; i < n; i += 2 * width) {
            long mid = i + width < n ? i + width : n;
            long hi = i + 2 * width < n ? i + 2 * width : n;
            long l = i, r = mid, o = i;
            while (l < mid && r < hi) {
                if (right_first(ctx, src[r], src[l])) dst[o++] = src[r++];
                else dst[o++] = src[l++];
            }
            while (l < mid) dst[o++] = src[l++];
            while (r < hi) dst[o++] = src[r++];
        }
        t = src;
        src = dst;
        dst = t;
    }
    if (src != a) memcpy(a, src, (size_t)n * sizeof(int));
}

typedef struct {
    const double *s;
} map_score_ctx;

static int map_score_rfirst(const void *ctx, int r, int l)
{
    const double *s = ((const map_score_ctx *)ctx)->s;
    return s[r] > s[l];
}

typedef struct {
    const int *k1, *k2;
} map_key_ctx;

static int map_key_rfirst(const void *ctx, int r, int l)
{
    const map_key_ctx *c = (const map_key_ctx *)ctx;
    if (c->k1[r] != c->k1[l]) return c->k1[r] < c->k1[l];
    return c->k2[r] < c->k2[l];
}

void map_sort_desc(const double *score, int n, int *idx)
{
    map_score_ctx ctx;
    int *tmp;
    int i;
    for (i = 0; i < n; ++i) idx[i] = i;
    if (n < 2) return;
    ctx.s = score;
    tmp = malloc((size_t)n * sizeof(int));
    if (!tmp) {
        // no scratch: a stable insertion sort needs none
        for (i = 1; i < n; ++i) {
            int x = idx[i], j = i - 1;
            while (j >= 0 && score[idx[j]] < score[x]) {
                idx[j + 1] = idx[j];
                --j;
            }
            idx[j + 1] = x;
        }
        return;
    }
    map_msort(idx, n, tmp, map_score_rfirst, &ctx);
    free(tmp);
}

// ------------------------------------------------------------------ number tokens
// The grammar of a JSON number and of Python's repr of a float:
//   -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
static int map_num_grammar(const char *s, size_t n)
{
    size_t i = 0;
    if (i < n && s[i] == '-') ++i;
    if (i >= n) return 0;
    if (s[i] == '0') ++i;
    else if (s[i] >= '1' && s[i] <= '9') {
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
    } else return 0;
    if (i < n && s[i] == '.') {
        size_t d = ++i;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == d) return 0;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        size_t d;
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
        d = i;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == d) return 0;
    }
    return i == n;
}

// 0 ok; 1 not finite (overflow, or underflow of a non-zero mantissa to zero)
static int map_num_value(const char *s, size_t n, double *v)
{
    char tmp[MAP_NUM_MAX + 1];
    size_t i;
    int nonzero = 0;
    memcpy(tmp, s, n);
    tmp[n] = 0;
    *v = strtod(tmp, 0);
    if (isinf(*v) || isnan(*v)) return 1;
    for (i = 0; i < n && s[i] != 'e' && s[i] != 'E'; ++i) {
        if (s[i] >= '1' && s[i] <= '9') nonzero = 1;
    }
    if (*v == 0 && nonzero) return 1;
    return 0;
}

// ------------------------------------------------------------------ file reading
static int map_read_file(const char *path, char **out, size_t *outlen, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    size_t cap = 1 << 16, n = 0;
    char *b;
    *out = 0;
    if (!f) return map_fail(err, errlen, path, 0, 0, "cannot open: %s", strerror(errno));
    b = malloc(cap + 1);
    if (!b) {
        fclose(f);
        return map_fail(err, errlen, path, 0, 0, "out of memory");
    }
    for (;;) {
        size_t want = cap - n, got = fread(b + n, 1, want, f);
        n += got;
        if (n > map_limit_file) {
            free(b);
            fclose(f);
            return map_fail(err, errlen, path, 0, 0, "file too large (more than %zu bytes)", map_limit_file);
        }
        if (got < want) {
            if (ferror(f)) {
                free(b);
                fclose(f);
                return map_fail(err, errlen, path, 0, 0, "read error: %s", strerror(errno));
            }
            break;
        }
        if (cap > ((size_t)-1) / 4) {
            free(b);
            fclose(f);
            return map_fail(err, errlen, path, 0, 0, "file too large");
        }
        cap *= 2;
        {
            char *nb = realloc(b, cap + 1);
            if (!nb) {
                free(b);
                fclose(f);
                return map_fail(err, errlen, path, 0, 0, "out of memory");
            }
            b = nb;
        }
    }
    fclose(f);
    b[n] = 0;
    *out = b;
    *outlen = n;
    return 0;
}

// ================================================================== ground truth (TSV)
struct map_gt {
    int ni, nc, na;
    int *img_id;           // [ni] ascending
    int *cat_id;           // [nc] ascending
    int *a_img;            // [na] index into img_id
    int *a_cat;            // [na] index into cat_id
    double *a_box;         // [na][4]
    double *a_area;        // [na]
    unsigned char *a_crowd;
};

void map_gt_free(map_gt *g)
{
    if (!g) return;
    free(g->img_id);
    free(g->cat_id);
    free(g->a_img);
    free(g->a_cat);
    free(g->a_box);
    free(g->a_area);
    free(g->a_crowd);
    free(g);
}

void map_gt_counts(const map_gt *g, int *ni, int *nc, int *na)
{
    if (ni) *ni = g->ni;
    if (nc) *nc = g->nc;
    if (na) *na = g->na;
}

void map_gt_ann(const map_gt *g, int i, int *img, int *cat, double bbox[4], double *area, int *crowd)
{
    if (img) *img = g->img_id[g->a_img[i]];
    if (cat) *cat = g->cat_id[g->a_cat[i]];
    if (bbox) memcpy(bbox, g->a_box + (size_t)4 * i, 4 * sizeof(double));
    if (area) *area = g->a_area[i];
    if (crowd) *crowd = g->a_crowd[i];
}

static int map_cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

// tab-separated fields of [s, e): the first `max` are stored, the count of all is returned
static int map_split_tabs(const char *s, const char *e, const char **fs, const char **fe, int max)
{
    int n = 0;
    const char *p = s;
    for (;;) {
        const char *q = memchr(p, '\t', (size_t)(e - p));
        if (!q) q = e;
        if (n < max) {
            fs[n] = p;
            fe[n] = q;
        }
        ++n;
        if (q == e) break;
        p = q + 1;
    }
    return n;
}

// canonical integer 0|[1-9][0-9]*; 0 ok, 1 not canonical, 2 not below 2^31
static int map_tsv_int(const char *s, const char *e, long *v)
{
    size_t n = (size_t)(e - s), i;
    long x = 0;
    if (n == 0) return 1;
    if (s[0] == '0') return n == 1 ? (*v = 0, 0) : 1;
    for (i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return 1;
    }
    if (n > 10) return 2;
    for (i = 0; i < n; ++i) x = x * 10 + (s[i] - '0');
    if (x >= 2147483648L) return 2;
    *v = x;
    return 0;
}

static const char *map_tsv_nth_line(const char *from, const char *end, int n)
{
    const char *p = from;
    while (n-- > 0) {
        const char *q = memchr(p, '\n', (size_t)(end - p));
        if (!q) return end;
        p = q + 1;
    }
    return p;
}

// fields of the header and lines
#define TSV_INT(FIELD_S, FIELD_E, VAR, WHAT)                                                                                   \
    do {                                                                                                                       \
        int rc_ = map_tsv_int((FIELD_S), (FIELD_E), &(VAR));                                                                    \
        if (rc_ == 1) {                                                                                                         \
            ret = map_fail(err, errlen, name, 1, (size_t)((FIELD_S) - buf), "%s is not a canonical integer", (WHAT));           \
            goto done;                                                                                                          \
        }                                                                                                                       \
        if (rc_ == 2) {                                                                                                         \
            ret = map_fail(err, errlen, name, 1, (size_t)((FIELD_S) - buf), "%s is not below 2^31", (WHAT));                    \
            goto done;                                                                                                          \
        }                                                                                                                       \
    } while (0)

#define TSV_REAL(FIELD_S, FIELD_E, VAR, WHAT)                                                                                  \
    do {                                                                                                                       \
        size_t n_ = (size_t)((FIELD_E) - (FIELD_S));                                                                            \
        if (n_ > MAP_NUM_MAX || !map_num_grammar((FIELD_S), n_)) {                                                              \
            ret = map_fail(err, errlen, name, 1, (size_t)((FIELD_S) - buf), "%s is not a number (Python repr grammar)", (WHAT)); \
            goto done;                                                                                                          \
        }                                                                                                                       \
        if (map_num_value((FIELD_S), n_, &(VAR))) {                                                                             \
            ret = map_fail(err, errlen, name, 1, (size_t)((FIELD_S) - buf), "%s is not finite", (WHAT));                        \
            goto done;                                                                                                          \
        }                                                                                                                       \
    } while (0)

// lower bound lookup of an id in an ascending array; -1 when absent
static int map_find_id(const int *ids, int n, int id)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (ids[mid] < id) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && ids[lo] == id ? lo : -1;
}

int map_gt_parse(const char *name, const char *buf, size_t len, map_gt **out, char *err, size_t errlen)
{
    const char *end = buf + len, *p = buf, *le;
    const char *fs[8], *fe[8];
    map_gt *g = 0;
    int *img_file = 0, *cat_file = 0;
    long NI, NC, NA, v, v2;
    long i;
    size_t j;
    int nf, ret = -1;
    *out = 0;
    if (len == 0) return map_fail(err, errlen, name, 1, 0, "empty file");
    for (j = 0; j < len; ++j) {
        unsigned char c = (unsigned char)buf[j];
        if (c == 0) return map_fail(err, errlen, name, 1, j, "NUL byte");
        if (c == '\r') return map_fail(err, errlen, name, 1, j, "carriage return (the file must use LF)");
        if (c >= 0x80) return map_fail(err, errlen, name, 1, j, "byte >= 0x80 (the file must be ASCII)");
    }
    // ---- header
    le = memchr(p, '\n', len);
    if (!le) return map_fail(err, errlen, name, 1, len, "missing line feed after the header");
    nf = map_split_tabs(p, le, fs, fe, 8);
    if (nf != 5) return map_fail(err, errlen, name, 1, 0, "header needs 5 fields (MAPGT, version, NI, NC, NA), found %d", nf);
    if ((size_t)(fe[0] - fs[0]) != 5 || memcmp(fs[0], "MAPGT", 5) != 0) return map_fail(err, errlen, name, 1, 0, "wrong magic (expected MAPGT)");
    if ((size_t)(fe[1] - fs[1]) != 1 || fs[1][0] != '1') return map_fail(err, errlen, name, 1, (size_t)(fs[1] - buf), "unsupported version (expected 1)");
    g = calloc(1, sizeof *g);
    if (!g) return map_fail(err, errlen, name, 0, 0, "out of memory");
    TSV_INT(fs[2], fe[2], NI, "image count");
    TSV_INT(fs[3], fe[3], NC, "category count");
    TSV_INT(fs[4], fe[4], NA, "annotation count");
    if (NI > MAP_MAX_IMAGES) {
        ret = map_fail(err, errlen, name, 1, (size_t)(fs[2] - buf), "image count %ld over the limit %d", NI, MAP_MAX_IMAGES);
        goto done;
    }
    if (NC > MAP_MAX_CATS) {
        ret = map_fail(err, errlen, name, 1, (size_t)(fs[3] - buf), "category count %ld over the limit %d", NC, MAP_MAX_CATS);
        goto done;
    }
    if (NA > MAP_MAX_ANNS) {
        ret = map_fail(err, errlen, name, 1, (size_t)(fs[4] - buf), "annotation count %ld over the limit %d", NA, MAP_MAX_ANNS);
        goto done;
    }
    p = le + 1;
    // each line needs at least 6 (image), 2 (category), 16 (annotation) bytes
    if ((uint64_t)NI * 6 + (uint64_t)NC * 2 + (uint64_t)NA * 16 > (uint64_t)(end - p)) {
        ret = map_fail(err, errlen, name, 1, 0, "the counts (%ld, %ld, %ld) cannot fit the %zu bytes after the header", NI, NC, NA, (size_t)(end - p));
        goto done;
    }
    g->ni = (int)NI;
    g->nc = (int)NC;
    g->na = (int)NA;
    img_file = malloc(((size_t)NI + 1) * sizeof(int));
    cat_file = malloc(((size_t)NC + 1) * sizeof(int));
    g->img_id = malloc(((size_t)NI + 1) * sizeof(int));
    g->cat_id = malloc(((size_t)NC + 1) * sizeof(int));
    g->a_img = malloc(((size_t)NA + 1) * sizeof(int));
    g->a_cat = malloc(((size_t)NA + 1) * sizeof(int));
    g->a_box = malloc(((size_t)NA + 1) * 4 * sizeof(double));
    g->a_area = malloc(((size_t)NA + 1) * sizeof(double));
    g->a_crowd = malloc((size_t)NA + 1);
    if (!img_file || !cat_file || !g->img_id || !g->cat_id || !g->a_img || !g->a_cat || !g->a_box || !g->a_area || !g->a_crowd) {
        ret = map_fail(err, errlen, name, 0, 0, "out of memory");
        goto done;
    }
    // ---- image lines
    for (i = 0; i < NI; ++i) {
        if (p >= end) {
            ret = map_fail(err, errlen, name, 1, len, "missing image line %ld of %ld", i + 1, NI);
            goto done;
        }
        le = memchr(p, '\n', (size_t)(end - p));
        if (!le) {
            ret = map_fail(err, errlen, name, 1, len, "missing line feed after image line %ld", i + 1);
            goto done;
        }
        nf = map_split_tabs(p, le, fs, fe, 8);
        if (nf != 3) {
            ret = map_fail(err, errlen, name, 1, (size_t)(p - buf), "image line needs 3 fields (image_id, width, height), found %d", nf);
            goto done;
        }
        TSV_INT(fs[0], fe[0], v, "image_id");
        TSV_INT(fs[1], fe[1], v2, "width");
        if (v2 < 1) {
            ret = map_fail(err, errlen, name, 1, (size_t)(fs[1] - buf), "width must be at least 1");
            goto done;
        }
        {
            long h;
            TSV_INT(fs[2], fe[2], h, "height");
            if (h < 1) {
                ret = map_fail(err, errlen, name, 1, (size_t)(fs[2] - buf), "height must be at least 1");
                goto done;
            }
        }
        img_file[i] = (int)v;
        p = le + 1;
    }
    memcpy(g->img_id, img_file, (size_t)NI * sizeof(int));
    qsort(g->img_id, (size_t)NI, sizeof(int), map_cmp_int);
    for (i = 1; i < NI; ++i) {
        if (g->img_id[i] == g->img_id[i - 1]) {
            long a;
            int seen = 0;
            const char *q = map_tsv_nth_line(buf, end, 1);
            for (a = 0; a < NI; ++a) {
                if (img_file[a] == g->img_id[i] && ++seen == 2) {
                    q = map_tsv_nth_line(buf, end, 1 + (int)a);
                    break;
                }
            }
            ret = map_fail(err, errlen, name, 1, (size_t)(q - buf), "duplicate image id %d", g->img_id[i]);
            goto done;
        }
    }
    // ---- category lines
    for (i = 0; i < NC; ++i) {
        if (p >= end) {
            ret = map_fail(err, errlen, name, 1, len, "missing category line %ld of %ld", i + 1, NC);
            goto done;
        }
        le = memchr(p, '\n', (size_t)(end - p));
        if (!le) {
            ret = map_fail(err, errlen, name, 1, len, "missing line feed after category line %ld", i + 1);
            goto done;
        }
        nf = map_split_tabs(p, le, fs, fe, 8);
        if (nf != 1) {
            ret = map_fail(err, errlen, name, 1, (size_t)(p - buf), "category line needs 1 field (category_id), found %d", nf);
            goto done;
        }
        TSV_INT(fs[0], fe[0], v, "category_id");
        cat_file[i] = (int)v;
        p = le + 1;
    }
    memcpy(g->cat_id, cat_file, (size_t)NC * sizeof(int));
    qsort(g->cat_id, (size_t)NC, sizeof(int), map_cmp_int);
    for (i = 1; i < NC; ++i) {
        if (g->cat_id[i] == g->cat_id[i - 1]) {
            long a;
            int seen = 0;
            const char *q = map_tsv_nth_line(buf, end, 1 + (int)NI);
            for (a = 0; a < NC; ++a) {
                if (cat_file[a] == g->cat_id[i] && ++seen == 2) {
                    q = map_tsv_nth_line(buf, end, 1 + (int)NI + (int)a);
                    break;
                }
            }
            ret = map_fail(err, errlen, name, 1, (size_t)(q - buf), "duplicate category id %d", g->cat_id[i]);
            goto done;
        }
    }
    // ---- annotation lines
    for (i = 0; i < NA; ++i) {
        double x[5];
        int k;
        if (p >= end) {
            ret = map_fail(err, errlen, name, 1, len, "missing annotation line %ld of %ld", i + 1, NA);
            goto done;
        }
        le = memchr(p, '\n', (size_t)(end - p));
        if (!le) {
            ret = map_fail(err, errlen, name, 1, len, "missing line feed after annotation line %ld", i + 1);
            goto done;
        }
        nf = map_split_tabs(p, le, fs, fe, 8);
        if (nf != 8) {
            ret = map_fail(err, errlen, name, 1, (size_t)(p - buf),
                           "annotation line needs 8 fields (image_id, category_id, x, y, w, h, area, iscrowd), found %d", nf);
            goto done;
        }
        TSV_INT(fs[0], fe[0], v, "image_id");
        g->a_img[i] = map_find_id(g->img_id, g->ni, (int)v);
        if (g->a_img[i] < 0) {
            ret = map_fail(err, errlen, name, 1, (size_t)(fs[0] - buf), "image id %ld is not listed", v);
            goto done;
        }
        TSV_INT(fs[1], fe[1], v, "category_id");
        g->a_cat[i] = map_find_id(g->cat_id, g->nc, (int)v);
        if (g->a_cat[i] < 0) {
            ret = map_fail(err, errlen, name, 1, (size_t)(fs[1] - buf), "category id %ld is not listed", v);
            goto done;
        }
        for (k = 0; k < 4; ++k) TSV_REAL(fs[2 + k], fe[2 + k], x[k], "box value");
        TSV_REAL(fs[6], fe[6], x[4], "area");
        TSV_INT(fs[7], fe[7], v, "iscrowd");
        if (v > 1) {
            ret = map_fail(err, errlen, name, 1, (size_t)(fs[7] - buf), "iscrowd must be 0 or 1");
            goto done;
        }
        memcpy(g->a_box + (size_t)4 * i, x, 4 * sizeof(double));
        g->a_area[i] = x[4];
        g->a_crowd[i] = (unsigned char)v;
        p = le + 1;
    }
    if (p != end) {
        ret = map_fail(err, errlen, name, 1, (size_t)(p - buf), "extra data after the last line");
        goto done;
    }
    ret = 0;
    *out = g;
    g = 0;
done:
    free(img_file);
    free(cat_file);
    map_gt_free(g);
    return ret;
}

int map_gt_read(const char *path, map_gt **out, char *err, size_t errlen)
{
    char *buf;
    size_t len;
    int rc;
    *out = 0;
    if (map_read_file(path, &buf, &len, err, errlen)) return -1;
    rc = map_gt_parse(path, buf, len, out, err, errlen);
    free(buf);
    return rc;
}

// ================================================================== detections (JSON)
struct map_dets {
    int n, cap;
    int *img, *cat;
    double *box;     // [n][4]
    double *score;
};

void map_dets_free(map_dets *d)
{
    if (!d) return;
    free(d->img);
    free(d->cat);
    free(d->box);
    free(d->score);
    free(d);
}

int map_dets_count(const map_dets *d)
{
    return d->n;
}

void map_dets_get(const map_dets *d, int i, int *img, int *cat, double bbox[4], double *score)
{
    if (img) *img = d->img[i];
    if (cat) *cat = d->cat[i];
    if (bbox) memcpy(bbox, d->box + (size_t)4 * i, 4 * sizeof(double));
    if (score) *score = d->score[i];
}

typedef struct {
    const char *buf, *name;
    size_t len, pos;
    char *err;
    size_t errlen;
} map_jp;

static int map_jerr(map_jp *c, size_t off, const char *fmt, ...)
{
    if (c->err && c->errlen) {
        char msg[480];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(msg, sizeof msg, fmt, ap);
        va_end(ap);
        snprintf(c->err, c->errlen, "%s: byte %zu: %s", c->name, off, msg);
    }
    return -1;
}

static void map_jws(map_jp *c)
{
    while (c->pos < c->len) {
        char ch = c->buf[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') ++c->pos;
        else break;
    }
}

// A string at c->pos (a '"'). The unescaped bytes go to key (cap bytes; *klen counts them all);
// key may be NULL. \uXXXX units are written as UTF-8 one by one.
static int map_jstring(map_jp *c, char *key, size_t cap, size_t *klen)
{
    size_t n = 0;
#define PUT(B)                                   \
    do {                                         \
        if (key && n < cap) key[n] = (char)(B);  \
        ++n;                                     \
    } while (0)
    ++c->pos;
    for (;;) {
        unsigned char ch;
        if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated string");
        ch = (unsigned char)c->buf[c->pos];
        if (ch == '"') {
            ++c->pos;
            break;
        }
        if (ch < 0x20) return map_jerr(c, c->pos, "control character in a string");
        if (ch == '\\') {
            size_t e = c->pos + 1, adv = 1;   // adv: bytes after the backslash that the escape uses
            char x;
            if (e >= c->len) return map_jerr(c, c->len, "unterminated string");
            x = c->buf[e];
            switch (x) {
            case '"': PUT('"'); break;
            case '\\': PUT('\\'); break;
            case '/': PUT('/'); break;
            case 'b': PUT('\b'); break;
            case 'f': PUT('\f'); break;
            case 'n': PUT('\n'); break;
            case 'r': PUT('\r'); break;
            case 't': PUT('\t'); break;
            case 'u': {
                unsigned u = 0;
                int h;
                for (h = 0; h < 4; ++h) {
                    char d;
                    size_t q = e + 1 + (size_t)h;
                    if (q >= c->len) return map_jerr(c, c->len, "unterminated string");
                    d = c->buf[q];
                    if (d >= '0' && d <= '9') u = u * 16 + (unsigned)(d - '0');
                    else if (d >= 'a' && d <= 'f') u = u * 16 + (unsigned)(d - 'a' + 10);
                    else if (d >= 'A' && d <= 'F') u = u * 16 + (unsigned)(d - 'A' + 10);
                    else return map_jerr(c, q, "bad \\u escape");
                }
                if (u < 0x80) PUT(u);
                else if (u < 0x800) {
                    PUT(0xC0 | (u >> 6));
                    PUT(0x80 | (u & 0x3F));
                } else {
                    PUT(0xE0 | (u >> 12));
                    PUT(0x80 | ((u >> 6) & 0x3F));
                    PUT(0x80 | (u & 0x3F));
                }
                adv = 5;   // 'u' and four hex digits
                break;
            }
            default: return map_jerr(c, c->pos, "bad escape in a string");
            }
            c->pos = e + adv;
        } else {
            PUT(ch);
            ++c->pos;
        }
    }
#undef PUT
    if (klen) *klen = n;
    return 0;
}

// A number token at c->pos (first byte '-' or a digit): the maximal run of [0-9.eE+-], then
// the strict grammar. Returns the token in *s, *n.
static int map_jnumber(map_jp *c, const char **s, size_t *n)
{
    size_t start = c->pos;
    while (c->pos < c->len) {
        char ch = c->buf[c->pos];
        if ((ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') ++c->pos;
        else break;
    }
    *s = c->buf + start;
    *n = c->pos - start;
    if (*n > MAP_NUM_MAX) return map_jerr(c, start, "number token longer than %d bytes", MAP_NUM_MAX);
    if (!map_num_grammar(*s, *n)) return map_jerr(c, start, "invalid number");
    return 0;
}

static int map_jskip(map_jp *c, int depth)
{
    char ch;
    map_jws(c);
    if (c->pos >= c->len) return map_jerr(c, c->len, "unexpected end of data, a value is missing");
    ch = c->buf[c->pos];
    if (ch == '{' || ch == '[') {
        char close = ch == '{' ? '}' : ']';
        if (depth + 1 > MAP_JSON_DEPTH) return map_jerr(c, c->pos, "nesting deeper than %d", MAP_JSON_DEPTH);
        ++c->pos;
        map_jws(c);
        if (c->pos < c->len && c->buf[c->pos] == close) {
            ++c->pos;
            return 0;
        }
        for (;;) {
            if (ch == '{') {
                map_jws(c);
                if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated object");
                if (c->buf[c->pos] != '"') return map_jerr(c, c->pos, "expected a string key");
                if (map_jstring(c, 0, 0, 0)) return -1;
                map_jws(c);
                if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated object");
                if (c->buf[c->pos] != ':') return map_jerr(c, c->pos, "expected ':' after a key");
                ++c->pos;
            }
            if (map_jskip(c, depth + 1)) return -1;
            map_jws(c);
            if (c->pos >= c->len) return map_jerr(c, c->len, ch == '{' ? "unterminated object" : "unterminated array");
            if (c->buf[c->pos] == ',') {
                ++c->pos;
                continue;
            }
            if (c->buf[c->pos] == close) {
                ++c->pos;
                return 0;
            }
            return map_jerr(c, c->pos, ch == '{' ? "expected ',' or '}'" : "expected ',' or ']'");
        }
    }
    if (ch == '"') return map_jstring(c, 0, 0, 0);
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        const char *s;
        size_t n;
        return map_jnumber(c, &s, &n);
    }
    {
        const char *lit = ch == 't' ? "true" : ch == 'f' ? "false" : ch == 'n' ? "null" : 0;
        size_t n = lit ? strlen(lit) : 0;
        if (!lit || c->pos + n > c->len || memcmp(c->buf + c->pos, lit, n) != 0) return map_jerr(c, c->pos, "invalid value");
        c->pos += n;
        return 0;
    }
}

// a finite number at c->pos, as a double
static int map_jdouble(map_jp *c, const char *what, double *v)
{
    const char *s;
    size_t n, start;
    map_jws(c);
    start = c->pos;
    if (c->pos >= c->len) return map_jerr(c, c->len, "%s is missing", what);
    if (!(c->buf[c->pos] == '-' || (c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9'))) return map_jerr(c, start, "%s must be a number", what);
    if (map_jnumber(c, &s, &n)) return -1;
    if (map_num_value(s, n, v)) return map_jerr(c, start, "%s is out of range (not finite)", what);
    return 0;
}

static int map_jint(map_jp *c, const char *what, int *out)
{
    double v;
    size_t start;
    map_jws(c);
    start = c->pos;
    if (map_jdouble(c, what, &v)) return -1;
    if (v != floor(v)) return map_jerr(c, start, "%s must be an integral number", what);
    if (!(fabs(v) < MAP_INT_LIM)) return map_jerr(c, start, "%s is out of range (|v| must be below 2^31)", what);
    *out = (int)v;
    return 0;
}

static int map_dets_push(map_dets *d, int img, int cat, const double box[4], double score)
{
    if (d->n == d->cap) {
        int nc = d->cap ? d->cap * 2 : 64;
        int *ni = realloc(d->img, (size_t)nc * sizeof(int));
        int *nk;
        double *nb, *ns;
        if (!ni) return -1;
        d->img = ni;
        nk = realloc(d->cat, (size_t)nc * sizeof(int));
        if (!nk) return -1;
        d->cat = nk;
        nb = realloc(d->box, (size_t)nc * 4 * sizeof(double));
        if (!nb) return -1;
        d->box = nb;
        ns = realloc(d->score, (size_t)nc * sizeof(double));
        if (!ns) return -1;
        d->score = ns;
        d->cap = nc;
    }
    d->img[d->n] = img;
    d->cat[d->n] = cat;
    memcpy(d->box + (size_t)4 * d->n, box, 4 * sizeof(double));
    d->score[d->n] = score;
    ++d->n;
    return 0;
}

// One detection object at c->pos (a '{').
static int map_jdet(map_jp *c, map_dets *d)
{
    static const char *const keys[4] = {"image_id", "category_id", "bbox", "score"};
    size_t ostart = c->pos;
    int seen = 0, img = 0, cat = 0, k;
    double box[4] = {0, 0, 0, 0}, score = 0;
    if (d->n >= map_limit_dets) return map_jerr(c, ostart, "more than %d detections", map_limit_dets);
    ++c->pos;
    map_jws(c);
    if (c->pos < c->len && c->buf[c->pos] == '}') ++c->pos;
    else {
        for (;;) {
            char key[16];
            size_t klen = 0, kstart;
            int which = -1;
            map_jws(c);
            if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated object");
            if (c->buf[c->pos] != '"') return map_jerr(c, c->pos, "expected a string key");
            kstart = c->pos;
            if (map_jstring(c, key, sizeof key, &klen)) return -1;
            for (k = 0; k < 4; ++k) {
                if (klen == strlen(keys[k]) && memcmp(key, keys[k], klen) == 0) which = k;
            }
            map_jws(c);
            if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated object");
            if (c->buf[c->pos] != ':') return map_jerr(c, c->pos, "expected ':' after a key");
            ++c->pos;
            if (which >= 0) {
                if (seen & (1 << which)) return map_jerr(c, kstart, "repeated key \"%s\"", keys[which]);
                seen |= 1 << which;
            }
            if (which == 0) {
                if (map_jint(c, "image_id", &img)) return -1;
            } else if (which == 1) {
                if (map_jint(c, "category_id", &cat)) return -1;
            } else if (which == 3) {
                if (map_jdouble(c, "score", &score)) return -1;
            } else if (which == 2) {
                int q;
                map_jws(c);
                if (c->pos >= c->len) return map_jerr(c, c->len, "bbox is missing");
                if (c->buf[c->pos] != '[') return map_jerr(c, c->pos, "bbox must be an array of 4 numbers");
                ++c->pos;
                for (q = 0; q < 4; ++q) {
                    map_jws(c);
                    if (q > 0) {
                        if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated bbox");
                        if (c->buf[c->pos] == ']') return map_jerr(c, c->pos, "bbox needs exactly 4 numbers, found %d", q);
                        if (c->buf[c->pos] != ',') return map_jerr(c, c->pos, "expected ',' or ']' in bbox");
                        ++c->pos;
                        map_jws(c);
                    }
                    if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated bbox");
                    if (c->buf[c->pos] == ']') return map_jerr(c, c->pos, "bbox needs exactly 4 numbers, found %d", q);
                    if (map_jdouble(c, "bbox element", &box[q])) return -1;
                }
                map_jws(c);
                if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated bbox");
                if (c->buf[c->pos] == ',') {
                    ++c->pos;
                    map_jws(c);
                    return map_jerr(c, c->pos < c->len ? c->pos : c->len, "bbox needs exactly 4 numbers, found more");
                }
                if (c->buf[c->pos] != ']') return map_jerr(c, c->pos, "expected ',' or ']' in bbox");
                ++c->pos;
            } else {
                if (map_jskip(c, 2)) return -1;
            }
            map_jws(c);
            if (c->pos >= c->len) return map_jerr(c, c->len, "unterminated object");
            if (c->buf[c->pos] == ',') {
                ++c->pos;
                continue;
            }
            if (c->buf[c->pos] == '}') {
                ++c->pos;
                break;
            }
            return map_jerr(c, c->pos, "expected ',' or '}'");
        }
    }
    for (k = 0; k < 4; ++k) {
        if (!(seen & (1 << k))) return map_jerr(c, ostart, "missing key \"%s\"", keys[k]);
    }
    if (map_dets_push(d, img, cat, box, score)) return map_jerr(c, ostart, "out of memory");
    return 0;
}

int map_dets_parse(const char *name, const char *buf, size_t len, map_dets **out, char *err, size_t errlen)
{
    map_jp c;
    map_dets *d;
    *out = 0;
    c.buf = buf;
    c.name = name;
    c.len = len;
    c.pos = 0;
    c.err = err;
    c.errlen = errlen;
    d = calloc(1, sizeof *d);
    if (!d) return map_fail(err, errlen, name, 0, 0, "out of memory");
    map_jws(&c);
    if (c.pos >= len) {
        map_jerr(&c, len, "empty input, expected '['");
        goto bad;
    }
    if (buf[c.pos] != '[') {
        map_jerr(&c, c.pos, "expected '[' (the file must be one array)");
        goto bad;
    }
    ++c.pos;
    map_jws(&c);
    if (c.pos < len && buf[c.pos] == ']') ++c.pos;
    else {
        for (;;) {
            map_jws(&c);
            if (c.pos >= len) {
                map_jerr(&c, len, "unterminated array");
                goto bad;
            }
            if (buf[c.pos] != '{') {
                map_jerr(&c, c.pos, "an array element must be an object");
                goto bad;
            }
            if (map_jdet(&c, d)) goto bad;
            map_jws(&c);
            if (c.pos >= len) {
                map_jerr(&c, len, "unterminated array");
                goto bad;
            }
            if (buf[c.pos] == ',') {
                ++c.pos;
                continue;
            }
            if (buf[c.pos] == ']') {
                ++c.pos;
                break;
            }
            map_jerr(&c, c.pos, "expected ',' or ']'");
            goto bad;
        }
    }
    map_jws(&c);
    if (c.pos < len) {
        map_jerr(&c, c.pos, "data after the end of the array");
        goto bad;
    }
    *out = d;
    return 0;
bad:
    map_dets_free(d);
    return -1;
}

int map_dets_read(const char *path, map_dets **out, char *err, size_t errlen)
{
    char *buf;
    size_t len;
    int rc;
    *out = 0;
    if (map_read_file(path, &buf, &len, err, errlen)) return -1;
    rc = map_dets_parse(path, buf, len, out, err, errlen);
    free(buf);
    return rc;
}

// ================================================================== parameters
void map_params_default(map_params *p)
{
    int k;
    memset(p, 0, sizeof *p);
    p->iou_type = MAP_BBOX;
    // numpy: np.linspace(.5, 0.95, 10); index 8 is one ulp under 0.9
    p->n_iou = 10;
    p->iou_thrs[0] = 0.5;
    p->iou_thrs[1] = 0.55;
    p->iou_thrs[2] = 0.6;
    p->iou_thrs[3] = 0.65;
    p->iou_thrs[4] = 0.7;
    p->iou_thrs[5] = 0.75;
    p->iou_thrs[6] = 0.8;
    p->iou_thrs[7] = 0.85;
    p->iou_thrs[8] = 0.8999999999999999;
    p->iou_thrs[9] = 0.95;
    // np.linspace(0, 1, 101): k * 0.01, not k / 100
    p->n_rec = 101;
    for (k = 0; k < 101; ++k) p->rec_thrs[k] = (double)k * 0.01;
    p->n_max = 3;
    p->max_dets[0] = 1;
    p->max_dets[1] = 10;
    p->max_dets[2] = 100;
    p->n_area = 4;
    p->area_lo[0] = 0;
    p->area_hi[0] = 1e10;
    p->area_lo[1] = 0;
    p->area_hi[1] = 1024;
    p->area_lo[2] = 1024;
    p->area_hi[2] = 9216;
    p->area_lo[3] = 9216;
    p->area_hi[3] = 1e10;
    strcpy(p->area_lbl[0], "all");
    strcpy(p->area_lbl[1], "small");
    strcpy(p->area_lbl[2], "medium");
    strcpy(p->area_lbl[3], "large");
}

void map_result_free(map_result *r)
{
    if (!r) return;
    free(r->precision);
    free(r->recall);
    r->precision = 0;
    r->recall = 0;
}

// ================================================================== evaluation
// scratch that grows
static int map_grow(void **p, size_t *cap, size_t need, size_t elem)
{
    void *q;
    size_t nc;
    if (need <= *cap) return 0;
    if (elem && need > ((size_t)-1) / elem / 2) return -1;
    nc = need * 2;
    q = realloc(*p, nc * elem);
    if (!q) return -1;
    *p = q;
    *cap = nc;
    return 0;
}

// bbIou of maskApi.c: rows detections, columns ground truths; for a crowd the union is the detection
static double map_bb_iou(const double *D, const double *G, int crowd)
{
    double w, h, i, u, da, ga;
    da = D[2] * D[3];
    ga = G[2] * G[3];
    w = fmin(D[2] + D[0], G[2] + G[0]) - fmax(D[0], G[0]);
    if (w <= 0) return 0;
    h = fmin(D[3] + D[1], G[3] + G[1]) - fmax(D[1], G[1]);
    if (h <= 0) return 0;
    i = w * h;
    u = crowd ? da : da + ga - i;
    return i / u;
}

// Everything map_evaluate allocates besides the result.
typedef struct {
    int *dimg, *dcat;        // per detection: image index, category index (-1: dropped)
    int *gidx, *didx, *tmp;  // annotations and kept detections sorted by (category, image)
    int *gk, *dk;            // [K + 1] first index of each category in gidx, didx
    int *gstart, *gcnt;      // per group of a category: first position, kept detections
    double *score;           // [pos]
    uint16_t *dm, *dig;      // [A][pos], bit t: matched, ignored
    int *cand, *idx, *ord, *kd, *gord;
    double *sc, *rc, *pr, *gsc, *iou;
    unsigned char *gign;
    uint16_t *gtm, *dmask, *digmask;
    long long *npig;         // [A]
} map_ws;

static void map_ws_free(map_ws *w)
{
    free(w->dimg);
    free(w->dcat);
    free(w->gidx);
    free(w->didx);
    free(w->tmp);
    free(w->gk);
    free(w->dk);
    free(w->gstart);
    free(w->gcnt);
    free(w->score);
    free(w->dm);
    free(w->dig);
    free(w->cand);
    free(w->idx);
    free(w->ord);
    free(w->kd);
    free(w->gord);
    free(w->sc);
    free(w->rc);
    free(w->pr);
    free(w->gsc);
    free(w->iou);
    free(w->gign);
    free(w->gtm);
    free(w->dmask);
    free(w->digmask);
    free(w->npig);
}

int map_evaluate(const map_gt *g, const map_dets *d, const map_params *p, map_result *r, char *err, size_t errlen)
{
    map_ws w;
    int T, R, K, A, M, maxdet, ND, NG, NI, kept = 0;
    size_t np, nr, i, maxd = 0, maxg = 0, maxgroups = 0, iou_cap = 0;
    int k, a, m, t, ri;
    int ret = -1;
    const char *msg = "out of memory";
    memset(r, 0, sizeof *r);
    memset(&w, 0, sizeof w);
    for (i = 0; i < 12; ++i) r->stats[i] = -1;
    if (p->iou_type != MAP_BBOX) return map_fail(err, errlen, "map", 0, 0, "iou_type %d is not supported", p->iou_type);
    if (p->n_iou < 1 || p->n_iou > 16) return map_fail(err, errlen, "map", 0, 0, "n_iou %d is outside 1..16", p->n_iou);
    if (p->n_rec < 1 || p->n_rec > 128) return map_fail(err, errlen, "map", 0, 0, "n_rec %d is outside 1..128", p->n_rec);
    if (p->n_max < 1 || p->n_max > 8) return map_fail(err, errlen, "map", 0, 0, "n_max %d is outside 1..8", p->n_max);
    if (p->n_area < 1 || p->n_area > 8) return map_fail(err, errlen, "map", 0, 0, "n_area %d is outside 1..8", p->n_area);
    for (m = 0; m < p->n_max; ++m) {
        if (p->max_dets[m] < 0) return map_fail(err, errlen, "map", 0, 0, "max_dets[%d] is negative", m);
        if (m > 0 && p->max_dets[m] < p->max_dets[m - 1]) return map_fail(err, errlen, "map", 0, 0, "max_dets must be ascending");
    }
    T = p->n_iou;
    R = p->n_rec;
    K = g->nc;
    A = p->n_area;
    M = p->n_max;
    NI = g->ni;
    NG = g->na;
    ND = d->n;
    maxdet = p->max_dets[M - 1];
    np = (size_t)T * (size_t)R * (size_t)A * (size_t)M;
    if (K > 0 && np > ((size_t)1 << 28) / (size_t)K) return map_fail(err, errlen, "map", 0, 0, "a result for %d categories is too large", K);
    nr = (size_t)T * (size_t)K * (size_t)A * (size_t)M;
    np *= (size_t)K;
    r->T = T;
    r->R = R;
    r->K = K;
    r->A = A;
    r->M = M;
    r->precision = malloc((np + 1) * sizeof(double));
    r->recall = malloc((nr + 1) * sizeof(double));
    w.dimg = malloc(((size_t)ND + 1) * sizeof(int));
    w.dcat = malloc(((size_t)ND + 1) * sizeof(int));
    w.didx = malloc(((size_t)ND + 1) * sizeof(int));
    w.gidx = malloc(((size_t)NG + 1) * sizeof(int));
    w.tmp = malloc(((size_t)(ND > NG ? ND : NG) + 1) * sizeof(int));
    w.gk = malloc(((size_t)K + 1) * sizeof(int));
    w.dk = malloc(((size_t)K + 1) * sizeof(int));
    w.npig = malloc(((size_t)A + 1) * sizeof(long long));
    if (!r->precision || !r->recall || !w.dimg || !w.dcat || !w.didx || !w.gidx || !w.tmp || !w.gk || !w.dk || !w.npig) goto fail;
    for (i = 0; i < np; ++i) r->precision[i] = -1;
    for (i = 0; i < nr; ++i) r->recall[i] = -1;

    // ---- detections to image and category indices (cocoeval.py:81, coco.py:328 and getAnnIds)
    for (i = 0; i < (size_t)ND; ++i) {
        int ii = map_find_id(g->img_id, NI, d->img[i]);
        if (ii < 0) {
            map_fail(err, errlen, "map", 0, 0, "detection %zu (0-based): image id %d is not in the ground truth", i, d->img[i]);
            msg = 0;
            goto fail;
        }
        w.dimg[i] = ii;
        w.dcat[i] = map_find_id(g->cat_id, K, d->cat[i]);
        if (w.dcat[i] < 0) ++r->n_dropped;
        else w.didx[kept++] = (int)i;
    }
    // ---- stable sort by (category, image): the file order is kept within a group
    {
        map_key_ctx kc;
        for (i = 0; i < (size_t)NG; ++i) w.gidx[i] = (int)i;
        kc.k1 = g->a_cat;
        kc.k2 = g->a_img;
        map_msort(w.gidx, NG, w.tmp, map_key_rfirst, &kc);
        kc.k1 = w.dcat;
        kc.k2 = w.dimg;
        map_msort(w.didx, kept, w.tmp, map_key_rfirst, &kc);
    }
    {
        int gi = 0, di = 0;
        for (k = 0; k <= K; ++k) {
            w.gk[k] = gi;
            w.dk[k] = di;
            if (k == K) break;
            while (gi < NG && g->a_cat[w.gidx[gi]] == k) ++gi;
            while (di < kept && w.dcat[w.didx[di]] == k) ++di;
            if ((size_t)(di - w.dk[k]) > maxd) maxd = (size_t)(di - w.dk[k]);
            if ((size_t)(gi - w.gk[k]) > maxg) maxg = (size_t)(gi - w.gk[k]);
            if ((size_t)(gi - w.gk[k]) + (size_t)(di - w.dk[k]) > maxgroups) maxgroups = (size_t)(gi - w.gk[k]) + (size_t)(di - w.dk[k]);
        }
    }
    w.gstart = malloc((maxgroups + 1) * sizeof(int));
    w.gcnt = malloc((maxgroups + 1) * sizeof(int));
    w.score = malloc((maxd + 1) * sizeof(double));
    w.dm = malloc(((size_t)A * maxd + 1) * sizeof(uint16_t));
    w.dig = malloc(((size_t)A * maxd + 1) * sizeof(uint16_t));
    w.cand = malloc((maxd + 1) * sizeof(int));
    w.idx = malloc((maxd + 1) * sizeof(int));
    w.ord = malloc((maxd + 1) * sizeof(int));
    w.kd = malloc((maxd + 1) * sizeof(int));
    w.sc = malloc((maxd + 1) * sizeof(double));
    w.rc = malloc((maxd + 1) * sizeof(double));
    w.pr = malloc((maxd + 1) * sizeof(double));
    w.gsc = malloc((maxd + 1) * sizeof(double));
    w.dmask = malloc((maxd + 1) * sizeof(uint16_t));
    w.digmask = malloc((maxd + 1) * sizeof(uint16_t));
    w.gord = malloc((maxg + 1) * sizeof(int));
    w.gign = malloc(maxg + 1);
    w.gtm = malloc((maxg + 1) * sizeof(uint16_t));
    if (!w.gstart || !w.gcnt || !w.score || !w.dm || !w.dig || !w.cand || !w.idx || !w.ord || !w.kd || !w.sc || !w.rc || !w.pr || !w.gsc ||
        !w.dmask || !w.digmask || !w.gord || !w.gign || !w.gtm)
        goto fail;

    for (k = 0; k < K; ++k) {
        int gi = w.gk[k], ge = w.gk[k + 1], di = w.dk[k], de = w.dk[k + 1];
        int ngroups = 0;
        size_t npos = 0;
        for (a = 0; a < A; ++a) w.npig[a] = 0;
        // ---- evaluateImg (cocoeval.py:229) for every image of this category and every area range
        while (gi < ge || di < de) {
            int g0 = gi, d0 = di, img, ng, nd_all, nd, q, j, s;
            if (gi < ge && di < de) {
                int x = g->a_img[w.gidx[gi]], y = w.dimg[w.didx[di]];
                img = x < y ? x : y;
            } else img = gi < ge ? g->a_img[w.gidx[gi]] : w.dimg[w.didx[di]];
            while (gi < ge && g->a_img[w.gidx[gi]] == img) ++gi;
            while (di < de && w.dimg[w.didx[di]] == img) ++di;
            ng = gi - g0;
            nd_all = di - d0;
            // detections: highest score first, stable, cut at the largest maxDets
            for (q = 0; q < nd_all; ++q) w.gsc[q] = d->score[w.didx[d0 + q]];
            map_sort_desc(w.gsc, nd_all, w.ord);
            nd = nd_all < maxdet ? nd_all : maxdet;
            for (q = 0; q < nd; ++q) w.kd[q] = w.didx[d0 + w.ord[q]];
            // IoU of each kept detection with each ground truth, the ground truths in file order
            if (ng && (size_t)nd > ((size_t)-1) / (size_t)ng / sizeof(double)) goto fail;
            if (map_grow((void **)&w.iou, &iou_cap, (size_t)nd * (size_t)ng, sizeof(double))) goto fail;
            for (q = 0; q < nd; ++q) {
                const double *D = d->box + (size_t)4 * w.kd[q];
                for (j = 0; j < ng; ++j) {
                    int ai = w.gidx[g0 + j];
                    w.iou[(size_t)q * ng + j] = map_bb_iou(D, g->a_box + (size_t)4 * ai, g->a_crowd[ai]);
                }
            }
            w.gstart[ngroups] = (int)npos;
            w.gcnt[ngroups] = nd;
            for (q = 0; q < nd; ++q) w.score[npos + q] = d->score[w.kd[q]];
            for (a = 0; a < A; ++a) {
                double lo = p->area_lo[a], hi = p->area_hi[a];
                int o = 0;
                // cocoeval.py:239-257: a ground truth is ignored when it is a crowd or its area is outside
                // the range; the ignored ones go last, each group in file order
                for (s = 0; s < 2; ++s) {
                    for (j = 0; j < ng; ++j) {
                        int ai = w.gidx[g0 + j];
                        double ar = g->a_area[ai];
                        int ig = g->a_crowd[ai] || ar < lo || ar > hi;
                        if (ig == s) {
                            w.gord[o] = j;
                            w.gign[o] = (unsigned char)ig;
                            ++o;
                        }
                    }
                    if (s == 0) w.npig[a] += o;
                }
                for (j = 0; j < ng; ++j) w.gtm[j] = 0;
                for (q = 0; q < nd; ++q) {
                    w.dmask[q] = 0;
                    w.digmask[q] = 0;
                }
                for (t = 0; t < T; ++t) {
                    for (q = 0; q < nd; ++q) {
                        // cocoeval.py:276: min(t, 1 - 1e-10)
                        double iou = (1 - 1e-10 < p->iou_thrs[t]) ? 1 - 1e-10 : p->iou_thrs[t];
                        int mm = -1;
                        for (s = 0; s < ng; ++s) {
                            int jj = w.gord[s];
                            // cocoeval.py:280-290
                            if (((w.gtm[s] >> t) & 1) && !g->a_crowd[w.gidx[g0 + jj]]) continue;
                            if (mm > -1 && w.gign[mm] == 0 && w.gign[s] == 1) break;
                            if (w.iou[(size_t)q * ng + jj] < iou) continue;
                            iou = w.iou[(size_t)q * ng + jj];
                            mm = s;
                        }
                        if (mm == -1) continue;
                        w.dmask[q] = (uint16_t)(w.dmask[q] | (1u << t));
                        if (w.gign[mm]) w.digmask[q] = (uint16_t)(w.digmask[q] | (1u << t));
                        w.gtm[mm] = (uint16_t)(w.gtm[mm] | (1u << t));
                    }
                }
                // an unmatched detection outside the area range is ignored (cocoeval.py:298)
                for (q = 0; q < nd; ++q) {
                    const double *D = d->box + (size_t)4 * w.kd[q];
                    double ar = D[2] * D[3];
                    if (ar < lo || ar > hi) w.digmask[q] = (uint16_t)(w.digmask[q] | (~w.dmask[q] & ((1u << T) - 1)));
                    w.dm[(size_t)a * maxd + npos + q] = w.dmask[q];
                    w.dig[(size_t)a * maxd + npos + q] = w.digmask[q];
                }
            }
            npos += (size_t)nd;
            ++ngroups;
        }
        if (ngroups == 0) continue;
        // ---- accumulate (cocoeval.py:315) for this category
        for (m = 0; m < M; ++m) {
            int n = 0, gg;
            for (gg = 0; gg < ngroups; ++gg) {
                int cnt = w.gcnt[gg] < p->max_dets[m] ? w.gcnt[gg] : p->max_dets[m], q;
                for (q = 0; q < cnt; ++q) {
                    w.cand[n] = w.gstart[gg] + q;
                    w.sc[n] = w.score[w.cand[n]];
                    ++n;
                }
            }
            map_sort_desc(w.sc, n, w.idx);
            for (a = 0; a < A; ++a) {
                double npig = (double)w.npig[a];
                if (w.npig[a] == 0) continue;
                for (t = 0; t < T; ++t) {
                    double tp = 0, fp = 0;
                    for (i = 0; i < (size_t)n; ++i) {
                        size_t pos = (size_t)w.cand[w.idx[i]];
                        int mf = (w.dm[(size_t)a * maxd + pos] >> t) & 1;
                        int igf = (w.dig[(size_t)a * maxd + pos] >> t) & 1;
                        if (mf && !igf) tp += 1;
                        if (!mf && !igf) fp += 1;
                        w.rc[i] = tp / npig;
                        w.pr[i] = tp / (fp + tp + DBL_EPSILON);   // cocoeval.py:385
                    }
                    MAP_R(r, t, k, a, m) = n ? w.rc[n - 1] : 0;
                    for (i = (size_t)n; i-- > 1;) {
                        if (w.pr[i] > w.pr[i - 1]) w.pr[i - 1] = w.pr[i];
                    }
                    for (ri = 0; ri < R; ++ri) MAP_P(r, t, ri, k, a, m) = 0;
                    for (ri = 0; ri < R; ++ri) {
                        // np.searchsorted(rc, recThrs[ri], side='left'); past the end the rest stays 0
                        int lo = 0, hi = n;
                        while (lo < hi) {
                            int mid = lo + (hi - lo) / 2;
                            if (w.rc[mid] < p->rec_thrs[ri]) lo = mid + 1;
                            else hi = mid;
                        }
                        if (lo >= n) break;
                        MAP_P(r, t, ri, k, a, m) = w.pr[lo];
                    }
                }
            }
        }
    }
    ret = 0;
    msg = 0;
fail:
    if (ret != 0) {
        if (msg) map_fail(err, errlen, "map", 0, 0, "%s", msg);
        map_result_free(r);
        memset(r, 0, sizeof *r);
    }
    map_ws_free(&w);
    return ret;
}

// ================================================================== summarize and print
// The 12 lines of cocoeval.py:_summarizeDets: ap, iouThr (< 0: all), area label, index into maxDets
// (-1: the literal default 100 of the first line)
static const struct {
    int ap;
    double iou;
    const char *lbl;
    int mi;
} map_sum_def[12] = {
    {1, -1, "all", -1},   {1, .5, "all", 2},     {1, .75, "all", 2},   {1, -1, "small", 2},  {1, -1, "medium", 2}, {1, -1, "large", 2},
    {0, -1, "all", 0},    {0, -1, "all", 1},     {0, -1, "all", 2},    {0, -1, "small", 2}, {0, -1, "medium", 2}, {0, -1, "large", 2},
};

int map_summarize(const map_params *p, map_result *r)
{
    int i, t, ri, k;
    if (r->A != 4 || r->M != 3 || p->n_area != 4 || p->n_max != 3 || r->T != p->n_iou || r->R != p->n_rec) return -1;
    for (i = 0; i < 12; ++i) {
        int aind = -1, mind = -1, x;
        int want = map_sum_def[i].mi < 0 ? 100 : p->max_dets[map_sum_def[i].mi];
        double sum = 0;
        long cnt = 0;
        for (x = 0; x < p->n_area; ++x) {
            if (strcmp(p->area_lbl[x], map_sum_def[i].lbl) == 0) {
                aind = x;
                break;
            }
        }
        for (x = 0; x < p->n_max; ++x) {
            if (p->max_dets[x] == want) {
                mind = x;
                break;
            }
        }
        if (aind >= 0 && mind >= 0) {
            for (t = 0; t < r->T; ++t) {
                // cocoeval.py:417: np.where(iouThr == p.iouThrs): exact equality
                if (map_sum_def[i].iou >= 0 && p->iou_thrs[t] != map_sum_def[i].iou) continue;
                if (map_sum_def[i].ap) {
                    for (ri = 0; ri < r->R; ++ri) {
                        for (k = 0; k < r->K; ++k) {
                            double v = MAP_P(r, t, ri, k, aind, mind);
                            if (v > -1) {
                                sum += v;
                                ++cnt;
                            }
                        }
                    }
                } else {
                    for (k = 0; k < r->K; ++k) {
                        double v = MAP_R(r, t, k, aind, mind);
                        if (v > -1) {
                            sum += v;
                            ++cnt;
                        }
                    }
                }
            }
        }
        r->stats[i] = cnt ? sum / (double)cnt : -1;
    }
    return 0;
}

void map_print_summary(FILE *out, const map_params *p, const double stats[12])
{
    int i;
    for (i = 0; i < 12; ++i) {
        char iou[32];
        int want = map_sum_def[i].mi < 0 ? 100 : (map_sum_def[i].mi < p->n_max ? p->max_dets[map_sum_def[i].mi] : 0);
        if (map_sum_def[i].iou < 0) snprintf(iou, sizeof iou, "%0.2f:%0.2f", p->iou_thrs[0], p->iou_thrs[p->n_iou - 1]);
        else snprintf(iou, sizeof iou, "%0.2f", map_sum_def[i].iou);
        fprintf(out, " %-18s %s @[ IoU=%-9s | area=%6s | maxDets=%3d ] = %0.3f\n", map_sum_def[i].ap ? "Average Precision" : "Average Recall",
                map_sum_def[i].ap ? "(AP)" : "(AR)", iou, map_sum_def[i].lbl, want, stats[i]);
    }
}

// ================================================================== run and helpers
int map_run(const map_gt *g, const char *dets_path, int raw, FILE *out, char *err, size_t errlen)
{
    map_dets *d = 0;
    map_params p;
    map_result r;
    char e2[480];
    int i;
    if (map_dets_read(dets_path, &d, err, errlen)) return -1;
    map_params_default(&p);
    if (map_evaluate(g, d, &p, &r, e2, sizeof e2)) {
        map_dets_free(d);
        return map_fail(err, errlen, dets_path, 0, 0, "%s", e2);
    }
    map_dets_free(d);
    map_summarize(&p, &r);
    if (r.n_dropped > 0) fprintf(stderr, "map: %d detections of categories outside the ground truth ignored\n", r.n_dropped);
    if (raw) {
        for (i = 0; i < 12; ++i) fprintf(out, "%.17g\n", r.stats[i]);
    } else {
        map_print_summary(out, &p, r.stats);
    }
    map_result_free(&r);
    return 0;
}

int coco_image_id_from_path(const char *path)
{
    const char *base = strrchr(path, '/');
    const char *u;
    base = base ? base + 1 : path;
    u = strrchr(base, '_');
    return atoi(u ? u + 1 : base);
}
