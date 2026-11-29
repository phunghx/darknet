// COCO run-length masks and polygons: a port of the parts of pycocotools' maskApi.c (2.0.11) that mask AP needs.
// See src/rle.h and .planmcp/spec-m2c1-segm-ap.md section 2 for every formula; there is no maskApi.c on disk, so
// they were written from memory of it and checked against pycocotools' compiled _mask.abi3.so.
//
// This file is compiled with -fno-fast-math -ffp-contract=off (Makefile): under -Ofast (xd+.5)/scale becomes
// *0.2 (inexact), the integrality test xd != floor(xd) breaks, (ye-ys)/dx loses its rounding, and the compiler
// may fuse a product somewhere other than the three fma() sites below. The arm64 wheel that is the oracle fused
// exactly those three: scale*xy+.5 (an assumption that no input can tell apart, see the spec), and xs+s*t+.5 and
// ys+s*t+.5 of the edge walk (the fma is inside, the .5 is added after).
#include "rle.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RLE_FAIL(MSG)        \
    do {                     \
        if (why) *why = MSG; \
        goto fail;           \
    } while (0)

void rle_free(rle_t *r)
{
    if (!r) return;
    free(r->cnts);
    r->cnts = 0;
    r->m = 0;
}

// ------------------------------------------------------------------ encode, decode, area, bbox
int rle_encode(rle_t *r, const uint8_t *mask, uint32_t h, uint32_t w)
{
    uint64_t a = (uint64_t)h * w, j;
    size_t n = 1, k = 0;
    uint32_t c = 0;
    uint8_t p = 0;
    uint32_t *cnts;
    memset(r, 0, sizeof *r);
    if (!h || !w || a > RLE_MAX_PIXELS) return -1;
    for (j = 0; j < a; ++j) {
        if (mask[j] != p) {
            ++n;
            p = mask[j];
        }
    }
    cnts = malloc(n * sizeof *cnts);
    if (!cnts) return -1;
    p = 0;
    for (j = 0; j < a; ++j) {
        if (mask[j] != p) {
            cnts[k++] = c;
            c = 0;
            p = mask[j];
        }
        ++c;
    }
    cnts[k++] = c;
    r->h = h;
    r->w = w;
    r->m = k;
    r->cnts = cnts;
    return 0;
}

int rle_decode(const rle_t *r, uint8_t *mask)
{
    uint64_t a = (uint64_t)r->h * r->w, pos = 0;
    size_t j;
    uint8_t v = 0;
    for (j = 0; j < r->m; ++j) {
        if (r->cnts[j] > a - pos) return -1;
        memset(mask + pos, v, r->cnts[j]);
        pos += r->cnts[j];
        v = (uint8_t)!v;
    }
    return pos == a ? 0 : -1;
}

uint64_t rle_area(const uint32_t *cnts, size_t m)
{
    uint64_t a = 0;
    size_t j;
    for (j = 1; j < m; j += 2) a += cnts[j];
    return a;
}

// rleToBbox. The initial xs of maskApi is w; every x of a canonical mask is below w, so the maximum of uint32 does the same.
void rle_bbox(uint32_t h, const uint32_t *cnts, size_t m, double bb[4])
{
    uint32_t xs = 0xffffffffu, ys = h, xe = 0, ye = 0, xp = 0, cc = 0, t, x, y;
    size_t j;
    m = (m / 2) * 2;
    if (m == 0 || h == 0) {
        bb[0] = bb[1] = bb[2] = bb[3] = 0;
        return;
    }
    for (j = 0; j < m; ++j) {
        cc += cnts[j];
        t = cc - (uint32_t)(j % 2);
        y = t % h;
        x = (t - y) / h;
        if (j % 2 == 0) xp = x;
        else if (xp < x) {
            ys = 0;
            ye = h - 1;
        }
        if (x < xs) xs = x;
        if (x > xe) xe = x;
        if (y < ys) ys = y;
        if (y > ye) ye = y;
    }
    bb[0] = xs;
    bb[1] = ys;
    bb[2] = (double)(xe - xs + 1);
    bb[3] = (double)(ye - ys + 1);
}

// ------------------------------------------------------------------ merge (union)
int rle_merge(rle_t *out, const rle_t *rs, size_t n)
{
    uint32_t h, w;
    size_t i, total = 0, ma, mo = 0;
    uint32_t *a = 0, *b = 0, *t;
    memset(out, 0, sizeof *out);
    if (n == 0) return -1;
    h = rs[0].h;
    w = rs[0].w;
    for (i = 0; i < n; ++i) {
        if (rs[i].h != h || rs[i].w != w || rs[i].m == 0 || !rs[i].cnts) return -1;
        if (total > ((size_t)-1) / 8 - rs[i].m) return -1;
        total += rs[i].m;
    }
    if (n == 1) {
        out->cnts = malloc(rs[0].m * sizeof *out->cnts);
        if (!out->cnts) return -1;
        memcpy(out->cnts, rs[0].cnts, rs[0].m * sizeof *out->cnts);
        out->h = h;
        out->w = w;
        out->m = rs[0].m;
        return 0;
    }
    // the union of two lists has at most as many runs as the two together, so `total` bounds every step
    a = malloc((total + 2) * sizeof *a);
    b = malloc((total + 2) * sizeof *b);
    if (!a || !b) goto fail;
    ma = rs[0].m;
    memcpy(a, rs[0].cnts, ma * sizeof *a);
    for (i = 1; i < n; ++i) {
        const uint32_t *B = rs[i].cnts;
        size_t mb = rs[i].m, ia = 1, ib = 1;
        uint32_t ca = a[0], cb = B[0], cc = 0, c, ct = 1;
        int va = 0, vb = 0, v = 0, vp;
        mo = 0;
        while (ct > 0) {
            // one list ended and the other did not: they do not add up to the same total (a checked RLE never does this)
            if ((ca == 0 && ia >= ma) != (cb == 0 && ib >= mb)) {
                b[mo++] = cc;
                break;
            }
            c = ca < cb ? ca : cb;
            cc += c;
            ct = 0;
            ca -= c;
            if (!ca && ia < ma) {
                ca = a[ia++];
                va = !va;
            }
            ct += ca;
            cb -= c;
            if (!cb && ib < mb) {
                cb = B[ib++];
                vb = !vb;
            }
            ct += cb;
            vp = v;
            v = va || vb;
            if (v != vp || ct == 0) {
                b[mo++] = cc;
                cc = 0;
            }
        }
        t = a;
        a = b;
        b = t;
        ma = mo;
    }
    free(b);
    out->cnts = a;
    out->h = h;
    out->w = w;
    out->m = ma;
    return 0;
fail:
    free(a);
    free(b);
    return -1;
}

// ------------------------------------------------------------------ polygons
static int rle_cmp_u32(const void *x, const void *y)
{
    uint32_t a = *(const uint32_t *)x, b = *(const uint32_t *)y;
    return (a > b) - (a < b);
}

int rle_from_poly(rle_t *r, const double *xy, size_t k, uint32_t h, uint32_t w, const char **why)
{
    const double scale = 5;
    int *x = 0, *y = 0, *u = 0, *v = 0;
    uint32_t *a = 0, *t;
    uint64_t walk = 0;
    size_t j, m, n;
    memset(r, 0, sizeof *r);
    if (why) *why = 0;
    if (k == 0) RLE_FAIL("polygon has no point");
    if (!h || !w) RLE_FAIL("image has no pixel (h or w is 0)");
    if ((uint64_t)h * w > RLE_MAX_PIXELS) RLE_FAIL("image has more than 2^31-1 pixels");
    for (j = 0; j < 2 * k; ++j) {
        double c = xy[j];
        if (!isfinite(c)) RLE_FAIL("polygon coordinate is not finite");
        if (!(fabs(c) <= RLE_MAX_COORD)) RLE_FAIL("polygon coordinate is beyond +-2^20");
    }
    x = malloc((k + 1) * sizeof *x);
    y = malloc((k + 1) * sizeof *y);
    if (!x || !y) RLE_FAIL("out of memory");
    // upsample by 5 and round: fma(scale, v, .5) is scale*v+.5 contracted, as the wheel's compiler did
    for (j = 0; j < k; ++j) x[j] = (int)fma(scale, xy[j * 2 + 0], .5);
    x[k] = x[0];
    for (j = 0; j < k; ++j) y[j] = (int)fma(scale, xy[j * 2 + 1], .5);
    y[k] = y[0];
    for (j = 0; j < k; ++j) {
        int dx = abs(x[j] - x[j + 1]), dy = abs(y[j] - y[j + 1]);
        walk += (uint64_t)(dx > dy ? dx : dy) + 1;
    }
    if (walk > RLE_MAX_WALK) RLE_FAIL("polygon walk is longer than 2^24 points");
    m = (size_t)walk;
    u = malloc(m * sizeof *u);
    v = malloc(m * sizeof *v);
    if (!u || !v) RLE_FAIL("out of memory");
    // the walk along every edge, point by point at the upsampled resolution
    m = 0;
    for (j = 0; j < k; ++j) {
        int xs = x[j], xe = x[j + 1], ys = y[j], ye = y[j + 1], dx, dy, tt, d, flip, sw;
        double s;
        dx = abs(xe - xs);
        dy = abs(ys - ye);
        flip = (dx >= dy && xs > xe) || (dx < dy && ys > ye);
        if (flip) {
            sw = xs;
            xs = xe;
            xe = sw;
            sw = ys;
            ys = ye;
            ye = sw;
        }
        // a zero-length edge: pycocotools divides 0 by 0 and casts a NaN; the value is never read (spec P5)
        if (dx == 0 && dy == 0) s = 0;
        else s = dx >= dy ? (double)(ye - ys) / dx : (double)(xe - xs) / dy;
        if (dx >= dy) {
            for (d = 0; d <= dx; ++d) {
                tt = flip ? dx - d : d;
                u[m] = tt + xs;
                v[m] = (int)(fma(s, (double)tt, (double)ys) + .5);
                m++;
            }
        } else {
            for (d = 0; d <= dy; ++d) {
                tt = flip ? dy - d : d;
                v[m] = tt + ys;
                u[m] = (int)(fma(s, (double)tt, (double)xs) + .5);
                m++;
            }
        }
    }
    free(x);
    free(y);
    x = y = 0;
    // the points along the y-boundary, downsampled to pixels
    a = malloc((m + 1) * sizeof *a);
    if (!a) RLE_FAIL("out of memory");
    n = 0;
    for (j = 1; j < m; ++j) {
        if (u[j] != u[j - 1]) {
            double xd, yd;
            xd = (double)(u[j] < u[j - 1] ? u[j] : u[j] - 1);
            xd = (xd + .5) / scale - .5;
            if (floor(xd) != xd || xd < 0 || xd >= (double)w) continue;
            yd = (double)(v[j] < v[j - 1] ? v[j] : v[j - 1]);
            yd = (yd + .5) / scale - .5;
            if (yd < 0) yd = 0;
            else if (yd > h) yd = h;
            yd = ceil(yd);
            a[n++] = (uint32_t)((uint64_t)(int)xd * h + (uint64_t)(int)yd);
        }
    }
    free(u);
    free(v);
    u = v = 0;
    // the run lengths: the sorted boundary indices plus h*w, as differences; zero differences are folded
    a[n++] = (uint32_t)((uint64_t)h * w);
    qsort(a, n, sizeof *a, rle_cmp_u32);
    {
        uint32_t p = 0;
        for (j = 0; j < n; ++j) {
            uint32_t tv = a[j];
            a[j] -= p;
            p = tv;
        }
    }
    {
        size_t o = 0;
        j = 0;
        a[o++] = a[j++];    // in place: o never passes j
        while (j < n) {
            if (a[j] > 0) a[o++] = a[j++];
            else {
                j++;
                if (j < n) a[o - 1] += a[j++];
            }
        }
        n = o;
    }
    t = realloc(a, n * sizeof *a);
    if (t) a = t;
    r->h = h;
    r->w = w;
    r->m = n;
    r->cnts = a;
    return 0;
fail:
    free(x);
    free(y);
    free(u);
    free(v);
    free(a);
    return -1;
}

int rle_from_bbox(rle_t *r, const double bb[4], uint32_t h, uint32_t w, const char **why)
{
    double xs = bb[0], xe = xs + bb[2], ys = bb[1], ye = ys + bb[3];
    double xy[8];
    xy[0] = xs;
    xy[1] = ys;
    xy[2] = xs;
    xy[3] = ye;
    xy[4] = xe;
    xy[5] = ye;
    xy[6] = xe;
    xy[7] = ys;
    return rle_from_poly(r, xy, 4, h, w, why);
}

// ------------------------------------------------------------------ strings
char *rle_to_string(const uint32_t *cnts, size_t m)
{
    char *s;
    size_t i, p = 0;
    if (m > (((size_t)-1) - 1) / 7) return NULL;
    s = malloc(m * 7 + 1);
    if (!s) return NULL;
    for (i = 0; i < m; ++i) {
        int64_t x = (int64_t)cnts[i];
        int more;
        if (i > 2) x -= (int64_t)cnts[i - 2];
        do {
            int c = (int)(x & 0x1f);
            x >>= 5;
            more = (c & 0x10) ? x != -1 : x != 0;
            if (more) c |= 0x20;
            s[p++] = (char)(c + 48);
        } while (more);
    }
    s[p] = 0;
    return s;
}

int rle_from_string(rle_t *r, const char *s, size_t n, uint32_t h, uint32_t w, size_t *off, const char **why)
{
    uint32_t *cnts = 0, *t;
    size_t m = 0, p = 0;
    memset(r, 0, sizeof *r);
    if (off) *off = 0;
    if (n == 0) RLE_FAIL("counts string is empty");
    cnts = malloc(n * sizeof *cnts);   // a count takes at least one char
    if (!cnts) {
        if (why) *why = "out of memory";
        return -1;
    }
    while (p < n) {
        size_t start = p;
        int64_t x = 0;
        int k = 0;
        for (;;) {
            int c;
            if (p >= n) {
                if (off) *off = start;
                RLE_FAIL("counts string ends inside a group (the last character has the continuation bit)");
            }
            if ((unsigned char)s[p] < 48 || (unsigned char)s[p] > 111) {
                if (off) *off = p;
                RLE_FAIL("counts string has a character outside 48..111");
            }
            c = (unsigned char)s[p] - 48;
            x |= (int64_t)(c & 0x1f) << (5 * k);
            ++p;
            ++k;
            if (!(c & 0x20)) {
                if (c & 0x10) x = (int64_t)((uint64_t)x | (~(uint64_t)0 << (5 * k)));   // sign extension
                break;
            }
            if (k >= 7) {
                if (off) *off = start;
                RLE_FAIL("a count has more than 7 groups");
            }
        }
        if (m > 2) x += (int64_t)cnts[m - 2];
        if (x < 0) {
            if (off) *off = start;
            RLE_FAIL("a count is below 0");
        }
        if (x > (int64_t)0xffffffffLL) {
            if (off) *off = start;
            RLE_FAIL("a count is above 2^32-1");
        }
        cnts[m++] = (uint32_t)x;
    }
    t = realloc(cnts, m * sizeof *cnts);
    if (t) cnts = t;
    r->h = h;
    r->w = w;
    r->m = m;
    r->cnts = cnts;
    return 0;
fail:
    free(cnts);
    return -1;
}

int rle_check(const rle_t *r, const char **why)
{
    uint64_t sum = 0, want;
    size_t i;
    if (why) *why = 0;
    if (!r->h || !r->w) {
        if (why) *why = "image has no pixel (h or w is 0)";
        return -1;
    }
    want = (uint64_t)r->h * r->w;
    if (want > RLE_MAX_PIXELS) {
        if (why) *why = "image has more than 2^31-1 pixels";
        return -1;
    }
    if (r->m == 0 || !r->cnts) {
        if (why) *why = "mask has no count";
        return -1;
    }
    for (i = 0; i < r->m; ++i) {
        if (i >= 1 && r->cnts[i] == 0) {
            if (why) *why = "mask has a zero count at index 1 or later (not a canonical RLE)";
            return -1;
        }
        sum += r->cnts[i];
        if (sum > want) break;
    }
    if (sum != want) {
        if (why) *why = "mask counts do not add up to h*w";
        return -1;
    }
    return 0;
}

// ------------------------------------------------------------------ IoU
double rle_iou_bb(const rle_t *d, const double D[4], const rle_t *g, const double G[4], int crowd)
{
    double da = D[2] * D[3], ga = G[2] * G[3], w, h, i, u, o;
    size_t ka, kb, a = 1, b = 1;
    uint32_t ca, cb, c, ct = 1, ii = 0, uu = 0;
    int va = 0, vb = 0;
    w = fmin(D[2] + D[0], G[2] + G[0]) - fmax(D[0], G[0]);
    if (w <= 0) return 0;
    h = fmin(D[3] + D[1], G[3] + G[1]) - fmax(D[1], G[1]);
    if (h <= 0) return 0;
    i = w * h;
    u = crowd ? da : da + ga - i;
    o = i / u;
    if (!(o > 0)) return o;
    if (d->h != g->h || d->w != g->w) return -1;
    if (!d->cnts || !g->cnts || d->m == 0 || g->m == 0) return 0;
    ka = d->m;
    kb = g->m;
    ca = d->cnts[0];
    cb = g->cnts[0];
    while (ct > 0) {
        // one list ended and the other did not: no total to agree on (a checked RLE never does this)
        if ((ca == 0 && a >= ka) != (cb == 0 && b >= kb)) break;
        c = ca < cb ? ca : cb;
        if (va || vb) {
            uu += c;
            if (va && vb) ii += c;
        }
        ct = 0;
        ca -= c;
        if (!ca && a < ka) {
            ca = d->cnts[a++];
            va = !va;
        }
        ct += ca;
        cb -= c;
        if (!cb && b < kb) {
            cb = g->cnts[b++];
            vb = !vb;
        }
        ct += cb;
    }
    if (ii == 0) uu = 1;
    else if (crowd) uu = (uint32_t)rle_area(d->cnts, d->m);
    return (double)ii / (double)uu;
}

double rle_iou(const rle_t *d, const rle_t *g, int crowd)
{
    double dbb[4], gbb[4];
    rle_bbox(d->h, d->cnts, d->m, dbb);
    rle_bbox(g->h, g->cnts, g->m, gbb);
    return rle_iou_bb(d, dbb, g, gbb, crowd);
}

void rle_iou_matrix(const rle_t *d, size_t nd, const rle_t *g, size_t ng, const uint8_t *crowd, double *out)
{
    double *db = malloc((nd + 1) * 4 * sizeof(double)), *gb = malloc((ng + 1) * 4 * sizeof(double));
    size_t i, j;
    if (!db || !gb) {
        for (i = 0; i < nd; ++i) {
            for (j = 0; j < ng; ++j) out[i * ng + j] = rle_iou(d + i, g + j, crowd && crowd[j]);
        }
        free(db);
        free(gb);
        return;
    }
    for (i = 0; i < nd; ++i) rle_bbox(d[i].h, d[i].cnts, d[i].m, db + 4 * i);
    for (j = 0; j < ng; ++j) rle_bbox(g[j].h, g[j].cnts, g[j].m, gb + 4 * j);
    for (i = 0; i < nd; ++i) {
        for (j = 0; j < ng; ++j) out[i * ng + j] = rle_iou_bb(d + i, db + 4 * i, g + j, gb + 4 * j, crowd && crowd[j]);
    }
    free(db);
    free(gb);
}
