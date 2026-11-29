// Instance masks: the ground-truth plane builder and the inference of a mask from its coefficients.
//
// Spec: .planmcp/spec-m2c2-proto-masks.md, statements 16 to 25 (a check prints `FAIL <section>:`).
//
//   plane        mask_plane_size, mask_plane_build against the hand-worked planes of a 16 x 16 net
//   plane_random 200 random lists against the plane painted object by object from rle_decode(rle_from_poly(polygon / 4)) in bytes
//   decode_hand  a 6 x 4 image on a 12 x 12 net, a 3 x 3 prototype plane, NM 2: the 24 logits derived on paper, the mask equals the table
//   letterbox    tall, wide, square and odd-pad images against an oracle that inverts correct_yolo_boxes itself
//   crop         the half-open centre rule of the crop to the predicted box
//   nonfinite    NaN, +-inf and huge values in a coefficient or a prototype
//   rle          the counts string, rle_from_string, the JSON escape read back by map_dets_parse_ex
//   det_mask     get_network_boxes copies the coefficients of the cell into det.mask
//   order        detect_masks after NMS, one mask at a time (peak memory), -1 on a net without masks
//   gpu          detect_masks of a GPU net equals the CPU net's, bit for bit (a build without GPU: SKIP)
//
// The oracles are independent of the code: the plane is painted from rle.c's own rasterisation with explicit bytes, the letterbox
// mapping is found with correct_yolo_boxes (two probes of its linear map), the bilinear value is a lerp of lerps, and the hand
// numbers are worked out in the source.
#include "harness.h"
#include "detect_layer.h"
#include "proto_layer.h"
#include "map.h"
#include "rle.h"
#include "yolo_layer.h"

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

enum { S_PLANE, S_PLANE_RANDOM, S_DECODE, S_LETTERBOX, S_CROP, S_NONFINITE, S_RLE, S_DET_MASK, S_ORDER, S_GPU, S_N };
static const char *mi_secname[S_N] = {"plane", "plane_random", "decode_hand", "letterbox", "crop", "nonfinite", "rle", "det_mask", "order", "gpu"};
static int mi_checks[S_N], mi_fails[S_N];

#define MI_CHECK(sec, cond, ...)                          \
    do {                                                  \
        int mi_ok_ = (cond) ? 1 : 0;                      \
        ++mi_checks[(sec)];                               \
        if (!mi_ok_) {                                    \
            ++mi_fails[(sec)];                            \
            printf("  FAIL %s: ", mi_secname[(sec)]);     \
            printf(__VA_ARGS__);                          \
            printf("\n");                                 \
        }                                                 \
    } while (0)

// NaN (kind 0), +inf (1) or -inf (-1) written into memory from a volatile bit pattern: -Ofast on Apple clang assumes that no float is NaN or
// infinite and folds a constant one built any other way to 0
static void mi_setf(float *dst, int kind)
{
    volatile uint32_t b = kind == 0 ? 0x7fc00000U : (kind > 0 ? 0x7f800000U : 0xff800000U);
    uint32_t c = b;
    memcpy(dst, &c, sizeof c);
}

static void mi_setd(double *dst, int kind)
{
    volatile uint64_t b = kind == 0 ? 0x7ff8000000000000ULL : (kind > 0 ? 0x7ff0000000000000ULL : 0xfff0000000000000ULL);
    uint64_t c = b;
    memcpy(dst, &c, sizeof c);
}

static uint32_t mi_rs;

static double mi_u(void)
{
    mi_rs = h_hash(mi_rs * 747796405U + 2891336453U);
    return (double)(mi_rs >> 8) * (1.0 / 16777216.0);
}

static int mi_i(int n)
{
    return (int)(mi_u() * n);
}

// ---------------------------------------------------------------- plane
static int mi_plane_is(const float *plane, const int *want, int n)
{
    int k;
    for (k = 0; k < n; ++k) {
        if (plane[k] != (float)want[k]) return 0;
    }
    return 1;
}

static void mi_plane_show(const char *what, const float *plane, int n)
{
    int k;
    printf("    %s:", what);
    for (k = 0; k < n; ++k) printf(" %g", plane[k]);
    printf("\n");
}

static void mi_plane_section(void)
{
    int wp = -7, hp = -7;
    float plane[16];
    const char *why = 0;
    int k;
    MI_CHECK(S_PLANE, mask_plane_size(128, 96, &wp, &hp) == 0 && wp == 32 && hp == 24, "mask_plane_size(128, 96) gives %d x %d, expected 32 x 24", wp, hp);
    {
        static const int bad[5][2] = {{130, 96}, {128, 94}, {0, 96}, {96, 0}, {-4, 8}};
        for (k = 0; k < 5; ++k) {
            wp = hp = -7;
            MI_CHECK(S_PLANE, mask_plane_size(bad[k][0], bad[k][1], &wp, &hp) == -1 && wp == -7 && hp == -7, "mask_plane_size(%d, %d) is not refused (or touched its outputs)", bad[k][0], bad[k][1]);
        }
    }
    {
        // the triangle of the M2c1 hand case: (0,0), (12,0), (0,12) of a 16 x 16 net = (0,0), (3,0), (0,3) on the 4 x 4 plane, counts [0, 2, 2, 1, 11]
        static const double tri[6] = {0, 0, 12, 0, 0, 12};
        const double *xy[1] = {tri};
        int kk[1] = {3};
        mask_obj o = {1, xy, kk, 0};
        static const int want[16] = {1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, &o, 1, &why) == 0 && mi_plane_is(plane, want, 16), "the triangle: the plane is not 1 at (0,0), (0,1), (1,0) only");
        if (!mi_plane_is(plane, want, 16)) mi_plane_show("triangle", plane, 16);
    }
    {
        // rectangles (0,0)-(12,12) (3 x 3 pixels) and (8,8)-(16,16) (2 x 2), in both orders: the later one wins
        static const double ra[8] = {0, 0, 12, 0, 12, 12, 0, 12}, rb[8] = {8, 8, 16, 8, 16, 16, 8, 16};
        const double *xy_ab[2] = {ra, rb}, *xy_ba[2] = {rb, ra};
        int kk[2] = {4, 4};
        mask_obj ab[2] = {{1, &xy_ab[0], &kk[0], 0}, {1, &xy_ab[1], &kk[1], 0}};
        mask_obj ba[2] = {{1, &xy_ba[0], &kk[0], 0}, {1, &xy_ba[1], &kk[1], 0}};
        static const int want_ab[16] = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 2, 2, 0, 0, 2, 2};
        static const int want_ba[16] = {2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 1, 0, 0, 1, 1};
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, ab, 2, &why) == 0 && mi_plane_is(plane, want_ab, 16), "rectangles A then B: wrong plane");
        if (!mi_plane_is(plane, want_ab, 16)) mi_plane_show("A then B", plane, 16);
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, ba, 2, &why) == 0 && mi_plane_is(plane, want_ba, 16), "rectangles B then A: wrong plane");
        if (!mi_plane_is(plane, want_ba, 16)) mi_plane_show("B then A", plane, 16);
    }
    {
        // an RLE object of 8 x 8 with ones on rows and columns 2 to 5: the plane pixel (py, px) samples the source pixel floor((px + .5) * 8 / 4) = 2 px + 1:
        // 1, 3, 5, 7: the ones are 3 and 5, so px, py in {1, 2}
        uint32_t cnts[9] = {18, 4, 4, 4, 4, 4, 4, 4, 18};
        rle_t r;
        mask_obj o = {0, 0, 0, 0};
        static const int want[16] = {0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0};
        r.h = 8; r.w = 8; r.m = 9; r.cnts = cnts;
        o.rle = &r;
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, &o, 1, &why) == 0 && mi_plane_is(plane, want, 16), "an 8 x 8 RLE object: the plane is not the 2 x 2 block at (1..2, 1..2)");
        if (!mi_plane_is(plane, want, 16)) mi_plane_show("rle", plane, 16);
    }
    {
        // a polygon inside one plane pixel leaves 0: (1,1), (3,1), (1,3) of the net is (.25,.25), (.75,.25), (.25,.75) of the plane
        static const double sm[6] = {1, 1, 3, 1, 1, 3};
        const double *xy[1] = {sm};
        int kk[1] = {3};
        mask_obj o = {1, xy, kk, 0};
        static const int want[16] = {0};
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, &o, 1, &why) == 0 && mi_plane_is(plane, want, 16), "a polygon inside one plane pixel: the plane is not all 0");
    }
    {
        // an empty object leaves its index unused: the triangle after it is object 2
        static const double tri[6] = {0, 0, 12, 0, 0, 12};
        const double *xy[1] = {tri};
        int kk[1] = {3};
        mask_obj os[2] = {{0, 0, 0, 0}, {1, xy, kk, 0}};
        static const int want[16] = {2, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, os, 2, &why) == 0 && mi_plane_is(plane, want, 16), "an empty object then the triangle: the triangle is not object 2");
        // n = 0: the plane is all 0
        for (k = 0; k < 16; ++k) plane[k] = 5;
        MI_CHECK(S_PLANE, mask_plane_build(plane, 16, 16, 0, 0, &why) == 0 && mi_plane_is(plane, (const int[16]){0}, 16), "no objects: the plane is not all 0");
    }
    {
        // refusals, each with a reason, the plane untouched
        static const double tri[6] = {0, 0, 12, 0, 0, 12};
        double bad[6] = {0, 0, 12, 0, 0, 12};
        const double *xy[1] = {tri}, *xyb[1] = {bad};
        int kk[1] = {3}, k0[1] = {0};
        mask_obj o = {1, xy, kk, 0}, ob = {1, xyb, kk, 0}, oz = {1, xy, k0, 0};
        int r;
        for (k = 0; k < 16; ++k) plane[k] = 7;
        why = 0;
        r = mask_plane_build(0, 16, 16, &o, 1, &why);
        MI_CHECK(S_PLANE, r == -1 && why && why[0], "a NULL plane is not refused with a reason");
        why = 0;
        r = mask_plane_build(plane, 16, 16, &o, (1 << 24) - 1, &why);
        MI_CHECK(S_PLANE, r == -1 && why && why[0], "n = 2^24 - 1 is not refused with a reason");
        why = 0;
        r = mask_plane_build(plane, 15, 16, &o, 1, &why);
        MI_CHECK(S_PLANE, r == -1 && why && why[0], "a net width of 15 is not refused with a reason");
        why = 0;
        mi_setd(&bad[2], 0);
        r = mask_plane_build(plane, 16, 16, &ob, 1, &why);
        MI_CHECK(S_PLANE, r == -1 && why && why[0], "a NaN coordinate is not refused with a reason");
        mi_setd(&bad[2], 1);
        why = 0;
        r = mask_plane_build(plane, 16, 16, &ob, 1, &why);
        MI_CHECK(S_PLANE, r == -1 && why && why[0], "an infinite coordinate is not refused with a reason");
        why = 0;
        r = mask_plane_build(plane, 16, 16, &oz, 1, &why);
        MI_CHECK(S_PLANE, r == -1 && why && why[0], "a polygon of 0 points is not refused with a reason");
        {
            int same = 1;
            for (k = 0; k < 16; ++k) same &= plane[k] == 7;
            MI_CHECK(S_PLANE, same, "a refused build changed the plane");
        }
    }
    printf("  16 x 16 net: triangle, two rectangles in both orders, an 8 x 8 RLE, a sub-pixel polygon, an empty object and the refusals match the hand planes\n");
}

// ---------------------------------------------------------------- plane_random
typedef struct {
    int npoly, k[3];
    double xy[3][16];
    int rle;                  // 1: an RLE object of sw x sh pixels in `bytes`
    int sw, sh;
    uint8_t bytes[24 * 24];
    rle_t r;
} mi_rand_obj;

static void mi_plane_random(void)
{
    int t, nrle = 0, npoly = 0;
    for (t = 0; t < 200; ++t) {
        int netw = 4 * (1 + mi_i(16)), neth = 4 * (1 + mi_i(16)), wp = netw / 4, hp = neth / 4, n = 1 + mi_i(5), j, q, v, px, py;
        mi_rand_obj obj[5];
        mask_obj mo[5];
        const double *xyp[5][3];
        float got[16 * 16], want[16 * 16];
        const char *why = "";
        mi_rs = h_hash(9000U + (uint32_t)t);
        memset(obj, 0, sizeof obj);
        for (j = 0; j < n; ++j) {
            mi_rand_obj *o = &obj[j];
            if (mi_i(7) == 0) {
                // an RLE object of any size
                int x, y;
                o->rle = 1;
                o->sw = 3 + mi_i(20);
                o->sh = 3 + mi_i(20);
                for (x = 0; x < o->sw; ++x) {
                    for (y = 0; y < o->sh; ++y) o->bytes[x * o->sh + y] = (uint8_t)(mi_u() < 0.4);
                }
                if (rle_encode(&o->r, o->bytes, (uint32_t)o->sh, (uint32_t)o->sw)) printf("  rle_encode failed\n");
                mo[j].npoly = 0; mo[j].xy = 0; mo[j].k = 0; mo[j].rle = &o->r;
                ++nrle;
            } else {
                o->npoly = 1 + mi_i(3);
                for (q = 0; q < o->npoly; ++q) {
                    o->k[q] = 3 + mi_i(6);
                    for (v = 0; v < o->k[q]; ++v) {
                        o->xy[q][2 * v] = -0.2 * netw + 1.4 * netw * mi_u();
                        o->xy[q][2 * v + 1] = -0.2 * neth + 1.4 * neth * mi_u();
                    }
                    xyp[j][q] = o->xy[q];
                    ++npoly;
                }
                mo[j].npoly = o->npoly; mo[j].xy = xyp[j]; mo[j].k = o->k; mo[j].rle = 0;
            }
        }
        // the oracle: object by object, in bytes
        memset(want, 0, sizeof want);
        for (j = 0; j < n; ++j) {
            mi_rand_obj *o = &obj[j];
            static uint8_t fg[16 * 16], tmp[16 * 16];
            memset(fg, 0, sizeof fg);
            if (o->rle) {
                for (py = 0; py < hp; ++py) {
                    for (px = 0; px < wp; ++px) {
                        int sx = ((2 * px + 1) * o->sw) / (2 * wp), sy = ((2 * py + 1) * o->sh) / (2 * hp);
                        fg[py * wp + px] = o->bytes[sx * o->sh + sy];
                    }
                }
            } else {
                for (q = 0; q < o->npoly; ++q) {
                    double sc[16];
                    rle_t r;
                    for (v = 0; v < 2 * o->k[q]; ++v) sc[v] = o->xy[q][v] / 4;
                    if (rle_from_poly(&r, sc, (size_t)o->k[q], (uint32_t)hp, (uint32_t)wp, &why)) {
                        printf("  rle_from_poly refused: %s\n", why);
                        continue;
                    }
                    memset(tmp, 0, sizeof tmp);
                    rle_decode(&r, tmp);
                    rle_free(&r);
                    for (py = 0; py < hp; ++py) {
                        for (px = 0; px < wp; ++px) fg[py * wp + px] |= tmp[px * hp + py];
                    }
                }
            }
            for (py = 0; py < hp * wp; ++py) {
                if (fg[py]) want[py] = (float)(j + 1);
            }
        }
        memset(got, 0, sizeof got);
        {
            int ok = mask_plane_build(got, netw, neth, mo, n, &why) == 0 && memcmp(got, want, (size_t)(wp * hp) * sizeof(float)) == 0;
            MI_CHECK(S_PLANE_RANDOM, ok, "list %d (%d x %d net, %d objects): the plane differs from the painted one (%s)", t, netw, neth, n, why ? why : "(null)");
        }
        for (j = 0; j < n; ++j) {
            if (obj[j].rle) rle_free(&obj[j].r);
        }
    }
    printf("  200 lists (%d polygons, %d RLE objects) equal the plane painted from rle_decode(rle_from_poly(polygon / 4))\n", npoly, nrle);
}

// ---------------------------------------------------------------- decode
// the mask of a detection on a w x h image, the detection a box of the whole image unless given
static void mi_decode(uint8_t *out, int w, int h, const float *proto, int nm, int hp, int wp, const float *coef, int netw, int neth)
{
    box bb;
    bb.x = w / 2.f; bb.y = h / 2.f; bb.w = (float)w; bb.h = (float)h;
    if (mask_decode(out, w, h, proto, nm, hp, wp, coef, bb, netw, neth) != 0) printf("  mask_decode refused\n");
}

// Statement 18. The image is 6 x 4 on a 12 x 12 net: 12 / 6 = 2 < 12 / 4 = 3, so new_w = 12, new_h = 4 * 12 / 6 = 8, pads 0 and 2. The sample point of the
// original pixel (u, v) is sx = ((u + .5) 12 / 6 + 0) / 4 - .5 = u / 2 - 1/4 and sy = ((v + .5) 8 / 4 + 2) / 4 - .5 = v / 2 + 1/4 (sx < 0 is 0). The plane is 3 x 3,
// NM 2: P1 = [[1, -2, 3], [-1, 2, -3], [2, 1, -1]], P2 = [[0, 1, 0], [1, 0, 1], [-1, 0, 2]], coefficients (1, 1): the logits L = [[1, -1, 3], [0, 2, -2], [1, 1, 1]].
// u gives x0 = 0, 0, 0, 1, 1, 2 with lx = 0, 1/4, 3/4, 1/4, 3/4, 1/4 (x1 = x0 + 1 clamped to 2: for u = 5 both are 2) and v gives y0 = 0, 0, 1, 1 with
// ly = 1/4, 3/4, 1/4, 3/4. For example (u, v) = (2, 0): row 0 at lx 3/4 is 1/4 * 1 + 3/4 * (-1) = -1/2, row 1 is 1/4 * 0 + 3/4 * 2 = 3/2, z = 3/4 * (-1/2) + 1/4 * 3/2 = 0
// exactly: background. The 24 logits z(v, u), rows v = 0 to 3:
//    3/4  1/2   0   1/4   5/4   7/4
//    1/4  1/2   1   3/4  -1/4  -3/4
//    1/4  5/8 11/8   1   -1/2  -5/4
//    3/4  7/8  9/8   1    1/2   1/4
static void mi_decode_hand(void)
{
    static const float proto[18] = {1, -2, 3, -1, 2, -3, 2, 1, -1, 0, 1, 0, 1, 0, 1, -1, 0, 2};
    static const float coef[2] = {1, 1};
    static const int want[4][6] = {{1, 1, 0, 1, 1, 1}, {1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 1, 1}};
    uint8_t out[24];
    int u, v, bad = 0;
    mi_decode(out, 6, 4, proto, 2, 3, 3, coef, 12, 12);
    for (v = 0; v < 4; ++v) {
        for (u = 0; u < 6; ++u) bad += out[u * 4 + v] != want[v][u];
    }
    MI_CHECK(S_DECODE, bad == 0, "the mask of the 6 x 4 image differs from the table in %d pixels (the pixel with logit exactly 0 must be background)", bad);
    if (bad) {
        for (v = 0; v < 4; ++v) {
            printf("    ");
            for (u = 0; u < 6; ++u) printf("%d ", out[u * 4 + v]);
            printf("\n");
        }
    }
    printf("  6 x 4 image on 12 x 12, 3 x 3 plane, NM 2: 24 logits worked out, the one equal to 0 is background\n");
}

// ---------------------------------------------------------------- letterbox
// The plane coordinate of the centre of original pixel c (axis 0: x, 1: y), by inverting correct_yolo_boxes: the function maps a position t (relative
// to the net) to an original pixel coordinate linearly, found from its values at t = 0 and t = 1. The plane coordinate is t * net / 4 - .5.
static double mi_plane_coord(int w, int h, int netw, int neth, int axis, double c)
{
    detection d[2];
    double f0, f1, t;
    memset(d, 0, sizeof d);
    d[0].bbox.x = d[0].bbox.y = 0.f;
    d[1].bbox.x = d[1].bbox.y = 1.f;
    d[0].bbox.w = d[0].bbox.h = d[1].bbox.w = d[1].bbox.h = 0.f;
    correct_yolo_boxes(d, 2, w, h, netw, neth, 0);
    f0 = axis == 0 ? d[0].bbox.x : d[0].bbox.y;
    f1 = axis == 0 ? d[1].bbox.x : d[1].bbox.y;
    t = (c - f0) / (f1 - f0);
    return t * (axis == 0 ? netw : neth) / MASK_STRIDE - 0.5;
}

static double mi_lerp(double a, double b, double t)
{
    return a + (b - a) * t;
}

// the logit of the lerp of lerps at the plane coordinate (sx, sy) of the plane L (indices clamped)
static double mi_bilinear(const double *L, int hp, int wp, double sx, double sy)
{
    int x0, y0;
    double fx, fy;
    double a, b;
    if (sx < 0) sx = 0;
    if (sy < 0) sy = 0;
    x0 = (int)floor(sx);
    y0 = (int)floor(sy);
    fx = sx - x0;
    fy = sy - y0;
#define MI_L(y, x) L[(((y) > hp - 1 ? hp - 1 : (y))) * wp + (((x) > wp - 1 ? wp - 1 : (x)))]
    a = mi_lerp(MI_L(y0, x0), MI_L(y0, x0 + 1), fx);
    b = mi_lerp(MI_L(y0 + 1, x0), MI_L(y0 + 1, x0 + 1), fx);
#undef MI_L
    return mi_lerp(a, b, fy);
}

static void mi_letterbox(void)
{
    static const int sizes[4][2] = {{4, 10}, {10, 4}, {8, 8}, {7, 2}};
    static const char *name[4] = {"tall 4 x 10", "wide 10 x 4", "square 8 x 8", "odd pad 7 x 2"};
    int k;
    for (k = 0; k < 4; ++k) {
        int w = sizes[k][0], h = sizes[k][1], t, bad = 0, compared = 0, total = 0;
        for (t = 0; t < 12; ++t) {
            float proto[2 * 9], coef[2];
            double L[9];
            static uint8_t out[10 * 10];
            int u, v, p;
            mi_rs = h_hash(5000U + (uint32_t)(k * 100 + t));
            for (p = 0; p < 18; ++p) proto[p] = (float)(mi_u() * 4 - 2);
            coef[0] = (float)(mi_u() * 2 - 1);
            coef[1] = (float)(mi_u() * 2 - 1);
            for (p = 0; p < 9; ++p) L[p] = (double)coef[0] * proto[p] + (double)coef[1] * proto[9 + p];
            mi_decode(out, w, h, proto, 2, 3, 3, coef, 12, 12);
            for (v = 0; v < h; ++v) {
                for (u = 0; u < w; ++u) {
                    double sx = mi_plane_coord(w, h, 12, 12, 0, u + 0.5), sy = mi_plane_coord(w, h, 12, 12, 1, v + 0.5);
                    double z = mi_bilinear(L, 3, 3, sx, sy);
                    ++total;
                    if (fabs(z) < 1e-4) continue;   // the oracle works in float where correct_yolo_boxes does
                    ++compared;
                    bad += out[u * h + v] != (z > 0);
                }
            }
        }
        MI_CHECK(S_LETTERBOX, bad == 0 && compared * 10 >= total * 9, "%s: %d of %d compared pixels differ from the oracle (%d of %d pixels compared)", name[k], bad, compared, compared, total);
    }
    // the integer sizes and the pads: the box mapping and the mask mapping agree on where the image sits
    {
        // 7 x 2 on 12 x 12: new_h = 24 / 7 = 3, pady = 4.5: the first row of the image is centred on the plane coordinate ((0.5 * 3 / 2 + 4.5) / 4 - .5) = 0.5625 - 0.5 -> 0.0625
        double sy = mi_plane_coord(7, 2, 12, 12, 1, 0.5);
        MI_CHECK(S_LETTERBOX, fabs(sy - ((0.5 * 3 / 2 + 4.5) / 4 - 0.5)) < 1e-5, "the oracle's mapping of the odd-pad case is %.6f, expected %.6f", sy, (0.5 * 3 / 2 + 4.5) / 4 - 0.5);
    }
    printf("  tall, wide, square and odd-pad (7 x 2: new_h 3, pad 4.5) images against the inverse of correct_yolo_boxes: 12 random mask sets each\n");
}

// ---------------------------------------------------------------- crop
// every pixel of a 8 x 8 image on an 8 x 8 net is foreground (one prototype plane of 1, coefficient 1); the box cuts it
static void mi_crop_case(const char *what, double x1, double x2, double y1, double y2, const char *cols, const char *rows)
{
    static const float proto[4] = {1, 1, 1, 1}, coef[1] = {1};
    uint8_t out[64];
    box bb;
    int u, v, bad = 0;
    bb.x = (float)((x1 + x2) / 2); bb.w = (float)(x2 - x1); bb.y = (float)((y1 + y2) / 2); bb.h = (float)(y2 - y1);
    if (mask_decode(out, 8, 8, proto, 1, 2, 2, coef, bb, 8, 8) != 0) printf("  mask_decode refused\n");
    for (u = 0; u < 8; ++u) {
        for (v = 0; v < 8; ++v) {
            int want = strchr(cols, '0' + u) != 0 && strchr(rows, '0' + v) != 0;
            bad += out[u * 8 + v] != want;
        }
    }
    MI_CHECK(S_CROP, bad == 0, "%s: box x [%g, %g) y [%g, %g): %d pixels differ from columns {%s} rows {%s}", what, x1, x2, y1, y2, bad, cols, rows);
}

static void mi_crop_section(void)
{
    // edges on pixel centres: the lower edge is in, the upper one is out
    mi_crop_case("edges on centres", 2.5, 5.5, 1.5, 4.5, "234", "123");
    mi_crop_case("one pixel, centre on the lower edge", 2.5, 3.5, 3.5, 4.5, "2", "3");
    mi_crop_case("a box of the whole image", 0, 8, 0, 8, "01234567", "01234567");
    // a box wholly outside the image: an empty mask whose counts are [h * w]
    {
        static const float proto[4] = {1, 1, 1, 1}, coef[1] = {1};
        uint8_t out[64];
        rle_t r;
        box bb;
        int ok;
        bb.x = bb.y = -10.f; bb.w = bb.h = 2.f;
        ok = mask_decode(out, 8, 8, proto, 1, 2, 2, coef, bb, 8, 8) == 0 && rle_encode(&r, out, 8, 8) == 0 && r.m == 1 && r.cnts[0] == 64;
        MI_CHECK(S_CROP, ok, "a box wholly outside the image does not give the counts [64]");
        if (ok) rle_free(&r);
    }
    mi_crop_case("partly outside, cut at the edge", -3, 3, 6, 11, "012", "67");
    // a box smaller than a pixel: with no centre inside, empty; with one, that pixel alone
    mi_crop_case("under a pixel, no centre", 3.1, 3.4, 3.1, 3.4, "", "");
    mi_crop_case("under a pixel, a centre", 3.4, 3.6, 3.4, 3.6, "3", "3");
    {
        static const float proto[4] = {1, 1, 1, 1}, coef[1] = {1};
        uint8_t out[64];
        box bb;
        int k, any = 0;
        mi_setf(&bb.x, 0);
        bb.y = 4.f; bb.w = 2.f; bb.h = 2.f;
        MI_CHECK(S_CROP, mask_decode(out, 8, 8, proto, 1, 2, 2, coef, bb, 8, 8) == 0, "a box with a NaN centre is refused");
        for (k = 0; k < 64; ++k) any |= out[k];
        MI_CHECK(S_CROP, !any, "a box with a NaN centre has foreground pixels");
    }
    printf("  half-open centre rule: [lower, upper), a box outside gives [64], partly outside is cut, under a pixel\n");
}

// ---------------------------------------------------------------- nonfinite
// NM 1, a 3 x 3 plane on a 12 x 12 net (the image is 12 x 12: sx = (u + .5) / 4 - .5); every logit is the prototype value. A pixel is foreground only when all
// four logits it interpolates are finite and the value is above 0
static void mi_nonfinite(void)
{
    static uint8_t out[144];
    float proto[9], coef[1];
    int u, v, p, k, bad;
    // a prototype of 1 everywhere except one entry
    for (k = 0; k < 4; ++k) {
        for (p = 0; p < 9; ++p) proto[p] = 1.f;
        if (k == 3) proto[4] = 3e38f;
        else mi_setf(&proto[4], k == 0 ? 0 : (k == 1 ? 1 : -1));   // the centre entry (y 1, x 1)
        coef[0] = 1.f;
        mi_decode(out, 12, 12, proto, 1, 3, 3, coef, 12, 12);
        bad = 0;
        for (v = 0; v < 12; ++v) {
            for (u = 0; u < 12; ++u) {
                double sx = (u + 0.5) / 4 - 0.5, sy = (v + 0.5) / 4 - 0.5;
                int x0, y0, touches, want;
                if (sx < 0) sx = 0;
                if (sy < 0) sy = 0;
                x0 = (int)floor(sx);
                y0 = (int)floor(sy);
                // the stencil is x0, x0 + 1 and y0, y0 + 1, clamped to 2; it holds the entry (1, 1) when x0 in {0, 1} and y0 in {0, 1}
                touches = (x0 == 0 || x0 == 1) && (y0 == 0 || y0 == 1);
                want = k == 3 ? 1 : !touches;   // 3e38 * 1 is finite and positive: foreground
                bad += out[u * 12 + v] != want;
            }
        }
        MI_CHECK(S_NONFINITE, bad == 0, "%s at the centre entry of the prototype: %d pixels differ (a logit that is not finite must give no foreground pixel)", k == 0 ? "NaN" : (k == 1 ? "+inf" : (k == 2 ? "-inf" : "3e38")), bad);
    }
    // a non-finite coefficient: no pixel at all
    for (k = 0; k < 3; ++k) {
        int any = 0;
        for (p = 0; p < 9; ++p) proto[p] = 1.f;
        mi_setf(&coef[0], k == 0 ? 0 : (k == 1 ? 1 : -1));
        mi_decode(out, 12, 12, proto, 1, 3, 3, coef, 12, 12);
        for (p = 0; p < 144; ++p) any |= out[p];
        MI_CHECK(S_NONFINITE, !any, "a %s coefficient gives foreground pixels", k == 0 ? "NaN" : (k == 1 ? "+inf" : "-inf"));
    }
    // huge finite values: logits of +-1e60 are finite doubles, the sign of the interpolated value decides
    {
        double L[9];
        int compared = 0;
        bad = 0;
        for (p = 0; p < 9; ++p) {
            proto[p] = (p % 3) == 1 ? -3e38f : 3e38f;
            L[p] = 3e38 * proto[p];
        }
        coef[0] = 3e38f;
        mi_decode(out, 12, 12, proto, 1, 3, 3, coef, 12, 12);
        for (v = 0; v < 12; ++v) {
            for (u = 0; u < 12; ++u) {
                double z = mi_bilinear(L, 3, 3, (u + 0.5) / 4 - 0.5, (v + 0.5) / 4 - 0.5);
                if (fabs(z) < 1e45) continue;   // a value near 0 relative to the logits
                ++compared;
                bad += out[u * 12 + v] != (z > 0);
            }
        }
        MI_CHECK(S_NONFINITE, bad == 0 && compared > 100, "huge finite logits: %d of %d compared pixels differ from the sign of the interpolated value", bad, compared);
    }
    printf("  NaN, +-inf: no foreground pixel from the logit (nor from a coefficient); a finite 3e38 gives its sign\n");
}

// ---------------------------------------------------------------- rle
static void mi_rle_section(void)
{
    // a random mask: the string, rle_from_string and rle_decode round trip
    {
        static const float proto[9] = {1, -2, 3, -1, 2, -3, 2, 1, -1};
        static const float coef[1] = {1};
        uint8_t m[144], back[144];
        rle_t r, r2;
        char *s;
        size_t off;
        const char *why;
        mi_decode(m, 12, 12, proto, 1, 3, 3, coef, 12, 12);
        MI_CHECK(S_RLE, rle_encode(&r, m, 12, 12) == 0, "rle_encode failed");
        s = rle_to_string(r.cnts, r.m);
        MI_CHECK(S_RLE, s && rle_from_string(&r2, s, strlen(s), 12, 12, &off, &why) == 0 && r2.m == r.m && memcmp(r2.cnts, r.cnts, r.m * sizeof(uint32_t)) == 0, "the counts string does not read back");
        MI_CHECK(S_RLE, s && rle_decode(&r2, back) == 0 && memcmp(back, m, 144) == 0, "rle_decode of the string does not give the mask back");
        rle_free(&r2);
        free(s);
        rle_free(&r);
    }
    // the JSON escape: the counts [44] of an all-zero 4 x 11 mask are "\1" (byte 92 is a backslash); a mask whose counts hold byte 92 is also found by search
    {
        uint8_t m[44];
        rle_t r;
        char *s, *e, json[256];
        map_dets *d = 0;
        char err[256];
        uint32_t h = 0, w = 0;
        size_t mm = 0;
        const uint32_t *runs = 0;
        double bb[4], area;
        int found = 0, trial;
        memset(m, 0, sizeof m);
        MI_CHECK(S_RLE, rle_encode(&r, m, 4, 11) == 0, "rle_encode of the all-zero mask failed");
        s = rle_to_string(r.cnts, r.m);
        MI_CHECK(S_RLE, s && strchr(s, '\\') != 0, "the counts of an all-zero 4 x 11 mask hold no backslash: '%s'", s ? s : "(null)");
        e = mask_counts_escape(s);
        MI_CHECK(S_RLE, e && strlen(e) == strlen(s) + 1 && strstr(e, "\\\\") != 0, "mask_counts_escape: '%s' from '%s'", e ? e : "(null)", s);
        snprintf(json, sizeof json, "[{\"image_id\":1, \"category_id\":1, \"bbox\":[0, 0, 1, 1], \"segmentation\":{\"size\":[4, 11], \"counts\":\"%s\"}, \"score\":0.5}]", e);
        MI_CHECK(S_RLE, map_dets_parse_ex("escape", json, strlen(json), MAP_SEGM, &d, err, sizeof err) == 0, "the escaped counts are not read: %s", err);
        if (d) {
            MI_CHECK(S_RLE, map_dets_mask(d, 0, &h, &w, &mm, &runs, bb, &area) == 0 && h == 4 && w == 11 && mm == r.m && memcmp(runs, r.cnts, r.m * sizeof(uint32_t)) == 0,
                     "the escaped counts read back as h %u w %u m %zu, not [44]", h, w, mm);
            map_dets_free(d);
        }
        // a string with no backslash is returned unchanged
        {
            char *plain = mask_counts_escape("0123abc");
            MI_CHECK(S_RLE, plain && strcmp(plain, "0123abc") == 0, "a string with no backslash was changed: '%s'", plain ? plain : "(null)");
            free(plain);
        }
        free(e);
        free(s);
        rle_free(&r);
        // a search: random masks until the counts string holds a backslash, then the same round trip
        for (trial = 0; trial < 400 && !found; ++trial) {
            uint8_t rm[12 * 12];
            int p;
            rle_t rr;
            char *ss, *ee;
            mi_rs = h_hash(777U + (uint32_t)trial);
            for (p = 0; p < 144; ++p) rm[p] = (uint8_t)(mi_u() < 0.07);
            if (rle_encode(&rr, rm, 12, 12)) continue;
            ss = rle_to_string(rr.cnts, rr.m);
            if (ss && strchr(ss, '\\')) {
                int dups = 0;
                found = 1;
                ee = mask_counts_escape(ss);
                for (p = 0; ss[p]; ++p) dups += ss[p] == '\\';
                MI_CHECK(S_RLE, ee && strlen(ee) == strlen(ss) + (size_t)dups, "a random mask with %d backslashes: escaped length %zu, expected %zu", dups, ee ? strlen(ee) : 0, strlen(ss) + dups);
                free(ee);
            }
            free(ss);
            rle_free(&rr);
        }
        MI_CHECK(S_RLE, found, "no random mask had a backslash in its counts (400 tried)");
    }
    printf("  the string equals rle_to_string(rle_encode(mask)), reads back; the escaped backslash is read by map_dets_parse_ex as the original counts\n");
}

// ---------------------------------------------------------------- nets for det_mask, order, gpu
// layers: 0 F (identity of all channels), 1 prototype source (NM channels, stride 4), 2 [proto], 3 route, 4 head convolution, 5 [detect];
// NM 0: a box-only net, 0 convolution, 1 [detect]
typedef struct {
    int wpx, hpx, W, H, C, NM;
} mi_spec;

static int mi_stride(int px, int grid)
{
    return grid > 1 ? (px - 1) / (grid - 1) : px;
}

static void mi_select(layer *cv, int count)
{
    int f;
    memset(cv->weights, 0, (size_t)cv->nweights * sizeof(float));
    memset(cv->biases, 0, (size_t)cv->n * sizeof(float));
    for (f = 0; f < count; ++f) cv->weights[(size_t)f * cv->c + (size_t)f] = 1.0f;
}

// a selection that starts at input channel `from`
static void mi_select_from(layer *cv, int from, int count)
{
    int f;
    memset(cv->weights, 0, (size_t)cv->nweights * sizeof(float));
    memset(cv->biases, 0, (size_t)cv->n * sizeof(float));
    for (f = 0; f < count; ++f) cv->weights[(size_t)f * cv->c + (size_t)(from + f)] = 1.0f;
}

static void mi_cfg_text(char *buf, size_t n, const mi_spec *s)
{
    int per = 4 + s->C + s->NM, ch = s->NM + per;
    if (s->NM == 0) {
        snprintf(buf, n,
                 "[net]\nbatch=1\nheight=%d\nwidth=%d\nchannels=%d\n\n[convolutional]\nfilters=%d\nsize=1\nstride_w=%d\nstride_h=%d\npad=0\nactivation=linear\n\n[detect]\nclasses=%d\nmax=1\n",
                 s->hpx, s->wpx, 4 + s->C, 4 + s->C, mi_stride(s->wpx, s->W), mi_stride(s->hpx, s->H), s->C);
        return;
    }
    snprintf(buf, n,
             "[net]\nbatch=1\nheight=%d\nwidth=%d\nchannels=%d\n\n[convolutional]\nfilters=%d\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=%d\nsize=1\nstride=4\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
             "[convolutional]\nfilters=%d\nsize=1\nstride_w=%d\nstride_h=%d\npad=0\nactivation=linear\n\n[detect]\nclasses=%d\nmax=1\nmask=%d\nproto=2\ntruth_block=0\n",
             s->hpx, s->wpx, ch, ch, s->NM, per, mi_stride(s->wpx, s->W), mi_stride(s->hpx, s->H), s->C, s->NM);
}

static void mi_write(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    if (!f) {
        printf("  cannot write %s\n", path);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

static network *mi_parse(const char *path, int gpu)
{
    network *net;
    int saved_out, saved_err, nul;
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    fflush(stdout);
    fflush(stderr);
    saved_out = dup(1);
    saved_err = dup(2);
    nul = open("/dev/null", O_WRONLY);
    dup2(nul, 1);
    dup2(nul, 2);
    close(nul);
    net = parse_network_cfg((char *)path);
    fflush(stdout);
    fflush(stderr);
    dup2(saved_out, 1);
    dup2(saved_err, 2);
    close(saved_out);
    close(saved_err);
    gpu_index = gpu;
    *net->seen = 0;
    return net;
}

static network *mi_open(const mi_spec *s, int gpu)
{
    char text[2048];
    network *net;
    mi_cfg_text(text, sizeof text, s);
    mi_write("obj/maskinf.cfg", text);
    net = mi_parse("obj/maskinf.cfg", -1);
    if (s->NM > 0) {
        int per = 4 + s->C + s->NM;
        mi_select(&net->layers[0], s->NM + per);
        mi_select(&net->layers[1], s->NM);
        mi_select_from(&net->layers[4], s->NM, per);
    } else {
        mi_select(&net->layers[0], 4 + s->C);
    }
    if (gpu < 0) return net;
    h_save(net, "obj/maskinf.w");
    free_network(net);
    net = mi_parse("obj/maskinf.cfg", gpu);
    h_load_weights(net, "obj/maskinf.w");
    remove("obj/maskinf.w");
    return net;
}

// one image: proto (NM * pp), raw ((4 + C) * cells), coef (NM * cells)
static void mi_feed(network *net, const mi_spec *s, const float *proto, const float *raw, const float *coef)
{
    int ch = s->NM + 4 + s->C + s->NM, cells = s->W * s->H, sw = mi_stride(s->wpx, s->W), sh = mi_stride(s->hpx, s->H), k, i, j, py, px, c;
    int wp = s->wpx / 4, hp = s->hpx / 4;
    memset(net->input, 0, (size_t)net->inputs * sizeof(float));
    if (s->NM == 0) {
        for (c = 0; c < 4 + s->C; ++c) {
            for (j = 0; j < s->H; ++j) {
                for (i = 0; i < s->W; ++i) net->input[((size_t)c * s->hpx + (size_t)j * sh) * s->wpx + (size_t)i * sw] = raw[c * cells + j * s->W + i];
            }
        }
        return;
    }
    for (k = 0; k < s->NM; ++k) {
        for (py = 0; py < hp; ++py) {
            for (px = 0; px < wp; ++px) net->input[((size_t)k * s->hpx + (size_t)4 * py) * s->wpx + (size_t)4 * px] = proto[k * wp * hp + py * wp + px];
        }
    }
    for (c = 0; c < 4 + s->C + s->NM; ++c) {
        for (j = 0; j < s->H; ++j) {
            for (i = 0; i < s->W; ++i) {
                float v = c < 4 + s->C ? raw[c * cells + j * s->W + i] : coef[(c - 4 - s->C) * cells + j * s->W + i];
                net->input[((size_t)(s->NM + c) * s->hpx + (size_t)j * sh) * s->wpx + (size_t)i * sw] = v;
            }
        }
    }
    (void)ch;
}

static void mi_predict(network *net)
{
    net->truth = 0;
    net->train = 0;
    forward_network(net);
}

// ---------------------------------------------------------------- det_mask
static void mi_det_mask(void)
{
    mi_spec s = {16, 16, 4, 4, 2, 3};
    network *net = mi_open(&s, -1);
    float proto[3 * 16], raw[6 * 16], coef[3 * 16];
    int p, c, k, n = 0, i;
    detection *dets;
    static const int cells_on[3] = {2, 7, 9};
    for (p = 0; p < 3 * 16; ++p) {
        proto[p] = (float)(p % 5) - 2.f;
        coef[p] = (float)(p + 1) / 8.f;   // plane k, cell c holds (16 k + c + 1) / 8
    }
    for (c = 0; c < 6; ++c) {
        for (p = 0; p < 16; ++p) raw[c * 16 + p] = c >= 4 ? -6.f : 0.f;
    }
    for (k = 0; k < 3; ++k) raw[4 * 16 + cells_on[k]] = 3.f;
    raw[5 * 16 + 7] = 2.f;   // cell 7 has a second class
    mi_feed(net, &s, proto, raw, coef);
    mi_predict(net);
    MI_CHECK(S_DET_MASK, net->layers[5].coords == 7 && net->layers[5].mask_n == 3, "the head has coords %d, mask_n %d, expected 7 and 3", net->layers[5].coords, net->layers[5].mask_n);
    dets = get_network_boxes(net, 16, 16, 0.3f, 0.5f, 0, 0, &n);
    MI_CHECK(S_DET_MASK, n == 3, "%d detections, expected 3", n);
    for (i = 0; i < n && i < 3; ++i) {
        int bad = 0;
        MI_CHECK(S_DET_MASK, dets[i].mask != 0, "detection %d has no mask", i);
        if (!dets[i].mask) continue;
        for (k = 0; k < 3; ++k) bad += fabs((double)dets[i].mask[k] - (16 * k + cells_on[i] + 1) / 8.0) > 1e-6;
        MI_CHECK(S_DET_MASK, bad == 0, "detection %d (cell %d): the mask is %g %g %g, expected the coefficient planes at the cell: %g %g %g", i, cells_on[i], dets[i].mask[0], dets[i].mask[1], dets[i].mask[2],
                 (cells_on[i] + 1) / 8.0, (16 + cells_on[i] + 1) / 8.0, (32 + cells_on[i] + 1) / 8.0);
    }
    free_detections(dets, n);
    free_network(net);
    // a box-only net: no mask
    {
        mi_spec b = {16, 16, 4, 4, 2, 0};
        network *bn = mi_open(&b, -1);
        float braw[6 * 16];
        for (c = 0; c < 6; ++c) {
            for (p = 0; p < 16; ++p) braw[c * 16 + p] = c >= 4 ? 3.f : 0.f;
        }
        mi_feed(bn, &b, 0, braw, 0);
        mi_predict(bn);
        dets = get_network_boxes(bn, 16, 16, 0.3f, 0.5f, 0, 0, &n);
        MI_CHECK(S_DET_MASK, n == 16 && bn->layers[1].coords == 0, "the box-only net: %d detections (16 expected), coords %d", n, bn->layers[1].coords);
        for (i = 0; i < n; ++i) MI_CHECK(S_DET_MASK, dets[i].mask == 0, "detection %d of a box-only net has a mask", i);
        free_detections(dets, n);
        free_network(bn);
    }
    printf("  3 detections of a net with NM 3 carry the coefficient planes of their cells; a box-only net gives NULL; coords 7\n");
}

// ---------------------------------------------------------------- order
static long mi_maxrss_bytes(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (long)ru.ru_maxrss;
#else
    return (long)ru.ru_maxrss * 1024L;
#endif
}

// the expected string of detection i: the mask decoded by mask_decode from the prototype output of the net, then rle_encode and rle_to_string
static char *mi_expect(network *net, const mi_spec *s, const detection *d, int w, int h)
{
    layer *proto = &net->layers[2];
    uint8_t *m = malloc((size_t)w * h);
    rle_t r;
    char *str = 0;
#ifdef GPU
    if (net->gpu_index >= 0) cuda_pull_array(proto->output_gpu, proto->output, proto->outputs);
#endif
    if (mask_decode(m, w, h, proto->output, s->NM, proto->h, proto->w, d->mask, d->bbox, net->w, net->h) == 0 && rle_encode(&r, m, (uint32_t)h, (uint32_t)w) == 0) {
        str = rle_to_string(r.cnts, r.m);
        rle_free(&r);
    }
    free(m);
    return str;
}

static void mi_order_values(const mi_spec *s, float *proto, float *raw, float *coef, uint32_t seed)
{
    int p, cells = s->W * s->H, pp = (s->wpx / 4) * (s->hpx / 4);
    mi_rs = h_hash(seed);
    for (p = 0; p < s->NM * pp; ++p) proto[p] = (float)(mi_u() * 4 - 2);
    for (p = 0; p < s->NM * cells; ++p) coef[p] = (float)(mi_u() * 2 - 1);
    for (p = 0; p < (4 + s->C) * cells; ++p) raw[p] = 0.f;
}

static void mi_order(int gpu, int sec)
{
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    // (a) NMS: cells 0 and 1 predict the same box (tx = +20 moves cell 0 to the centre of cell 1), scores .95 and .9: the second is suppressed
    {
        mi_spec s = {16, 16, 4, 4, 2, 3};
        network *net = mi_open(&s, gpu);
        float proto[3 * 16], raw[6 * 16], coef[3 * 16];
        detection *dets;
        int n = 0, i, cnt, want_n = 0, bad = 0;
        unsigned char want[8];
        char *counts[8];
        mi_order_values(&s, proto, raw, coef, 4242U);
        raw[0 * 16 + 0] = 20.f;                // tx of cell 0
        raw[4 * 16 + 0] = 3.f;                 // score .95
        raw[4 * 16 + 1] = 2.2f;                // score .90
        raw[4 * 16 + 5] = 1.f;                 // a third, elsewhere: .73
        for (i = 0; i < 16; ++i) {
            if (i != 0 && i != 1 && i != 5) raw[4 * 16 + i] = -6.f;
            raw[5 * 16 + i] = -6.f;
        }
        mi_feed(net, &s, proto, raw, coef);
        mi_predict(net);
        dets = get_network_boxes(net, 24, 18, 0.3f, 0.5f, 0, 0, &n);
        do_nms_sort(dets, n, 2, 0.45f);
        MI_CHECK(sec, n == 3 && n <= 8, "%s: %d detections before NMS, expected 3", tag, n);
        for (i = 0; i < n && i < 8; ++i) {
            want[i] = (unsigned char)(dets[i].prob[0] != 0 || dets[i].prob[1] != 0);
            want_n += want[i];
            counts[i] = (char *)0x1;   // detect_masks must set every entry
        }
        MI_CHECK(sec, want[0] == 1 && want[1] == 0 && want[2] == 1, "%s: after NMS the detections of cells 0, 1, 5 are %d %d %d, expected 1 0 1", tag, want[0], want[1], want[2]);
        cnt = detect_masks(net, dets, n, 24, 18, want, counts);
        MI_CHECK(sec, cnt == want_n && cnt == 2, "%s: detect_masks returned %d, expected %d", tag, cnt, want_n);
        for (i = 0; i < n; ++i) {
            char *e = want[i] ? mi_expect(net, &s, &dets[i], 24, 18) : 0;
            if (want[i]) bad += !(counts[i] && e && strcmp(counts[i], e) == 0);
            else bad += counts[i] != 0;
            free(e);
            if (counts[i] && counts[i] != (char *)0x1) free(counts[i]);
        }
        MI_CHECK(sec, bad == 0, "%s: %d strings differ from rle_to_string(rle_encode(mask_decode(...))) or a suppressed detection got a mask", tag, bad);
        // the same call with no detection wanted
        memset(want, 0, sizeof want);
        cnt = detect_masks(net, dets, n, 24, 18, want, counts);
        MI_CHECK(sec, cnt == 0 && counts[0] == 0 && counts[1] == 0 && counts[2] == 0, "%s: with nothing wanted detect_masks returned %d and set a string", tag, cnt);
        free_detections(dets, n);
        free_network(net);
    }
    // a net without masks: -1
    {
        mi_spec b = {16, 16, 4, 4, 2, 0};
        network *bn = mi_open(&b, gpu);
        float braw[6 * 16];
        detection *dets;
        unsigned char want[16];
        char *counts[16];
        int n = 0, p, c;
        for (c = 0; c < 6; ++c) {
            for (p = 0; p < 16; ++p) braw[c * 16 + p] = c >= 4 ? 3.f : 0.f;
        }
        mi_feed(bn, &b, 0, braw, 0);
        mi_predict(bn);
        dets = get_network_boxes(bn, 16, 16, 0.3f, 0.5f, 0, 0, &n);
        memset(want, 1, sizeof want);
        MI_CHECK(sec, n == 16 && detect_masks(bn, dets, n, 16, 16, want, counts) == -1, "%s: detect_masks on a net without masks is not -1", tag);
        free_detections(dets, n);
        free_network(bn);
    }
    if (gpu >= 0) return;
    // (b) one mask at a time: 100 detections on a 3000 x 3000 image. A mask is 9 MB; decoding the 100 at once needs 900 MB.
    {
        mi_spec s = {40, 40, 10, 10, 2, 3};
        network *net = mi_open(&s, -1);
        float *proto = malloc(sizeof(float) * 3 * 100), *raw = calloc((size_t)6 * 100, sizeof(float)), *coef = malloc(sizeof(float) * 3 * 100);
        detection *dets;
        unsigned char *want;
        char **counts;
        int n = 0, i, got, bad = 0;
        long before, after, mask_bytes = 3000L * 3000L;
        mi_order_values(&s, proto, raw, coef, 999U);
        for (i = 0; i < 100; ++i) raw[4 * 100 + i] = 3.f;   // every cell: class 0 at .95, boxes of one cell tile the image, no NMS overlap
        for (i = 0; i < 100; ++i) raw[5 * 100 + i] = -6.f;
        mi_feed(net, &s, proto, raw, coef);
        mi_predict(net);
        dets = get_network_boxes(net, 3000, 3000, 0.3f, 0.5f, 0, 0, &n);
        do_nms_sort(dets, n, 2, 0.45f);
        want = malloc((size_t)n);
        counts = calloc((size_t)n, sizeof(char *));
        for (i = 0; i < n; ++i) want[i] = (unsigned char)(dets[i].prob[0] != 0);
        before = mi_maxrss_bytes();
        got = detect_masks(net, dets, n, 3000, 3000, want, counts);
        after = mi_maxrss_bytes();
        for (i = 0; i < n; ++i) bad += want[i] != (counts[i] != 0);
        MI_CHECK(sec, n == 100 && got == 100 && bad == 0, "100 detections: %d, masks %d, %d missing", n, got, bad);
        MI_CHECK(sec, after - before < 5 * mask_bytes, "the peak resident set grew by %ld bytes over 100 masks of %ld bytes, the bound is 5 masks", after - before, mask_bytes);
        printf("  100 detections on 3000 x 3000: the peak resident set grew by %.1f MB (a mask is %.1f MB; all at once would be 900 MB)\n", (after - before) / 1e6, mask_bytes / 1e6);
        for (i = 0; i < n; ++i) free(counts[i]);
        free(counts);
        free(want);
        free_detections(dets, n);
        free_network(net);
        free(proto);
        free(raw);
        free(coef);
    }
}

#ifdef GPU
// the GPU net's strings equal the CPU net's, bit for bit
static void mi_gpu_section(void)
{
    mi_spec s = {32, 32, 8, 8, 2, 4};
    network *cpu = mi_open(&s, -1), *gpu = mi_open(&s, 0);
    float proto[4 * 64], raw[6 * 64], coef[4 * 64];
    detection *dc, *dg;
    int nc = 0, ng = 0, i, bad = 0;
    unsigned char *wc, *wg;
    char **sc, **sg;
    mi_order_values(&s, proto, raw, coef, 31337U);
    for (i = 0; i < 64; ++i) {
        raw[4 * 64 + i] = (i % 3 == 0) ? 2.f : -4.f;
        raw[5 * 64 + i] = (i % 5 == 0) ? 1.5f : -4.f;
        raw[2 * 64 + i] = (float)((i % 7) - 3) * 0.2f;
        raw[3 * 64 + i] = (float)((i % 4) - 2) * 0.2f;
    }
    mi_feed(cpu, &s, proto, raw, coef);
    mi_predict(cpu);
    mi_feed(gpu, &s, proto, raw, coef);
    mi_predict(gpu);
    dc = get_network_boxes(cpu, 50, 37, 0.3f, 0.5f, 0, 0, &nc);
    dg = get_network_boxes(gpu, 50, 37, 0.3f, 0.5f, 0, 0, &ng);
    do_nms_sort(dc, nc, 2, 0.45f);
    do_nms_sort(dg, ng, 2, 0.45f);
    MI_CHECK(S_GPU, nc == ng && nc > 10, "the CPU net has %d detections, the GPU net %d", nc, ng);
    wc = calloc((size_t)nc, 1);
    wg = calloc((size_t)ng, 1);
    sc = calloc((size_t)nc, sizeof(char *));
    sg = calloc((size_t)ng, sizeof(char *));
    for (i = 0; i < nc; ++i) wc[i] = (unsigned char)(dc[i].prob[0] != 0 || dc[i].prob[1] != 0);
    for (i = 0; i < ng; ++i) wg[i] = (unsigned char)(dg[i].prob[0] != 0 || dg[i].prob[1] != 0);
    MI_CHECK(S_GPU, detect_masks(cpu, dc, nc, 50, 37, wc, sc) > 0 && detect_masks(gpu, dg, ng, 50, 37, wg, sg) > 0, "detect_masks returned nothing");
    for (i = 0; i < nc && i < ng; ++i) bad += !(sc[i] && sg[i] && strcmp(sc[i], sg[i]) == 0) && (sc[i] || sg[i]);
    MI_CHECK(S_GPU, bad == 0, "%d of %d mask strings of the GPU net differ from the CPU net's", bad, nc);
    printf("  gpu: %d detections, the %d mask strings equal the CPU net's\n", nc, nc);
    for (i = 0; i < nc; ++i) free(sc[i]);
    for (i = 0; i < ng; ++i) free(sg[i]);
    free(sc);
    free(sg);
    free(wc);
    free(wg);
    free_detections(dc, nc);
    free_detections(dg, ng);
    free_network(cpu);
    free_network(gpu);
}
#endif

int main(void)
{
    int i, fails = 0, total = 0;
    printf("plane\n");
    mi_plane_section();
    printf("plane_random\n");
    mi_plane_random();
    printf("decode_hand\n");
    mi_decode_hand();
    printf("letterbox\n");
    mi_letterbox();
    printf("crop\n");
    mi_crop_section();
    printf("nonfinite\n");
    mi_nonfinite();
    printf("rle\n");
    mi_rle_section();
    printf("det_mask\n");
    mi_det_mask();
    printf("order\n");
    mi_order(-1, S_ORDER);
    printf("gpu\n");
#ifdef GPU
    mi_order(0, S_GPU);
    mi_gpu_section();
#else
    printf("  SKIP: built without GPU\n");
#endif
    remove("obj/maskinf.cfg");
    for (i = 0; i < S_N; ++i) {
        fails += mi_fails[i];
        total += mi_checks[i];
    }
    if (fails) {
        printf("maskinf: FAIL (%d of %d checks)\n", fails, total);
        for (i = 0; i < S_N; ++i) printf("  %-13s %5d checks, %d failed\n", mi_secname[i], mi_checks[i], mi_fails[i]);
        return 1;
    }
    printf("maskinf: PASS (");
    for (i = 0; i < S_N; ++i) printf("%s%s %d", i ? ", " : "", mi_secname[i], mi_checks[i]);
    printf(" checks)\n");
    return 0;
}
