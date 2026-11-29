// CIoU: box_ciou (value) and dciou (gradient with respect to the first box,
// alpha frozen), checked against a double-precision oracle written from the
// definition and against central finite differences of that oracle.
//
//   CIoU = IoU - rho^2 / c^2 - alpha v
//   IoU  = I / (U + eps)          I the intersection (0 unless both overlaps are
//                                  positive), U = area a + area b - I
//   rho  = distance of the two centres, c = diagonal of the box enclosing both
//   v    = 4 / pi^2 (atan(wb / hb) - atan(wa / ha))^2
//   alpha = v / (1 - IoU + v + eps),   eps = 1e-9 in the three denominators
//
//   hand        four values worked out below
//   value       400 pairs against the oracle, and box_ciou(a, b) = box_ciou(b, a)
//   grad        dciou against central differences, per component and per term
//   degenerate  identical, empty, touching, enclosed, thin and far boxes
//
// The oracle works on the corners of the boxes and takes atan of a ratio; it
// shares nothing with src/box.c.
#include "harness.h"
#include "box.h"

enum { S_HAND, S_VALUE, S_GRAD, S_DEGEN, S_N };
static const char *cr_secname[S_N] = {"hand", "value", "grad", "degenerate"};
static int cr_checks[S_N], cr_fails[S_N];

#define CR_CHECK(sec, cond, ...)                          \
    do {                                                  \
        int cr_ok_ = (cond) ? 1 : 0;                      \
        ++cr_checks[(sec)];                               \
        if (!cr_ok_) {                                    \
            ++cr_fails[(sec)];                            \
            printf("  FAIL %s: ", cr_secname[(sec)]);     \
            printf(__VA_ARGS__);                          \
            printf("\n");                                 \
        }                                                 \
    } while (0)

// ---------------------------------------------------------------- oracle
typedef struct {
    double x, y, w, h;
} db;

typedef struct {
    double iou, rc, v, alpha;   // rc = rho^2 / c^2
} parts;

static db cr_db(box b)
{
    db d = {b.x, b.y, b.w, b.h};
    return d;
}

static parts cr_parts(db a, db b)
{
    const double eps = 1e-9, pi = 3.14159265358979323846;
    double ax0 = a.x - a.w / 2, ax1 = a.x + a.w / 2, ay0 = a.y - a.h / 2, ay1 = a.y + a.h / 2;
    double bx0 = b.x - b.w / 2, bx1 = b.x + b.w / 2, by0 = b.y - b.h / 2, by1 = b.y + b.h / 2;
    double ox0 = ax0 > bx0 ? ax0 : bx0, ox1 = ax1 < bx1 ? ax1 : bx1;
    double oy0 = ay0 > by0 ? ay0 : by0, oy1 = ay1 < by1 ? ay1 : by1;
    double inter = (ox1 > ox0 && oy1 > oy0) ? (ox1 - ox0) * (oy1 - oy0) : 0;
    double uni = a.w * a.h + b.w * b.h - inter;
    double ex0 = ax0 < bx0 ? ax0 : bx0, ex1 = ax1 > bx1 ? ax1 : bx1;
    double ey0 = ay0 < by0 ? ay0 : by0, ey1 = ay1 > by1 ? ay1 : by1;
    double diag2 = (ex1 - ex0) * (ex1 - ex0) + (ey1 - ey0) * (ey1 - ey0) + eps;
    double dist2 = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
    double dth = atan(b.w / b.h) - atan(a.w / a.h);
    parts p;
    p.iou = inter / (uni + eps);
    p.rc = dist2 / diag2;
    p.v = 4.0 / (pi * pi) * dth * dth;
    p.alpha = p.v / (1.0 - p.iou + p.v + eps);
    return p;
}

static double cr_value(db a, db b)
{
    parts p = cr_parts(a, b);
    return p.iou - p.rc - p.alpha * p.v;
}

// ---------------------------------------------------------------- pairs
static double cr_u01(uint32_t seed, uint32_t k)
{
    return h_hash(seed * 0x9e3779b9U + k * 0x85ebca6bU + 7U) / 4294967296.0;
}

static float cr_f(double v)
{
    return (float)v;
}

// kind 0 partial overlap, 1 disjoint, 2 a inside b, 3 b inside a. Drawn from the
// hash until the drawn pair is of the kind, with a margin of 1e-3 on every
// decision, so a pair never sits on the boundary of its kind.
static void cr_pair(int kind, int n, box *a, box *b)
{
    uint32_t attempt;
    for (attempt = 0;; ++attempt) {
        uint32_t s = (uint32_t)(kind * 1000 + n) * 4099U + attempt * 13U;
        double bw = 0.05 + 0.85 * cr_u01(s, 1), bh = 0.05 + 0.85 * cr_u01(s, 2);
        double aw = 0.05 + 0.85 * cr_u01(s, 3), ah = 0.05 + 0.85 * cr_u01(s, 4);
        box p, q;   // p plays a, q plays b
        double l0, l1, t0, t1, r0, r1, b0, b1, ow, oh;
        int inside, contains, overlap;
        if (kind >= 2) {
            // the inner box is smaller than the outer one in both sizes
            double ow_ = bw * (0.15 + 0.7 * cr_u01(s, 5)), oh_ = bh * (0.15 + 0.7 * cr_u01(s, 6));
            aw = ow_;
            ah = oh_;
        }
        q.w = cr_f(bw);
        q.h = cr_f(bh);
        q.x = cr_f(0.05 + 0.9 * cr_u01(s, 7));
        q.y = cr_f(0.05 + 0.9 * cr_u01(s, 8));
        p.w = cr_f(aw);
        p.h = cr_f(ah);
        if (kind >= 2) {
            double slackx = bw - aw, slacky = bh - ah;
            p.x = cr_f(q.x - slackx / 2 + slackx * (0.02 + 0.96 * cr_u01(s, 9)));
            p.y = cr_f(q.y - slacky / 2 + slacky * (0.02 + 0.96 * cr_u01(s, 10)));
        } else {
            p.x = cr_f(0.05 + 0.9 * cr_u01(s, 9));
            p.y = cr_f(0.05 + 0.9 * cr_u01(s, 10));
        }
        l0 = (double)p.x - (double)p.w / 2; r0 = (double)p.x + (double)p.w / 2;
        t0 = (double)p.y - (double)p.h / 2; b0 = (double)p.y + (double)p.h / 2;
        l1 = (double)q.x - (double)q.w / 2; r1 = (double)q.x + (double)q.w / 2;
        t1 = (double)q.y - (double)q.h / 2; b1 = (double)q.y + (double)q.h / 2;
        ow = (r0 < r1 ? r0 : r1) - (l0 > l1 ? l0 : l1);
        oh = (b0 < b1 ? b0 : b1) - (t0 > t1 ? t0 : t1);
        overlap = ow > 1e-3 && oh > 1e-3;
        inside = l0 > l1 + 1e-3 && r0 < r1 - 1e-3 && t0 > t1 + 1e-3 && b0 < b1 - 1e-3;
        contains = l1 > l0 + 1e-3 && r1 < r0 - 1e-3 && t1 > t0 + 1e-3 && b1 < b0 - 1e-3;
        if (kind == 0 && overlap && !inside && !contains && fabs(ow) > 1e-3) {
            // every edge pair apart by 1e-3: no shared edge either
            if (fabs(l0 - l1) > 1e-3 && fabs(r0 - r1) > 1e-3 && fabs(t0 - t1) > 1e-3 && fabs(b0 - b1) > 1e-3) { *a = p; *b = q; return; }
        }
        if (kind == 1 && (ow < -1e-3 || oh < -1e-3)) { *a = p; *b = q; return; }
        if (kind == 2 && inside) {
            // keep the first slot for the inner box
            *a = p; *b = q; return;
        }
        if (kind == 3 && inside) {
            *a = q; *b = p; return;   // b inside a
        }
    }
}

// 1 when a pair is within 1e-4 of a kink of CIoU: an edge of a level with an
// edge of b (the min and max of the overlap and of the enclosing box switch),
// or an overlap of width or height 0 (the intersection switches on).
static int cr_near_tie(db a, db b)
{
    double ax0 = a.x - a.w / 2, ax1 = a.x + a.w / 2, ay0 = a.y - a.h / 2, ay1 = a.y + a.h / 2;
    double bx0 = b.x - b.w / 2, bx1 = b.x + b.w / 2, by0 = b.y - b.h / 2, by1 = b.y + b.h / 2;
    double ow = (ax1 < bx1 ? ax1 : bx1) - (ax0 > bx0 ? ax0 : bx0);
    double oh = (ay1 < by1 ? ay1 : by1) - (ay0 > by0 ? ay0 : by0);
    return fabs(ax0 - bx0) < 1e-4 || fabs(ax1 - bx1) < 1e-4 || fabs(ay0 - by0) < 1e-4 || fabs(ay1 - by1) < 1e-4 || fabs(ow) < 1e-4 || fabs(oh) < 1e-4;
}

// ---------------------------------------------------------------- sections
static void cr_hand(void)
{
    // Worked by hand. eps (1e-9) moves nothing at the 1e-5 level.
    //  identical (.5,.5,.4,.2): IoU 1, rho 0, v 0, so CIoU 1.
    //  a=(.1,.1,.2,.2), b=(.5,.1,.2,.2): disjoint, I 0. Centres .4 apart: rho^2 .16.
    //    Enclosing box x in [0,.6], y in [0,.2]: c^2 = .36 + .04 = .40. v 0.
    //    CIoU = -.16/.40 = -0.4.
    //  a=(.5,.5,.4,.4) around b=(.5,.5,.2,.4): a covers x .3..0.7, b .4..0.6, same y.
    //    I = .2*.4 = .08, U = .16 + .08 - .08 = .16, IoU = .5, rho 0.
    //    v = 4/pi^2 (atan(.2/.4) - atan(.4/.4))^2 = .405285 (.463648 - .785398)^2 = .041956
    //    alpha = v / (1 - .5 + v) = .041956 / .541956 = .077416, alpha v = .003248
    //    CIoU = .5 - .003248 = 0.496752.
    //  a=(.3,.5,.4,.4), b=(.5,.5,.4,.4): x .1..0.5 and .3..0.7, same y: I = .2*.4 = .08,
    //    U = .32 - .08 = .24, IoU = 1/3. rho^2 = .04. Enclosing x .1..0.7, y .3..0.7:
    //    c^2 = .36 + .16 = .52. v 0. CIoU = 1/3 - .04/.52 = 1/3 - 1/13 = 10/39.
    box i1 = {.5f, .5f, .4f, .2f};
    box d1 = {.1f, .1f, .2f, .2f}, d2 = {.5f, .1f, .2f, .2f};
    box e1 = {.5f, .5f, .4f, .4f}, e2 = {.5f, .5f, .2f, .4f};
    box f1 = {.3f, .5f, .4f, .4f}, f2 = {.5f, .5f, .4f, .4f};
    struct { const char *what; float got, want; } h[4];
    int k;
    h[0].what = "identical"; h[0].got = box_ciou(i1, i1); h[0].want = 1.0f;
    h[1].what = "disjoint"; h[1].got = box_ciou(d1, d2); h[1].want = -0.4f;
    h[2].what = "enclosed"; h[2].got = box_ciou(e1, e2); h[2].want = 0.496752f;
    h[3].what = "partial"; h[3].got = box_ciou(f1, f2); h[3].want = 10.0f / 39.0f;
    for (k = 0; k < 4; ++k) {
        CR_CHECK(S_HAND, fabs((double)h[k].got - h[k].want) <= 1e-5, "%s: box_ciou %.7f, expected %.7f", h[k].what, h[k].got, h[k].want);
        printf("  %-10s %.6f (hand %.6f)\n", h[k].what, h[k].got, h[k].want);
    }
}

static void cr_value_section(void)
{
    static const char *kname[4] = {"partial", "disjoint", "a in b", "b in a"};
    int kind, n;
    for (kind = 0; kind < 4; ++kind) {
        double worst = 0, worst_sym = 0;
        for (n = 0; n < 100; ++n) {
            box a, b;
            float v, w;
            double ref, e, s;
            cr_pair(kind, n, &a, &b);
            v = box_ciou(a, b);
            w = box_ciou(b, a);
            ref = cr_value(cr_db(a), cr_db(b));
            e = fabs((double)v - ref);
            s = fabs((double)v - (double)w);
            if (e > worst) worst = e;
            if (s > worst_sym) worst_sym = s;
            CR_CHECK(S_VALUE, e <= 1e-5, "%s %d: box_ciou %.7f, oracle %.7f", kname[kind], n, v, ref);
            CR_CHECK(S_VALUE, s <= 1e-6, "%s %d: box_ciou(a, b) %.7f differs from box_ciou(b, a) %.7f", kname[kind], n, v, w);
        }
        printf("  %-8s 100 pairs: max |value - oracle| %.2e, max |ciou(a,b) - ciou(b,a)| %.2e\n", kname[kind], worst, worst_sym);
    }
}

static void cr_grad_section(void)
{
    static const char *cname[4] = {"x", "y", "w", "h"};
    static const char *tname[3] = {"IoU", "rho2/c2", "alpha v"};
    int count[4][3] = {{0}};
    double maxav_xy = 0;
    int kind, n, k, t, tested = 0, skipped = 0;
    double worst = 0;
    for (kind = 0; kind < 4; ++kind) {
        for (n = 0; n < 100; ++n) {
            box a, b;
            db da, dbb;
            parts base;
            dbox g;
            float gv[4];
            cr_pair(kind, n, &a, &b);
            da = cr_db(a);
            dbb = cr_db(b);
            if (cr_near_tie(da, dbb)) {
                ++skipped;
                continue;
            }
            ++tested;
            base = cr_parts(da, dbb);
            g = dciou(a, b);
            gv[0] = g.dx; gv[1] = g.dy; gv[2] = g.dw; gv[3] = g.dh;
            for (k = 0; k < 4; ++k) {
                const double step = 1e-6;
                db p = da, m = da;
                double c[3], fd, tol;
                parts P, M;
                if (k == 0) { p.x += step; m.x -= step; }
                if (k == 1) { p.y += step; m.y -= step; }
                if (k == 2) { p.w += step; m.w -= step; }
                if (k == 3) { p.h += step; m.h -= step; }
                P = cr_parts(p, dbb);
                M = cr_parts(m, dbb);
                // the contribution of each term to d CIoU / d component (alpha frozen at the base)
                c[0] = (P.iou - M.iou) / (2 * step);
                c[1] = -(P.rc - M.rc) / (2 * step);
                c[2] = -base.alpha * (P.v - M.v) / (2 * step);
                fd = c[0] + c[1] + c[2];
                tol = 1e-3 * (fabs(fd) > 1 ? fabs(fd) : 1);
                CR_CHECK(S_GRAD, h_finite(gv[k]) && fabs((double)gv[k] - fd) <= tol, "pair %d/%d, d/d%s: dciou %.6f, central difference %.6f", kind, n, cname[k], gv[k], fd);
                if (fabs((double)gv[k] - fd) > worst) worst = fabs((double)gv[k] - fd);
                for (t = 0; t < 3; ++t) {
                    if (fabs(c[t]) > 0.05) ++count[k][t];
                }
                if (k < 2 && fabs(c[2]) > maxav_xy) maxav_xy = fabs(c[2]);
            }
        }
    }
    printf("  %d pairs tested, %d within 1e-4 of an edge tie skipped, max |dciou - difference| %.2e\n", tested, skipped, worst);
    printf("  pairs whose difference contribution exceeds .05, per component and term:\n");
    printf("  %-5s %8s %8s %8s\n", "", tname[0], tname[1], tname[2]);
    for (k = 0; k < 4; ++k) printf("  d/d%-2s %8d %8d %8d\n", cname[k], count[k][0], count[k][1], count[k][2]);
    for (k = 0; k < 4; ++k) {
        for (t = 0; t < 3; ++t) {
            // alpha v does not depend on x or y (v is a function of the two aspect ratios): those two
            // cells are 0 by construction and stand for no term to test
            if (t == 2 && k < 2) continue;
            CR_CHECK(S_GRAD, count[k][t] >= 20, "d/d%s, term %s: only %d pairs have a contribution above .05 (at least 20 needed)", cname[k], tname[t], count[k][t]);
        }
    }
    CR_CHECK(S_GRAD, maxav_xy < 1e-9, "alpha v moves with x or y: %.3e", maxav_xy);
}

static void cr_degenerate(void)
{
    struct { const char *what; box a, b; int identical; } p[] = {
        {"identical",         {.5f, .5f, .4f, .2f},   {.5f, .5f, .4f, .2f},   1},
        {"both zero size",    {.5f, .5f, 0.f, 0.f},   {.5f, .5f, 0.f, 0.f},   0},
        {"zero width",        {.5f, .5f, 0.f, .4f},   {.5f, .5f, .2f, .4f},   0},
        {"zero height",       {.5f, .5f, .4f, 0.f},   {.5f, .5f, .4f, .2f},   0},
        {"zero width, b",     {.5f, .5f, .2f, .4f},   {.5f, .5f, 0.f, .4f},   0},
        {"touching",          {.3f, .5f, .2f, .2f},   {.5f, .5f, .2f, .2f},   0},
        {"touching, corner",  {.3f, .3f, .2f, .2f},   {.5f, .5f, .2f, .2f},   0},
        {"enclosed, an edge", {.3f, .5f, .2f, .2f},   {.35f, .5f, .3f, .4f},  0},
        {"enclosed, 2 edges", {.3f, .3f, .2f, .2f},   {.4f, .4f, .4f, .4f},   0},
        {"aspect 1000:1",     {.5f, .5f, .9f, .0009f}, {.52f, .5f, .8f, .0011f}, 0},
        {"aspect 1000:1, perpendicular", {.5f, .5f, .9f, .0009f}, {.5f, .5f, .0009f, .9f}, 0},
        {"far disjoint",      {.05f, .05f, .02f, .02f}, {.95f, .95f, .02f, .02f}, 0},
        {"disjoint, tiny",    {.2f, .2f, 1e-6f, 1e-6f}, {.8f, .8f, 1e-6f, 1e-6f}, 0},
    };
    int k, n = (int)(sizeof p / sizeof p[0]);
    for (k = 0; k < n; ++k) {
        float v = box_ciou(p[k].a, p[k].b);
        dbox g = dciou(p[k].a, p[k].b);
        int fin = h_finite(v) && h_finite(g.dx) && h_finite(g.dy) && h_finite(g.dw) && h_finite(g.dh);
        CR_CHECK(S_DEGEN, fin, "%s: value %g, gradient (%g, %g, %g, %g) not finite", p[k].what, v, g.dx, g.dy, g.dw, g.dh);
        CR_CHECK(S_DEGEN, fin && v >= -1.0f && v <= 1.0f, "%s: value %g outside [-1, 1]", p[k].what, v);
        if (p[k].identical) CR_CHECK(S_DEGEN, fabs((double)v - 1.0) <= 1e-5, "%s: value %g, expected 1", p[k].what, v);
        printf("  %-30s value %9.6f gradient (%9.4f, %9.4f, %9.4f, %9.4f)\n", p[k].what, v, g.dx, g.dy, g.dw, g.dh);
    }
}

int main(void)
{
    int i, fails = 0, total = 0;
    printf("hand\n");
    cr_hand();
    printf("value\n");
    cr_value_section();
    printf("grad\n");
    cr_grad_section();
    printf("degenerate\n");
    cr_degenerate();
    for (i = 0; i < S_N; ++i) {
        fails += cr_fails[i];
        total += cr_checks[i];
    }
    if (fails) {
        printf("ciouref: FAIL (%d of %d checks)\n", fails, total);
        for (i = 0; i < S_N; ++i) printf("  %-10s %4d checks, %d failed\n", cr_secname[i], cr_checks[i], cr_fails[i]);
        return 1;
    }
    printf("ciouref: PASS (");
    for (i = 0; i < S_N; ++i) printf("%s%s %d", i ? ", " : "", cr_secname[i], cr_checks[i]);
    printf(" checks)\n");
    return 0;
}
