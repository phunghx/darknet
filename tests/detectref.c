// [detect]: the anchor-free head with task-aligned assignment.
//
// The nets are parsed from cfgs written to obj/ at run time (an identity 1x1
// convolution feeds the raw values tx, ty, tw, th, c_1 .. c_C straight into the
// head; its stride picks the pixel of the net input that holds a cell), or from
// tests/cfg/detect_*.cfg and truth_detect.cfg. Sections (the name of a failed
// check is printed as FAIL <section>):
//
//   parse      constants, the keys of a cfg, defaults, the constructor, layer string,
//              layer_tensors, save and load, the truth layout of the multi-head cfgs
//   refused    every refusal of the parser: the message, one child process each
//   decode     the box and the scores of a cell, count and order of the detections,
//              the letterbox of a bigger image, the threshold, grids that are not square, a net of three levels
//              (size_network lives in demo.c under #ifdef OPENCV: checked in that build only)
//   nms        do_nms_sort on the detections, free_detections
//   loss       *l.cost and every l.delta entry against the oracle, 20 kinds of case on
//              two grids
//   hand       the 2x2 grid whose numbers are worked out in the source
//   fd         l.delta against central differences of the oracle loss (assignment, t,
//              T and alpha frozen)
//   batch      one image at batch 1 against its slice at batch 2, a second and a
//              non-training forward on the layer alone
//   multi      three heads of one trunk reading their own blocks of net->truth; three
//              levels with windows of ground-truth sizes
//   backward   backward adds the delta into the previous delta
//   resize     resize_network 16 to 32 and back, and between sizes that are not square
//   finite     +-30 and +-1e4 in the raw values
//   gpu        the same cases on the GPU against the CPU (a build without GPU: SKIP)
//
// The oracle is double precision, written from the spec with another structure
// than the layer: it ranks the candidates by counting, resolves conflicts by
// scanning the ground truths, and takes its CIoU gradient from forward-mode
// dual numbers (no closed form). A case whose decisions lie inside rounding
// (a CIoU near 0, two metrics within 1e-3 of each other at the top-k edge, two
// conflicting u within 1e-3, a cell centre within 1e-4 of a ground-truth edge
// without sitting exactly on it, a size within 1e-4 of a window bound) is drawn
// again from the hash.
//
// The refusals run in children forked first, before any CUDA call: a child forked
// after the parent used CUDA cannot use it.
#include "harness.h"
#include "detect_layer.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef OPENCV
int size_network(network *net);                 // demo.c: compiled only with OPENCV=1
#endif
int num_detections(network *net, float thresh); // network.c

enum { S_PARSE, S_REFUSED, S_DECODE, S_NMS, S_LOSS, S_HAND, S_FD, S_BATCH, S_MULTI, S_BACKWARD, S_RESIZE, S_FINITE, S_GPU, S_N };
static const char *dr_secname[S_N] = {"parse", "refused", "decode", "nms", "loss", "hand", "fd", "batch", "multi", "backward", "resize", "finite", "gpu"};
static int dr_checks[S_N], dr_fails[S_N];

static void dr_note(int sec, int ok)
{
    ++dr_checks[sec];
    if (!ok) ++dr_fails[sec];
}

#define DR_CHECK(sec, cond, ...)                          \
    do {                                                  \
        int dr_ok_ = (cond) ? 1 : 0;                      \
        dr_note((sec), dr_ok_);                           \
        if (!dr_ok_) {                                    \
            printf("  FAIL %s: ", dr_secname[(sec)]);     \
            printf(__VA_ARGS__);                          \
            printf("\n");                                 \
        }                                                 \
    } while (0)

// |got - want| <= tol * max(1, |want|)
static int dr_close(double got, double want, double tol)
{
    double a = fabs(want);
    return h_finited(got) && fabs(got - want) <= tol * (a > 1 ? a : 1);
}

// ---------------------------------------------------------------- plumbing
static int dr_saved_out = -1, dr_saved_err = -1;

static void dr_mute(void)
{
    int nul;
    fflush(stdout);
    fflush(stderr);
    dr_saved_out = dup(1);
    dr_saved_err = dup(2);
    nul = open("/dev/null", O_WRONLY);
    if (nul >= 0) {
        dup2(nul, 1);
        dup2(nul, 2);
        close(nul);
    }
}

static void dr_unmute(void)
{
    fflush(stdout);
    fflush(stderr);
    if (dr_saved_out >= 0) dup2(dr_saved_out, 1);
    if (dr_saved_err >= 0) dup2(dr_saved_err, 2);
    if (dr_saved_out >= 0) close(dr_saved_out);
    if (dr_saved_err >= 0) close(dr_saved_err);
    dr_saved_out = dr_saved_err = -1;
}

static void dr_write(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    if (!f) {
        printf("  cannot write %s\n", path);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

static network *dr_parse(const char *cfg, int gpu)
{
    network *net;
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    dr_mute();
    net = parse_network_cfg((char *)cfg);
    dr_unmute();
    gpu_index = gpu;
    *net->seen = 0;
    return net;
}

// ---------------------------------------------------------------- geometry and nets
#define DR_MAXCELL 256        // cells of the biggest grid (16 x 16)
#define DR_MAXGT 8
#define DR_MAXROWS 6          // `max` of the cases
#define DR_RAWMAX (7 * DR_MAXCELL)

// One net of the loss cases: a 1x1 identity convolution of stride (sw, sh), then [detect].
typedef struct {
    int batch, wpx, hpx;      // the net input in pixels
    int W, H, C, max, topk;   // the grid, the classes, the rows per image
    double ta, tb, bg, cg, tmax, minside, maxside;
    int sw, sh;               // the stride of the convolution, 0: dr_stride
} dr_cfg;

static dr_cfg dr_cfg_default(int W, int H)
{
    dr_cfg c;
    memset(&c, 0, sizeof c);
    c.batch = 2;
    c.wpx = 64;
    c.hpx = 32;
    c.W = W;
    c.H = H;
    c.C = 3;
    c.max = 6;
    c.topk = 10;
    c.ta = 0.5;
    c.tb = 6;
    c.bg = 7.5;
    c.cg = 0.5;
    c.tmax = 6;
    c.minside = 0;
    c.maxside = 1e9;
    return c;
}

// the stride of the 1x1 convolution that turns `px` pixels into `grid` cells
static int dr_stride(int px, int grid)
{
    return grid > 1 ? (px - 1) / (grid - 1) : px;
}

static int dr_sw(const dr_cfg *c)
{
    return c->sw ? c->sw : dr_stride(c->wpx, c->W);
}

static int dr_sh(const dr_cfg *c)
{
    return c->sh ? c->sh : dr_stride(c->hpx, c->H);
}

static void dr_cfg_text(char *buf, size_t n, const dr_cfg *c)
{
    snprintf(buf, n,
             "[net]\nbatch=%d\nheight=%d\nwidth=%d\nchannels=%d\nlearning_rate=0.001\nmomentum=0.9\ndecay=0.0005\npolicy=constant\nmax_batches=100\n\n"
             "[convolutional]\nfilters=%d\nsize=1\nstride_w=%d\nstride_h=%d\npad=0\nactivation=linear\n\n"
             "[detect]\nclasses=%d\nmax=%d\ntopk=%d\ntal_alpha=%.9g\ntal_beta=%.9g\nbox_gain=%.9g\ncls_gain=%.9g\ntmax=%.9g\nmin_side=%.9g\nmax_side=%.9g\n",
             c->batch, c->hpx, c->wpx, 4 + c->C, 4 + c->C, dr_sw(c), dr_sh(c), c->C, c->max, c->topk, c->ta, c->tb, c->bg,
             c->cg, c->tmax, c->minside, c->maxside);
}

// the convolution as the identity (scale 1) or scale * identity + bias_amp * hash
static void dr_conv_affine(layer *cv, float scale, uint32_t seed, float bias_amp)
{
    int f, k;
    memset(cv->weights, 0, (size_t)cv->nweights * sizeof(float));
    for (f = 0; f < cv->n; ++f) {
        cv->weights[(size_t)f * cv->c + f] = scale;
        cv->biases[f] = 0;
    }
    if (bias_amp != 0) {
        for (k = 0; k < cv->n; ++k) {
            float u;
            h_fill(&u, 1, seed + (uint32_t)k * 7919U, 1.0f);
            cv->biases[k] = bias_amp * u;
        }
    }
}

typedef void (*dr_setup_fn)(network *net);

static void dr_identity(network *net)
{
    dr_conv_affine(&net->layers[0], 1.0f, 0, 0);
}

// Parse `cfg`, let `setup` set the weights of the CPU net, and for a GPU net move them over
// through a weights file (the net built for the GPU reads them from there).
static network *dr_open_net(const char *cfg, int gpu, dr_setup_fn setup)
{
    network *net = dr_parse(cfg, -1);
    setup(net);
    if (gpu < 0) return net;
    h_save(net, "obj/detectref.w");
    free_network(net);
    net = dr_parse(cfg, gpu);
    h_load_weights(net, "obj/detectref.w");
    remove("obj/detectref.w");
    return net;
}

static network *dr_open(const dr_cfg *c, int gpu)
{
    char text[2048];
    dr_cfg_text(text, sizeof text, c);
    dr_write("obj/detectref.cfg", text);
    return dr_open_net("obj/detectref.cfg", gpu, dr_identity);
}

// raw: `batch` images of (4 + C) * W * H values, plane by plane, cell (i, j) at j * W + i, into the pixels
// (j * sh, i * sw) of the net input that the strided identity convolution reads.
static void dr_feed(network *net, const dr_cfg *c, const float *raw, int images)
{
    int b, ch, i, j, cells = c->W * c->H, sw = dr_sw(c), sh = dr_sh(c);
    memset(net->input, 0, (size_t)net->inputs * net->batch * sizeof(float));
    for (b = 0; b < images; ++b) {
        for (ch = 0; ch < 4 + c->C; ++ch) {
            for (j = 0; j < c->H; ++j) {
                for (i = 0; i < c->W; ++i) {
                    net->input[((size_t)(b * (4 + c->C) + ch) * c->hpx + (size_t)j * sh) * c->wpx + (size_t)i * sw] = raw[(size_t)b * (4 + c->C) * cells + (size_t)ch * cells + j * c->W + i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- the oracle
typedef struct {
    int W, H, C, max, topk, netw, neth;
    double ta, tb, bg, cg, tmax, minside, maxside;
} oc;

static oc or_config(const dr_cfg *c)
{
    oc o;
    o.W = c->W; o.H = c->H; o.C = c->C; o.max = c->max; o.topk = c->topk; o.netw = c->wpx; o.neth = c->hpx;
    o.ta = c->ta; o.tb = c->tb; o.bg = c->bg; o.cg = c->cg; o.tmax = c->tmax; o.minside = c->minside; o.maxside = c->maxside;
    return o;
}

typedef struct {
    double x, y, w, h;
} ob;

// forward-mode dual number: a value and its derivatives with respect to the four
// components (x, y, w, h) of the predicted box
typedef struct {
    double v, d[4];
} dn;

static dn dn_c(double v)
{
    dn r;
    memset(&r, 0, sizeof r);
    r.v = v;
    return r;
}

static dn dn_var(double v, int k)
{
    dn r = dn_c(v);
    r.d[k] = 1;
    return r;
}

static dn dn_add(dn a, dn b)
{
    dn r;
    int k;
    r.v = a.v + b.v;
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] + b.d[k];
    return r;
}

static dn dn_sub(dn a, dn b)
{
    dn r;
    int k;
    r.v = a.v - b.v;
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] - b.d[k];
    return r;
}

static dn dn_mul(dn a, dn b)
{
    dn r;
    int k;
    r.v = a.v * b.v;
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] * b.v + a.v * b.d[k];
    return r;
}

static dn dn_div(dn a, dn b)
{
    dn r;
    int k;
    r.v = a.v / b.v;
    for (k = 0; k < 4; ++k) r.d[k] = (a.d[k] * b.v - a.v * b.d[k]) / (b.v * b.v);
    return r;
}

static dn dn_atan(dn a)
{
    dn r;
    int k;
    r.v = atan(a.v);
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] / (1 + a.v * a.v);
    return r;
}

static dn dn_min(dn a, dn b)
{
    return a.v < b.v ? a : b;
}

static dn dn_max(dn a, dn b)
{
    return a.v > b.v ? a : b;
}

static dn dn_half(dn a)
{
    return dn_mul(a, dn_c(0.5));
}

typedef struct {
    dn ciou;
    double alpha;   // the alpha of the point (live), whichever alpha was used
} or_res;

// CIoU of the box (bx, by, bw, bh) against the ground truth g. alpha_frozen < 0: alpha of the
// point. Alpha is a constant for the derivatives either way.
static or_res or_ciou(double bx, double by, double bw, double bh, ob g, double alpha_frozen)
{
    const double eps = 1e-9, pi = 3.14159265358979323846;
    dn x = dn_var(bx, 0), y = dn_var(by, 1), w = dn_var(bw, 2), h = dn_var(bh, 3);
    dn l = dn_sub(x, dn_half(w)), r = dn_add(x, dn_half(w)), t = dn_sub(y, dn_half(h)), b = dn_add(y, dn_half(h));
    dn gl = dn_c(g.x - g.w / 2), gr = dn_c(g.x + g.w / 2), gt = dn_c(g.y - g.h / 2), gb = dn_c(g.y + g.h / 2);
    dn ow = dn_sub(dn_min(r, gr), dn_max(l, gl));
    dn oh = dn_sub(dn_min(b, gb), dn_max(t, gt));
    dn inter = (ow.v > 0 && oh.v > 0) ? dn_mul(ow, oh) : dn_c(0);
    dn uni = dn_sub(dn_add(dn_mul(w, h), dn_c(g.w * g.h)), inter);
    dn iou = dn_div(inter, dn_add(uni, dn_c(eps)));
    dn cw = dn_sub(dn_max(r, gr), dn_min(l, gl));
    dn ch = dn_sub(dn_max(b, gb), dn_min(t, gt));
    dn c2 = dn_add(dn_add(dn_mul(cw, cw), dn_mul(ch, ch)), dn_c(eps));
    dn dx = dn_sub(x, dn_c(g.x)), dy = dn_sub(y, dn_c(g.y));
    dn rho2 = dn_add(dn_mul(dx, dx), dn_mul(dy, dy));
    dn th = dn_sub(dn_atan(dn_c(g.w / g.h)), dn_atan(dn_div(w, h)));
    dn v = dn_mul(dn_c(4 / (pi * pi)), dn_mul(th, th));
    or_res out;
    out.alpha = v.v / (1 - iou.v + v.v + eps);
    out.ciou = dn_sub(dn_sub(iou, dn_div(rho2, c2)), dn_mul(dn_c(alpha_frozen >= 0 ? alpha_frozen : out.alpha), v));
    return out;
}

static double or_sig(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

// the decoded box of cell `cell` from the raw values of one image
static void or_pred(const oc *c, const double *raw, int cell, double *bx, double *by, double *bw, double *bh)
{
    int cells = c->W * c->H, i = cell % c->W, j = cell / c->W;
    double tw = raw[2 * cells + cell], th = raw[3 * cells + cell];
    tw = tw < -c->tmax ? -c->tmax : (tw > c->tmax ? c->tmax : tw);
    th = th < -c->tmax ? -c->tmax : (th > c->tmax ? c->tmax : th);
    *bx = (i + 2 * or_sig(raw[cell]) - 0.5) / c->W;
    *by = (j + 2 * or_sig(raw[cells + cell]) - 0.5) / c->H;
    *bw = exp(tw) / c->W;
    *bh = exp(th) / c->H;
}

typedef struct {
    int n;                                        // eligible ground truths
    ob g[DR_MAXGT];
    int cls[DR_MAXGT];
    double m[DR_MAXGT][DR_MAXCELL], u[DR_MAXGT][DR_MAXCELL], alpha[DR_MAXGT][DR_MAXCELL];
    char cand[DR_MAXGT][DR_MAXCELL], keep[DR_MAXGT][DR_MAXCELL];
    int owner[DR_MAXCELL];                        // the ground truth that owns the cell, -1
    double t[DR_MAXCELL];
    double T;
    int npos, nconf, later_wins, earlier_wins;    // positives; cells kept by several ground truths and who won them
} oa;

// The assignment of one image. 0: a decision of the case lies inside rounding (why says which).
static int or_assign(const oc *c, const double *raw, const float *rows, oa *A, const char **why)
{
    int W = c->W, H = c->H, cells = W * H, k, g, cell, q;
    memset(A, 0, sizeof *A);
    for (cell = 0; cell < cells; ++cell) A->owner[cell] = -1;
    *why = "";
    for (k = 0; k < c->max; ++k) {
        const float *r = rows + 5 * k;
        double x = r[0], y = r[1], w = r[2], h = r[3], cl = r[4], s;
        if (x == 0) break;
        if (!(w > 0 && w <= 1 && h > 0 && h <= 1 && x >= 0 && x <= 1 && y >= 0 && y <= 1 && cl >= 0 && cl < c->C)) continue;
        s = w * c->netw > h * c->neth ? w * c->netw : h * c->neth;
        if (fabs(s - c->minside) < 1e-4 && s != c->minside) { *why = "a size within 1e-4 of min_side"; return 0; }
        if (fabs(s - c->maxside) < 1e-4 && s != c->maxside) { *why = "a size within 1e-4 of max_side"; return 0; }
        if (!(s >= c->minside && s < c->maxside)) continue;
        if (A->n == DR_MAXGT) break;
        A->g[A->n].x = x; A->g[A->n].y = y; A->g[A->n].w = w; A->g[A->n].h = h;
        A->cls[A->n] = (int)cl;
        ++A->n;
    }
    for (g = 0; g < A->n; ++g) {
        const ob *b = &A->g[g];
        double gl = b->x - b->w / 2, gr = b->x + b->w / 2, gt = b->y - b->h / 2, gb = b->y + b->h / 2;
        int ncand = 0, nlist = 0;
        double mk = 0, mk1 = 0;
        int have_k = 0, have_k1 = 0;
        for (cell = 0; cell < cells; ++cell) {
            double cx = (cell % W + 0.5) / W, cy = (cell / W + 0.5) / H;
            double e[4];
            e[0] = cx - gl; e[1] = cx - gr; e[2] = cy - gt; e[3] = cy - gb;
            for (q = 0; q < 4; ++q) {
                if (fabs(e[q]) < 1e-4 && e[q] != 0) { *why = "a cell centre within 1e-4 of a ground-truth edge"; return 0; }
            }
            if (cx > gl && cx < gr && cy > gt && cy < gb) {
                A->cand[g][cell] = 1;
                ++ncand;
            }
        }
        if (ncand == 0) {
            double fx = b->x * W, fy = b->y * H;
            int ci, cj;
            if ((fx - floor(fx) < 1e-4 && fx != floor(fx)) || (ceil(fx) - fx < 1e-4 && fx != ceil(fx)) ||
                (fy - floor(fy) < 1e-4 && fy != floor(fy)) || (ceil(fy) - fy < 1e-4 && fy != ceil(fy))) {
                *why = "a ground-truth centre within 1e-4 of a cell border";
                return 0;
            }
            ci = (int)floor(fx);
            cj = (int)floor(fy);
            ci = ci < 0 ? 0 : (ci > W - 1 ? W - 1 : ci);
            cj = cj < 0 ? 0 : (cj > H - 1 ? H - 1 : cj);
            A->cand[g][cj * W + ci] = 1;
        }
        for (cell = 0; cell < cells; ++cell) {
            double bx, by, bw, bh, s, ciou;
            or_res r;
            if (!A->cand[g][cell]) continue;
            or_pred(c, raw, cell, &bx, &by, &bw, &bh);
            r = or_ciou(bx, by, bw, bh, *b, -1);
            ciou = r.ciou.v;
            if (fabs(ciou) < 1e-4) { *why = "a CIoU within 1e-4 of 0"; return 0; }
            s = or_sig(raw[(4 + A->cls[g]) * cells + cell]);
            A->u[g][cell] = ciou > 0 ? ciou : 0;
            A->m[g][cell] = pow(s, c->ta) * pow(A->u[g][cell], c->tb);
            A->alpha[g][cell] = r.alpha;
        }
        // rank by counting the candidates ahead: a larger metric, or an equal one at a lower cell
        for (cell = 0; cell < cells; ++cell) {
            int rank = 0, other;
            if (!A->cand[g][cell] || !(A->m[g][cell] > 0)) continue;
            ++nlist;
            for (other = 0; other < cells; ++other) {
                if (!A->cand[g][other] || !(A->m[g][other] > 0)) continue;
                if (A->m[g][other] > A->m[g][cell] || (A->m[g][other] == A->m[g][cell] && other < cell)) ++rank;
            }
            A->keep[g][cell] = rank < c->topk;
            if (rank == c->topk - 1) { mk = A->m[g][cell]; have_k = 1; }
            if (rank == c->topk) { mk1 = A->m[g][cell]; have_k1 = 1; }
        }
        if (have_k && have_k1) {
            double gap = (mk - mk1) / mk;
            if (gap > 0 && gap < 1e-3) { *why = "the metrics at the top-k edge within 1e-3"; return 0; }
        }
        (void)nlist;
    }
    // a cell kept by several ground truths stays with the largest u, the lower index at a tie
    for (cell = 0; cell < cells; ++cell) {
        int best = -1, nk = 0, seen_lower = 0, seen_higher = 0;
        double second = -1;
        for (g = 0; g < A->n; ++g) {
            if (!A->keep[g][cell]) continue;
            ++nk;
            if (best < 0 || A->u[g][cell] > A->u[best][cell]) best = g;
        }
        A->owner[cell] = best;
        if (nk < 2) continue;
        for (g = 0; g < A->n; ++g) {
            if (!A->keep[g][cell] || g == best) continue;
            if (A->u[g][cell] > second) second = A->u[g][cell];
            if (g < best) seen_lower = 1;
            if (g > best) seen_higher = 1;
        }
        if (A->u[best][cell] > 0) {
            double gap = (A->u[best][cell] - second) / A->u[best][cell];
            if (gap > 0 && gap < 1e-3) { *why = "two conflicting u within 1e-3"; return 0; }
        }
        ++A->nconf;
        A->later_wins += seen_lower;
        A->earlier_wins += seen_higher;
    }
    // t = m / max m of the remaining positives * max u of them; T = sum of t
    for (g = 0; g < A->n; ++g) {
        double mmax = 0, umax = 0;
        for (cell = 0; cell < cells; ++cell) {
            if (A->owner[cell] != g) continue;
            if (A->m[g][cell] > mmax) mmax = A->m[g][cell];
            if (A->u[g][cell] > umax) umax = A->u[g][cell];
        }
        for (cell = 0; cell < cells; ++cell) {
            if (A->owner[cell] != g) continue;
            A->t[cell] = A->m[g][cell] / mmax * umax;
            A->T += A->t[cell];
            ++A->npos;
        }
    }
    return 1;
}

// the loss of the image with the assignment, t, T and alpha of A held fixed
static double or_loss(const oc *c, const double *raw, const oa *A)
{
    int cells = c->W * c->H, cell, k;
    double norm = A->T > 1 ? A->T : 1, box = 0, cls = 0;
    for (cell = 0; cell < cells; ++cell) {
        int g = A->owner[cell];
        double bx, by, bw, bh;
        if (g >= 0) {
            or_res r;
            or_pred(c, raw, cell, &bx, &by, &bw, &bh);
            r = or_ciou(bx, by, bw, bh, A->g[g], A->alpha[g][cell]);
            box += A->t[cell] * (1 - r.ciou.v);
        }
        for (k = 0; k < c->C; ++k) {
            double p = or_sig(raw[(4 + k) * cells + cell]), y = (g >= 0 && A->cls[g] == k) ? A->t[cell] : 0;
            p = p < 1e-7 ? 1e-7 : (p > 1 - 1e-7 ? 1 - 1e-7 : p);
            cls -= y * log(p) + (1 - y) * log(1 - p);
        }
    }
    return (c->bg * box + c->cg * cls) / norm;
}

// minus the gradient of or_loss with respect to the raw values, in closed form
static void or_delta(const oc *c, const double *raw, const oa *A, double *delta)
{
    int cells = c->W * c->H, cell, k;
    double norm = A->T > 1 ? A->T : 1;
    memset(delta, 0, (size_t)(4 + c->C) * cells * sizeof(double));
    for (cell = 0; cell < cells; ++cell) {
        int g = A->owner[cell];
        for (k = 0; k < c->C; ++k) {
            double p = or_sig(raw[(4 + k) * cells + cell]), y = (g >= 0 && A->cls[g] == k) ? A->t[cell] : 0;
            delta[(4 + k) * cells + cell] = c->cg / norm * (y - p);
        }
        if (g >= 0) {
            double bx, by, bw, bh, w = c->bg * A->t[cell] / norm;
            double px = or_sig(raw[cell]), py = or_sig(raw[cells + cell]);
            double tw = raw[2 * cells + cell], th = raw[3 * cells + cell];
            or_res r;
            or_pred(c, raw, cell, &bx, &by, &bw, &bh);
            r = or_ciou(bx, by, bw, bh, A->g[g], A->alpha[g][cell]);
            delta[cell] = w * r.ciou.d[0] * (2.0 / c->W) * px * (1 - px);
            delta[cells + cell] = w * r.ciou.d[1] * (2.0 / c->H) * py * (1 - py);
            delta[2 * cells + cell] = (tw < -c->tmax || tw > c->tmax) ? 0 : w * r.ciou.d[2] * bw;
            delta[3 * cells + cell] = (th < -c->tmax || th > c->tmax) ? 0 : w * r.ciou.d[3] * bh;
        }
    }
}

// ---------------------------------------------------------------- the cases
typedef struct {
    char name[48];
    dr_cfg cfg;
    float raw[2][DR_RAWMAX];       // per image: (4 + C) * W * H raw values
    float rows[2][5 * DR_MAXROWS]; // per image: the truth row the loader would write
    int no_fd;                     // an exact tie or a shared edge: no finite differences
    int big_t;                     // every 4th cell gets a raw tw, th well beyond tmax
    int zero_raw;                  // all raw values 0
    int poor;                      // half of the cells, not a quarter, predict at random
    int edge;                      // every raw tw, th is exactly +tmax or -tmax
    int sat;                       // a third of the class logits are -20, a third +20
    int chase_all;                 // the raw values aim at every row of positive size, also at the rows the layer must skip
} dr_case;

enum { K_A10, K_A3, K_B, K_C, K_D, K_E, K_F, K_G, K_H, K_I, K_J, K_J2, K_K, K_K2, K_B0, K_TIE, K_LOW, K_EDGE, K_SAT, K_I2, K_N };
static const char *dr_kname[K_N] = {"a-topk10", "a-topk3", "b-small", "c-centre-edge", "d-border", "e-compete", "f-window", "g-terminator", "h-full-row",
                                    "i-invalid", "j-no-gt-T<1", "j-T>1", "k-gains", "k-tmax.7", "k-beta0", "tie", "l-below-tmax", "m-at-tmax", "n-saturated", "i2-invalid-b0"};

static void dr_put(float *rows, int k, float x, float y, float w, float h, float cl)
{
    float *r = rows + 5 * k;
    r[0] = x; r[1] = y; r[2] = w; r[3] = h; r[4] = cl;
}

// 0: the kind does not exist on this grid
static int dr_kind(int kind, int W, int H, dr_case *c)
{
    int is44 = W == 4 && H == 4;
    float (*R)[5 * DR_MAXROWS] = c->rows;
    memset(c->rows, 0, sizeof c->rows);
    c->cfg = dr_cfg_default(W, H);
    snprintf(c->name, sizeof c->name, "%s %dx%d", dr_kname[kind], W, H);
    c->no_fd = 0;
    c->big_t = 0;
    c->zero_raw = 0;
    c->poor = 0;
    c->edge = 0;
    c->sat = 0;
    c->chase_all = 0;
    switch (kind) {
    case K_A10:
    case K_A3:
        c->cfg.topk = kind == K_A10 ? 10 : 3;
        dr_put(R[0], 0, .5f, .5f, 1.f, 1.f, 0);
        dr_put(R[1], 0, .5f, .5f, .9f, .9f, 1);
        break;
    case K_B:
        dr_put(R[0], 0, .3f, .3f, .1f, .1f, 0);       // no cell centre inside: the cell of its centre
        dr_put(R[0], 1, .62f, .78f, .06f, .12f, 1);
        dr_put(R[0], 2, .75f, .3f, .3f, .3f, 2);
        dr_put(R[1], 0, .375f, .625f, .05f, .05f, 1);  // on 4x4 a centre is inside, on the other grid not
        dr_put(R[1], 1, .5f, .5f, .1f, .1f, 2);        // its centre on a border of 4x4 cells
        dr_put(R[1], 2, .2f, .7f, .08f, .06f, 0);
        break;
    case K_C:
        // an edge exactly through a cell centre: the cell is not inside
        if (is44) {
            dr_put(R[0], 0, .625f, .625f, .5f, .5f, 0);    // edges at the centres of columns and rows 1 and 3
            dr_put(R[1], 0, .625f, .5f, .5f, .5f, 1);
        } else if (W == 3 && H == 5) {
            dr_put(R[0], 0, .75f, .75f, .5f, .5f, 0);      // left and top edge at the centre of the middle column and row
            dr_put(R[1], 0, .5f, .75f, .5f, .5f, 1);
        } else {
            return 0;
        }
        break;
    case K_D:
        dr_put(R[0], 0, 1.f, .5f, .2f, .44f, 0);          // centre on the right border: the cell is clamped
        dr_put(R[0], 1, .5f, 0.f, .3f, .1f, 1);           // y == 0 is a valid row
        dr_put(R[1], 0, .125f, .125f, .25f, .25f, 2);
        dr_put(R[1], 1, 1.f, 1.f, .3f, .3f, 0);
        break;
    case K_E:
        dr_put(R[0], 0, .40f, .40f, .50f, .50f, 0);
        dr_put(R[0], 1, .56f, .56f, .50f, .50f, 1);
        dr_put(R[0], 2, .50f, .50f, .60f, .60f, 2);
        dr_put(R[1], 0, .60f, .40f, .50f, .50f, 1);
        dr_put(R[1], 1, .45f, .56f, .50f, .50f, 0);
        break;
    case K_F:
        // net 64 x 32 px, window [32, 64): sides 16, 32, 48, 64 (w = h, so the width is the longer side)
        c->cfg.minside = 32;
        c->cfg.maxside = 64;
        dr_put(R[0], 0, .15f, .5f, .25f, .25f, 0);
        dr_put(R[0], 1, .5f, .5f, .5f, .5f, 1);
        dr_put(R[0], 2, .5f, .5f, .75f, .75f, 2);
        dr_put(R[0], 3, .5f, .5f, 1.f, 1.f, 0);
        // w small with h at 32 px (the whole height), and the reverse
        dr_put(R[1], 0, .5f, .5f, .1f, 1.f, 2);
        dr_put(R[1], 1, .3f, .3f, .5f, .1f, 0);
        dr_put(R[1], 2, .7f, .6f, .1f, .6f, 1);
        dr_put(R[1], 3, .8f, .3f, .4f, .5f, 2);
        break;
    case K_G:
        dr_put(R[0], 0, .3f, .3f, .3f, .3f, 0);
        dr_put(R[0], 1, 0.f, .5f, .3f, .3f, 1);           // x == 0: the list ends here
        dr_put(R[0], 2, .7f, .7f, .3f, .3f, 2);           // never read
        dr_put(R[1], 0, .5f, .5f, .44f, .44f, 1);
        dr_put(R[1], 1, 0.f, .2f, .2f, .2f, 2);
        dr_put(R[1], 2, .6f, .3f, .3f, .3f, 0);
        break;
    case K_H:
        c->cfg.max = 4;
        dr_put(R[0], 0, .25f, .25f, .4f, .4f, 0);
        dr_put(R[0], 1, .75f, .25f, .4f, .4f, 1);
        dr_put(R[0], 2, .25f, .75f, .4f, .4f, 2);
        dr_put(R[0], 3, .75f, .75f, .4f, .4f, 0);
        dr_put(R[1], 0, .5f, .5f, .6f, .6f, 1);
        dr_put(R[1], 1, .3f, .3f, .3f, .3f, 2);
        dr_put(R[1], 2, .7f, .3f, .3f, .3f, 0);
        dr_put(R[1], 3, .5f, .8f, .3f, .3f, 1);
        break;
    case K_I:
        dr_put(R[0], 0, .5f, .5f, 0.f, .3f, 1);           // w 0
        dr_put(R[0], 1, .3f, .3f, .2f, .2f, 3);           // class C
        dr_put(R[0], 2, 999999.f, .3f, .2f, .2f, 1);      // what correct_boxes writes
        dr_put(R[0], 3, .4f, .6f, .3f, .3f, -1);          // a negative class
        dr_put(R[0], 4, .4f, .4f, 1.5f, .3f, 0);          // w > 1
        dr_put(R[0], 5, .6f, .6f, .3f, .3f, 1);           // the one valid row
        dr_put(R[1], 0, .3f, 1.5f, .2f, .2f, 0);          // y > 1
        dr_put(R[1], 1, .5f, .5f, .2f, 0.f, 2);           // h 0
        dr_put(R[1], 2, .3f, .3f, .3f, .3f, 2);
        dr_put(R[1], 3, .7f, .7f, .2f, .2f, 1);
        break;
    case K_J:
        // image 0 has no ground truth; image 1 has one, with a single positive (topk 1): T = u < 1
        c->cfg.topk = 1;
        dr_put(R[1], 0, .5f, .5f, .5f, .5f, 0);
        break;
    case K_J2:
        dr_put(R[0], 0, .5f, .5f, .9f, .9f, 1);           // T well above 1
        dr_put(R[0], 1, .32f, .33f, .4f, .4f, 0);
        break;
    case K_K:
    case K_K2:
        c->cfg.bg = 3.25;
        c->cfg.cg = 1.5;
        c->cfg.ta = 1;
        c->cfg.tb = 2;
        c->cfg.topk = 4;
        c->cfg.tmax = kind == K_K ? 1.5 : 0.7;
        c->big_t = 1;
        dr_put(R[0], 0, .4f, .4f, .5f, .5f, 0);
        dr_put(R[0], 1, .71f, .7f, .4f, .3f, 2);
        dr_put(R[1], 0, .5f, .5f, .8f, .7f, 1);
        dr_put(R[1], 1, .2f, .8f, .3f, .3f, 0);
        break;
    case K_B0:
        // tal_beta 0: the metric is the score alone, so a cell whose CIoU is negative is a positive too (u = 0 there)
        c->cfg.bg = 3.25;
        c->cfg.cg = 1.5;
        c->cfg.ta = 1;
        c->cfg.tb = 0;
        c->cfg.topk = 6;
        c->poor = 1;
        dr_put(R[0], 0, .4f, .4f, .5f, .5f, 0);
        dr_put(R[0], 1, .71f, .7f, .4f, .3f, 2);
        dr_put(R[1], 0, .5f, .5f, .8f, .7f, 1);
        dr_put(R[1], 1, .2f, .8f, .3f, .3f, 0);
        break;
    case K_TIE:
        // raw 0 everywhere and ground truths on the grid's axis of symmetry: four cells with the
        // same metric, two ground truths with the same box
        if (!is44) return 0;
        c->cfg.topk = 3;
        c->zero_raw = 1;
        c->no_fd = 1;
        dr_put(R[0], 0, .5f, .5f, .5f, .5f, 0);
        dr_put(R[1], 0, .5f, .5f, .5f, .5f, 0);
        dr_put(R[1], 1, .5f, .5f, .5f, .5f, 1);
        break;
    case K_LOW:
        // ground truths of .2 to .5 cell: the raw tw or th of their positive cell is well below -tmax (.7), so the box is the
        // clamped one and the gradient of that raw value is 0 (log .2 = -1.6, log .5 = -.69)
        c->cfg.ta = 1;
        c->cfg.tb = 2;
        c->cfg.topk = 4;
        c->cfg.tmax = 0.7;
        dr_put(R[0], 0, .43f, .44f, .2f / W, .5f / H, 0);          // tw below -tmax, th near it
        dr_put(R[0], 1, .30f, .70f, .5f / W, .2f / H, 1);          // th below -tmax, tw near it
        dr_put(R[1], 0, .65f, .35f, .15f / W, .15f / H, 2);        // both below
        dr_put(R[1], 1, .55f, .75f, .9f * 2.f / W, .9f * 2.f / H, 0);   // a big one: no clamp involved
        break;
    case K_EDGE:
        // raw tw, th exactly +-tmax (1): the gradient passes at the edge, it is 0 only beyond it. exp(+-1) = 2.718 and .368 cells.
        // No finite differences: a step across the edge sees the clamp.
        c->cfg.ta = 1;
        c->cfg.tb = 2;
        c->cfg.topk = 4;
        c->cfg.tmax = 1;
        c->edge = 1;
        c->no_fd = 1;
        dr_put(R[0], 0, .45f, .50f, 2.718f / W, 2.718f / H, 0);       // + +
        dr_put(R[0], 1, .20f, .22f, .368f / W, .368f / H, 1);         // - -
        dr_put(R[1], 0, .50f, .50f, 2.718f / W, .368f / H, 2);        // + -
        dr_put(R[1], 1, .80f, .70f, .368f / W, 2.718f / H, 0);        // - +
        break;
    case K_SAT:
        // class logits of -20 and +20: the clamp of the score in the loss, p = 2e-9 and 1 - 2e-9. The delta takes the raw
        // (y - p) whatever the clamp, so no finite differences.
        c->cfg.bg = 3.25;
        c->cfg.cg = 1.5;
        c->cfg.topk = 4;
        c->sat = 1;
        c->no_fd = 1;
        dr_put(R[0], 0, .4f, .4f, .5f, .5f, 0);
        dr_put(R[0], 1, .71f, .7f, .4f, .3f, 2);
        dr_put(R[1], 0, .5f, .5f, .8f, .7f, 1);
        dr_put(R[1], 1, .2f, .8f, .3f, .3f, 0);
        break;
    case K_I2:
        // tal_beta 0: a candidate of an accepted row gets a positive whatever its CIoU, and the raw values aim at every row (chase_all),
        // so a row that must be skipped but is not shows in the loss. One clause of the validity test per row, each just outside:
        // h > 1, x > 1, x < 0, y < 0, y > 1 (image 0); w > 1 and the rows of size 0 (image 1). A row of size 0 or less never
        // gets a positive weight (its CIoU is not above 0), so the clauses w > 0 and h > 0 cannot show in the loss.
        c->cfg.ta = 1;
        c->cfg.tb = 0;
        c->cfg.topk = 3;
        c->cfg.bg = 3.25;
        c->cfg.cg = 1.5;
        c->chase_all = 1;
        dr_put(R[0], 0, .5f, .5f, .3f, 1.05f, 0);
        dr_put(R[0], 1, 1.02f, .5f, .3f, .3f, 1);
        dr_put(R[0], 2, -.02f, .5f, .3f, .3f, 2);
        dr_put(R[0], 3, .5f, -.02f, .3f, .3f, 0);
        dr_put(R[0], 4, .6f, .6f, .3f, .3f, 1);                    // the valid one
        dr_put(R[0], 5, .5f, 1.02f, .3f, .3f, 2);
        dr_put(R[1], 0, .3f, .3f, .2f, .2f, 1);                    // valid
        dr_put(R[1], 1, .5f, .5f, 0.f, .3f, 1);
        dr_put(R[1], 2, .5f, .5f, .3f, 0.f, 2);
        dr_put(R[1], 3, .7f, .7f, .2f, .2f, 2);                    // valid
        dr_put(R[1], 4, .4f, .4f, 1.05f, .3f, 0);
        break;
    }
    return 1;
}

// The raw values of the case from the hash. A cell predicts, three times in four, about the nearest
// valid ground truth of its image (its centre within a quarter cell and its size within 30%, so that
// most ground truths get a positive); otherwise anything. Scores are free.
static void dr_raw(dr_case *c, uint32_t seed)
{
    int b, ch, cell, k, W = c->cfg.W, H = c->cfg.H, cells = W * H, C = c->cfg.C;
    for (b = 0; b < 2; ++b) {
        float *raw = c->raw[b];
        for (cell = 0; cell < cells; ++cell) {
            int near = -1;
            double best = 1e30, tgt[4] = {0, 0, 0, 0};
            double u[7];
            uint32_t base = h_hash(seed * 0x9e3779b9U + (uint32_t)(b * 977 + cell) * 0x85ebca6bU + 17U);
            int use_gt;
            for (ch = 0; ch < 7; ++ch) {
                uint32_t hh = h_hash(base + (uint32_t)ch * 0x27d4eb2fU);
                u[ch] = (hh >> 8) * (1.0 / 8388608.0) - 1.0;   // [-1, 1)
            }
            use_gt = c->poor ? (h_hash(base ^ 0xabcdU) & 1) : ((h_hash(base ^ 0xabcdU) & 3) != 0);
            for (k = 0; k < c->cfg.max; ++k) {
                const float *r = c->rows[b] + 5 * k;
                double dx, dy, d;
                if (r[0] == 0) break;
                if (c->chase_all ? !(r[2] > 0 && r[3] > 0) : !(r[2] > 0 && r[2] <= 1 && r[3] > 0 && r[3] <= 1 && r[0] >= 0 && r[0] <= 1 && r[1] >= 0 && r[1] <= 1)) continue;
                dx = ((cell % W + 0.5) / W - r[0]);
                dy = ((cell / W + 0.5) / H - r[1]);
                d = dx * dx + dy * dy;
                if (d < best) {
                    best = d;
                    near = k;
                    tgt[0] = r[0] * W - cell % W + 0.5;      // 2 sigmoid(tx), the centre in cell units
                    tgt[1] = r[1] * H - cell / W + 0.5;
                    tgt[2] = log((double)r[2] * W);
                    tgt[3] = log((double)r[3] * H);
                }
            }
            for (ch = 0; ch < 4 + C; ++ch) {
                double v;
                if (ch < 4 && near >= 0 && use_gt) {
                    if (ch < 2) {
                        double sg = tgt[ch] / 2 + 0.12 * u[ch];
                        sg = sg < 0.08 ? 0.08 : (sg > 0.92 ? 0.92 : sg);
                        v = log(sg / (1 - sg));
                    } else {
                        v = tgt[ch] + 0.3 * u[ch];
                    }
                } else if (ch < 2) v = 1.5 * u[ch];
                else if (ch < 4) v = 0.7 * u[ch];
                else v = 3 * u[ch];
                if (c->big_t && (ch == 2 || ch == 3) && (h_hash(base + (uint32_t)ch) & 3) == 0) v += 2.2;
                if (c->edge && (ch == 2 || ch == 3)) v = ((h_hash(base + (uint32_t)ch * 0x1b873593U) >> 7) & 1) ? c->cfg.tmax : -c->cfg.tmax;
                if (c->sat && ch >= 4) {
                    uint32_t pick = h_hash(base + (uint32_t)ch * 0x2545f491U) % 3U;
                    if (pick == 0) v = -20;
                    if (pick == 1) v = 20;
                }
                raw[ch * cells + cell] = c->zero_raw ? 0.0f : (float)v;
            }
        }
    }
}

// the oracle on both images; 0 when the case is ambiguous
static int dr_oracle_all(const dr_case *c, oa *A, const char **why)
{
    oc o = or_config(&c->cfg);
    int b, k, n = (4 + c->cfg.C) * c->cfg.W * c->cfg.H;
    double raw[DR_RAWMAX];
    for (b = 0; b < c->cfg.batch; ++b) {
        for (k = 0; k < n; ++k) raw[k] = c->raw[b][k];
        if (!or_assign(&o, raw, c->rows[b], &A[b], why)) return 0;
    }
    return 1;
}

// A case of `kind` on the grid whose decisions are all clear: the raw values are drawn again until
// they are. Returns the number of draws, 0 when the kind is not defined on the grid, -1 when no draw works.
static int dr_make_px(int kind, int W, int H, int wpx, int hpx, int sw, int sh, dr_case *c, oa *A)
{
    int seed;
    const char *why = "";
    if (!dr_kind(kind, W, H, c)) return 0;
    c->cfg.wpx = wpx;
    c->cfg.hpx = hpx;
    c->cfg.sw = sw;
    c->cfg.sh = sh;
    for (seed = 1; seed <= 400; ++seed) {
        dr_raw(c, (uint32_t)(seed + 1000 * kind));
        if (dr_oracle_all(c, A, &why)) {
            int b, g, cell, all = 1;
            if (kind != K_E && kind != K_TIE && kind != K_EDGE) {
                for (b = 0; b < c->cfg.batch; ++b) {
                    for (g = 0; g < A[b].n; ++g) {
                        int owns = 0;
                        for (cell = 0; cell < c->cfg.W * c->cfg.H; ++cell) owns |= A[b].owner[cell] == g;
                        all &= owns;
                    }
                }
            }
            if (all) return seed;
            why = "a ground truth without a positive";
        }
    }
    printf("  no unambiguous draw for %s: %s\n", c->name, why);
    return -1;
}

static int dr_make(int kind, int W, int H, dr_case *c, oa *A)
{
    return dr_make_px(kind, W, H, 64, 32, 0, 0, c, A);
}

// ---------------------------------------------------------------- running a case on a net
typedef struct {
    int n;                // batch * outputs
    float cost;           // *l.cost of the layer
    uint32_t cost_bits;   // its bit pattern, copied from memory: -Ofast on clang folds a finiteness test of a float that is later used in
                          // arithmetic or printed (it assumes no NaN), so a NaN or infinite cost is tested on these bits
    float *out, *delta;   // copies of l.output and l.delta (host)
} dr_run;

static void dr_run_free(dr_run *r)
{
    free(r->out);
    free(r->delta);
    r->out = r->delta = 0;
}

static int dr_bits_finite(uint32_t b)
{
    return (b & 0x7f800000U) != 0x7f800000U;
}

static layer *dr_head(network *net)
{
    return &net->layers[net->n - 1];
}

static void dr_set_truth(network *net, const dr_cfg *c, float rows[2][5 * DR_MAXROWS])
{
    int b;
    memset(net->truth, 0, (size_t)net->truths * net->batch * sizeof(float));
    for (b = 0; b < net->batch; ++b) memcpy(net->truth + (size_t)b * net->truths, rows[b], 5 * (size_t)c->max * sizeof(float));
}

static dr_run dr_copy_run(network *net)
{
    dr_run r;
    layer *l = dr_head(net);
    r.n = l->batch * l->outputs;
    r.cost = l->cost[0];
    memcpy(&r.cost_bits, l->cost, sizeof r.cost_bits);
    r.out = malloc((size_t)r.n * sizeof(float));
    r.delta = malloc((size_t)r.n * sizeof(float));
    memcpy(r.out, l->output, (size_t)r.n * sizeof(float));
    memcpy(r.delta, l->delta, (size_t)r.n * sizeof(float));
    return r;
}

// feed the case, train = 1, forward
static dr_run dr_forward(network *net, const dr_case *cs)
{
    dr_case copy = *cs;
    {
        int b, n = (4 + cs->cfg.C) * cs->cfg.W * cs->cfg.H;
        float *both = malloc((size_t)n * net->batch * sizeof(float));
        for (b = 0; b < net->batch; ++b) memcpy(both + (size_t)b * n, copy.raw[b], (size_t)n * sizeof(float));
        dr_feed(net, &cs->cfg, both, net->batch);
        free(both);
    }
    dr_set_truth(net, &cs->cfg, copy.rows);
    net->train = 1;
    forward_network(net);
    return dr_copy_run(net);
}

// the expected output of the layer for one raw value: sigmoid on planes 0, 1 and 4.., raw on 2, 3
static double dr_expect_out(int ch, double raw)
{
    return (ch == 2 || ch == 3) ? raw : or_sig(raw);
}

// the layer's run against the oracle: output, cost and every delta entry
static void dr_check_oracle(int sec, const char *label, const dr_case *cs, const oa *A, const dr_run *r, double *worst_cost, double *worst_delta)
{
    oc o = or_config(&cs->cfg);
    int b, k, n = (4 + cs->cfg.C) * cs->cfg.W * cs->cfg.H, bad_out = 0, bad_delta = 0, first_bad = -1;
    double cost = 0, raw[DR_RAWMAX], ref[DR_RAWMAX];
    for (b = 0; b < cs->cfg.batch; ++b) {
        for (k = 0; k < n; ++k) raw[k] = cs->raw[b][k];
        cost += or_loss(&o, raw, &A[b]);
        or_delta(&o, raw, &A[b], ref);
        for (k = 0; k < n; ++k) {
            double e = fabs((double)r->delta[(size_t)b * n + k] - ref[k]);
            double tol = 1e-4 * (fabs(ref[k]) > 1 ? fabs(ref[k]) : 1);
            if (!h_finite(r->delta[(size_t)b * n + k]) || e > tol) {
                if (first_bad < 0) first_bad = b * n + k;
                ++bad_delta;
            }
            if (worst_delta && e > *worst_delta) *worst_delta = e;
            if (fabs((double)r->out[(size_t)b * n + k] - dr_expect_out(k / (cs->cfg.W * cs->cfg.H), raw[k])) > 1e-5) ++bad_out;
        }
    }
    DR_CHECK(sec, bad_out == 0, "%s: %d of %d output values differ from the sigmoid or raw value of the contract", label, bad_out, n * cs->cfg.batch);
    DR_CHECK(sec, dr_bits_finite(r->cost_bits) && dr_close(r->cost, cost, 1e-4), "%s: *l.cost %.7g, oracle %.7g", label, r->cost, cost);
    DR_CHECK(sec, bad_delta == 0, "%s: %d of %d delta entries differ from the oracle (the first at %d: %.6g, oracle %.6g)", label, bad_delta, n * cs->cfg.batch, first_bad,
             first_bad >= 0 ? (double)r->delta[first_bad] : 0.0, 0.0);
    if (worst_cost) {
        double e = fabs((double)r->cost - cost) / (fabs(cost) > 1 ? fabs(cost) : 1);
        if (e > *worst_cost) *worst_cost = e;
    }
}

// l.delta against minus central differences of the oracle loss, over every raw entry
static void dr_check_fd(const char *label, const dr_case *cs, const oa *A, const dr_run *r, double *worst)
{
    oc o = or_config(&cs->cfg);
    int b, k, n = (4 + cs->cfg.C) * cs->cfg.W * cs->cfg.H, bad = 0, first_bad = -1;
    double raw[DR_RAWMAX];
    const double step = 1e-5;
    for (b = 0; b < cs->cfg.batch; ++b) {
        for (k = 0; k < n; ++k) raw[k] = cs->raw[b][k];
        for (k = 0; k < n; ++k) {
            double fd, lp, lm, e, tol;
            raw[k] += step;
            lp = or_loss(&o, raw, &A[b]);
            raw[k] -= 2 * step;
            lm = or_loss(&o, raw, &A[b]);
            raw[k] += step;
            fd = -(lp - lm) / (2 * step);
            e = fabs((double)r->delta[(size_t)b * n + k] - fd);
            tol = 1e-3 * (fabs(fd) > 1 ? fabs(fd) : 1);
            if (e > *worst) *worst = e;
            if (!h_finite(r->delta[(size_t)b * n + k]) || e > tol) {
                if (first_bad < 0) first_bad = b * n + k;
                ++bad;
            }
        }
    }
    DR_CHECK(S_FD, bad == 0, "%s: %d of %d delta entries differ from the central differences (the first at %d: %.6g)", label, bad, n * cs->cfg.batch, first_bad,
             first_bad >= 0 ? (double)r->delta[first_bad] : 0.0);
}

static int dr_ncand(const oa *A, int g, int cells)
{
    int cell, n = 0;
    for (cell = 0; cell < cells; ++cell) n += A->cand[g][cell];
    return n;
}

// positives whose u is 0, i.e. whose CIoU is negative (they exist only at tal_beta 0)
static int dr_nzero_u(const oa *A, int cells)
{
    int cell, n = 0;
    for (cell = 0; cell < cells; ++cell) n += A->owner[cell] >= 0 && A->u[A->owner[cell]][cell] == 0;
    return n;
}

// positives (both images) whose raw value on `plane` (-1: the plane of the class of the ground truth that owns the cell)
// satisfies `mode`: 0 below -tmax, 1 equal to +tmax, 2 equal to -tmax, 3 equal to -20
static int dr_count_raw(const dr_case *cs, const oa *A, int plane, int mode)
{
    int b, cell, n = 0, cells = cs->cfg.W * cs->cfg.H;
    for (b = 0; b < cs->cfg.batch; ++b) {
        for (cell = 0; cell < cells; ++cell) {
            int g = A[b].owner[cell], pl = plane;
            double r;
            if (g < 0) continue;
            if (pl < 0) pl = 4 + A[b].cls[g];
            r = cs->raw[b][pl * cells + cell];
            if (mode == 0) n += r < -cs->cfg.tmax;
            if (mode == 1) n += r == cs->cfg.tmax;
            if (mode == 2) n += r == -cs->cfg.tmax;
            if (mode == 3) n += r == -20;
        }
    }
    return n;
}

#ifdef GPU
// CPU run against GPU run: output, cost, delta within 1e-4
static void dr_check_same(int sec, const char *label, const dr_run *a, const dr_run *b)
{
    int k, bad_out = 0, bad_delta = 0;
    for (k = 0; k < a->n; ++k) {
        if (!dr_close(b->out[k], a->out[k], 1e-4)) ++bad_out;
        if (!dr_close(b->delta[k], a->delta[k], 1e-4)) ++bad_delta;
    }
    DR_CHECK(sec, bad_out == 0, "%s: %d of %d output values differ between the two runs", label, bad_out, a->n);
    DR_CHECK(sec, dr_close(b->cost, a->cost, 1e-4), "%s: *l.cost %.7g against %.7g", label, b->cost, a->cost);
    DR_CHECK(sec, bad_delta == 0, "%s: %d of %d delta entries differ between the two runs", label, bad_delta, a->n);
}
#endif

#ifdef GPU
// the delta the layer pushed to the device equals the host delta
static void dr_check_delta_gpu(int sec, const char *label, network *net)
{
    layer *l = dr_head(net);
    int n = l->batch * l->outputs, k, bad = 0;
    float *tmp = malloc((size_t)n * sizeof(float));
    cuda_pull_array(l->delta_gpu, tmp, n);
    for (k = 0; k < n; ++k) {
        if (!dr_close(tmp[k], l->delta[k], 1e-6)) ++bad;
    }
    DR_CHECK(sec, bad == 0, "%s: delta_gpu differs from l.delta in %d of %d entries", label, bad, n);
    free(tmp);
}
#endif

// ---------------------------------------------------------------- loss, hand, fd, gpu: the cases
static void dr_cases(void)
{
    static const int grids[2][2] = {{4, 4}, {3, 5}};
    int kind, gi, e_later = 0, e_earlier = 0, e_conf = 0;
    printf("loss, fd (and gpu): %d kinds on 4x4 and 3x5, batch 2, C 3\n", K_N);
    for (kind = 0; kind < K_N; ++kind) {
        for (gi = 0; gi < 2; ++gi) {
            int W = grids[gi][0], H = grids[gi][1], draws, b, cells = W * H;
            static dr_case cs;
            static oa A[2];
            network *net;
            dr_run run;
            double wc = 0, wd = 0, wfd = 0;
            draws = dr_make(kind, W, H, &cs, A);
            if (draws == 0) continue;
            if (draws < 0) {
                DR_CHECK(S_LOSS, 0, "%s: no draw of the raw values keeps every decision clear of rounding", cs.name);
                continue;
            }
            net = dr_open(&cs.cfg, -1);
            run = dr_forward(net, &cs);
            dr_check_oracle(S_LOSS, cs.name, &cs, A, &run, &wc, &wd);
            if (!cs.no_fd) dr_check_fd(cs.name, &cs, A, &run, &wfd);
            printf("  %-22s draw %3d  positives %2d/%2d  T %.3f/%.3f  candidates of gt0 %2d/%2d  max |dcost| %.1e  max |ddelta| %.1e  fd %s%.1e\n", cs.name, draws, A[0].npos,
                   A[1].npos, A[0].T, A[1].T, A[0].n ? dr_ncand(&A[0], 0, cells) : 0, A[1].n ? dr_ncand(&A[1], 0, cells) : 0, wc, wd, cs.no_fd ? "n/a " : "", cs.no_fd ? 0.0 : wfd);
            // the case does what it was written to do
            switch (kind) {
            case K_A10: DR_CHECK(S_LOSS, A[0].npos == 10 && A[1].npos >= 10, "%s: %d positives in image 0, expected topk = 10", cs.name, A[0].npos); break;
            case K_A3: DR_CHECK(S_LOSS, A[0].npos == 3 && A[1].npos == 3, "%s: %d and %d positives, expected topk = 3", cs.name, A[0].npos, A[1].npos); break;
            case K_B: DR_CHECK(S_LOSS, A[0].n == 3 && A[1].n == 3 && dr_ncand(&A[0], 0, cells) == 1, "%s: %d and %d ground truths, gt0 has %d candidates (1 expected)", cs.name, A[0].n, A[1].n, dr_ncand(&A[0], 0, cells)); break;
            case K_C:
                DR_CHECK(S_LOSS, dr_ncand(&A[0], 0, cells) == (W == 4 ? 1 : 2) && dr_ncand(&A[1], 0, cells) == 2, "%s: candidates %d and %d", cs.name, dr_ncand(&A[0], 0, cells), dr_ncand(&A[1], 0, cells));
                break;
            case K_E: e_later += A[0].later_wins + A[1].later_wins; e_earlier += A[0].earlier_wins + A[1].earlier_wins; e_conf += A[0].nconf + A[1].nconf; break;
            case K_F: DR_CHECK(S_LOSS, A[0].n == 2 && A[1].n == 2, "%s: %d and %d eligible ground truths, expected 2 and 2", cs.name, A[0].n, A[1].n); break;
            case K_G: DR_CHECK(S_LOSS, A[0].n == 1 && A[1].n == 1, "%s: %d and %d ground truths before the terminator, expected 1 and 1", cs.name, A[0].n, A[1].n); break;
            case K_H: DR_CHECK(S_LOSS, A[0].n == 4 && A[1].n == 4, "%s: %d and %d ground truths, expected 4 and 4", cs.name, A[0].n, A[1].n); break;
            case K_I: DR_CHECK(S_LOSS, A[0].n == 1 && A[1].n == 2, "%s: %d and %d valid rows, expected 1 and 2", cs.name, A[0].n, A[1].n); break;
            case K_J: DR_CHECK(S_LOSS, A[0].n == 0 && A[0].T == 0 && A[1].T > 0.05 && A[1].T < 0.9, "%s: T %.3f and %.3f, expected 0 and a value in (.05, .9)", cs.name, A[0].T, A[1].T); break;
            case K_J2: DR_CHECK(S_LOSS, A[0].T > 1.2 && A[1].n == 0, "%s: T %.3f and %.3f, expected one above 1.2 and 0", cs.name, A[0].T, A[1].T); break;
            case K_B0: DR_CHECK(S_LOSS, dr_nzero_u(&A[0], cells) + dr_nzero_u(&A[1], cells) >= 2, "%s: %d positives with a CIoU below 0 (at least 2 needed)", cs.name, dr_nzero_u(&A[0], cells) + dr_nzero_u(&A[1], cells)); break;
            case K_TIE: DR_CHECK(S_LOSS, A[0].npos == 3 && A[1].npos == 3, "%s: %d and %d positives, expected 3 and 3", cs.name, A[0].npos, A[1].npos); break;
            case K_LOW:
                DR_CHECK(S_LOSS, dr_count_raw(&cs, A, 2, 0) >= 2 && dr_count_raw(&cs, A, 3, 0) >= 2, "%s: %d positives with raw tw below -tmax and %d with raw th (at least 2 each needed)", cs.name,
                         dr_count_raw(&cs, A, 2, 0), dr_count_raw(&cs, A, 3, 0));
                break;
            case K_EDGE:
                DR_CHECK(S_LOSS, dr_count_raw(&cs, A, 2, 1) >= 1 && dr_count_raw(&cs, A, 2, 2) >= 1 && dr_count_raw(&cs, A, 3, 1) >= 1 && dr_count_raw(&cs, A, 3, 2) >= 1,
                         "%s: positives with raw tw = +tmax %d, tw = -tmax %d, th = +tmax %d, th = -tmax %d (at least 1 each needed)", cs.name, dr_count_raw(&cs, A, 2, 1), dr_count_raw(&cs, A, 2, 2),
                         dr_count_raw(&cs, A, 3, 1), dr_count_raw(&cs, A, 3, 2));
                break;
            case K_SAT: DR_CHECK(S_LOSS, dr_count_raw(&cs, A, -1, 3) >= 1, "%s: %d positives whose class logit is -20 (at least 1 needed)", cs.name, dr_count_raw(&cs, A, -1, 3)); break;
            case K_I2: DR_CHECK(S_LOSS, A[0].n == 1 && A[1].n == 2, "%s: %d and %d valid rows, expected 1 and 2", cs.name, A[0].n, A[1].n); break;
            default: break;
            }
            (void)b;
#ifdef GPU
            {
                network *gnet = dr_open(&cs.cfg, 0);
                dr_run grun = dr_forward(gnet, &cs);
                dr_check_same(S_GPU, cs.name, &run, &grun);
                dr_check_delta_gpu(S_GPU, cs.name, gnet);
                dr_run_free(&grun);
                free_network(gnet);
            }
#endif
            dr_run_free(&run);
            free_network(net);
        }
    }
    DR_CHECK(S_LOSS, e_conf >= 4 && e_later >= 1 && e_earlier >= 1, "e-compete: %d conflicts, a later ground truth won %d, an earlier one %d (both outcomes needed)", e_conf, e_later, e_earlier);
    printf("  e-compete: %d conflicting cells, a later ground truth won %d of them, an earlier one %d\n", e_conf, e_later, e_earlier);
}

// the hand case: 2x2 grid, C 1, one ground truth equal to the box of cell (0, 0) at raw 0
static void dr_hand(int gpu)
{
    dr_cfg cfg = dr_cfg_default(2, 2);
    network *net;
    layer *l;
    int k, b = 1;
    float raw[5 * 4];
    dr_case cs;
    memset(&cs, 0, sizeof cs);
    cfg.batch = 1;
    cfg.wpx = cfg.hpx = 32;
    cfg.C = 1;
    cfg.max = 2;
    cs.cfg = cfg;
    dr_put(cs.rows[0], 0, .25f, .25f, .5f, .5f, 0);
    net = dr_open(&cfg, gpu);
    memset(raw, 0, sizeof raw);
    dr_feed(net, &cfg, raw, 1);
    dr_set_truth(net, &cfg, cs.rows);
    net->train = 1;
    forward_network(net);
    l = dr_head(net);
    DR_CHECK(S_HAND, fabs((double)l->cost[0] - 1.386294) <= 1e-4, "*l.cost %.7f, expected 0.5 * 4 ln 2 = 1.386294", l->cost[0]);
    for (k = 0; k < 4; ++k) {
        float want = k == 0 ? 0.25f : -0.25f;
        DR_CHECK(S_HAND, fabs((double)l->delta[4 * 4 + k] - want) <= 1e-5, "class delta of cell %d: %.6f, expected %.2f", k, l->delta[4 * 4 + k], want);
    }
    for (k = 0; k < 4 * 4; ++k) b &= h_finite(l->delta[k]);
    DR_CHECK(S_HAND, b, "a box delta is not finite");
    printf("  %s: *l.cost %.6f (hand 1.386294), class deltas %+.4f %+.4f %+.4f %+.4f\n", gpu < 0 ? "cpu" : "gpu", l->cost[0], l->delta[16], l->delta[17], l->delta[18], l->delta[19]);
    free_network(net);
}

// ---------------------------------------------------------------- refused (children forked first)
typedef struct {
    const char *name, *message;
    char out[2048];
    int status;
} dr_child;

#define DR_HEAD_NET "[net]\nbatch=1\nheight=8\nwidth=8\nchannels=3\n\n"
// a convolution of `f` filters into [detect] with `keys`; the cfg of a refusal
static void dr_refusal_cfg(char *buf, size_t n, int filters, const char *keys)
{
    snprintf(buf, n, DR_HEAD_NET "[convolutional]\nfilters=%d\nsize=1\nstride=2\nactivation=linear\n\n[detect]\n%s\n", filters, keys);
}

static dr_child dr_children[16];
static int dr_nchildren;

static void dr_spawn(const char *name, const char *message, const char *cfg_text)
{
    char path[64];
    int fds[2];
    pid_t pid;
    dr_child *c = &dr_children[dr_nchildren++];
    c->name = name;
    c->message = message;
    c->out[0] = 0;
    snprintf(path, sizeof path, "obj/detectref.refuse%d.cfg", dr_nchildren);
    dr_write(path, cfg_text);
    if (pipe(fds) != 0) {
        printf("  cannot make a pipe\n");
        exit(2);
    }
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid < 0) {
        printf("  cannot fork\n");
        exit(2);
    }
    if (pid == 0) {
        struct rlimit nocore = {0, 0};
        setrlimit(RLIMIT_CORE, &nocore);
        close(fds[0]);
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        close(fds[1]);
        gpu_index = -1;
        parse_network_cfg(path);
        fflush(stdout);
        fflush(stderr);
        _exit(0);   // the parse returned: nothing refused
    }
    close(fds[1]);
    {
        size_t used = 0;
        ssize_t got;
        while ((got = read(fds[0], c->out + used, sizeof c->out - 1 - used)) > 0) {
            used += (size_t)got;
            if (used >= sizeof c->out - 1) break;
        }
        c->out[used] = 0;
    }
    close(fds[0]);
    waitpid(pid, &c->status, 0);
    remove(path);
}

static void dr_spawn_all(void)
{
    char buf[1024];
    dr_refusal_cfg(buf, sizeof buf, 6, "classes=3");
    dr_spawn("channels", "[detect]: input must have 4 + classes channels", buf);
    dr_refusal_cfg(buf, sizeof buf, 4, "classes=0");
    dr_spawn("classes", "[detect]: classes must be positive", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\nmax=0");
    dr_spawn("max", "[detect]: max must be positive", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\ntopk=0");
    dr_spawn("topk", "[detect]: topk must be positive", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\ntmax=0");
    dr_spawn("tmax", "[detect]: tmax must be positive", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\nbox_gain=-1");
    dr_spawn("box_gain", "[detect]: gains and tal exponents must not be negative", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\ncls_gain=-.5");
    dr_spawn("cls_gain", "[detect]: gains and tal exponents must not be negative", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\ntal_alpha=-1");
    dr_spawn("tal_alpha", "[detect]: gains and tal exponents must not be negative", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\ntal_beta=-2");
    dr_spawn("tal_beta", "[detect]: gains and tal exponents must not be negative", buf);
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\nmin_side=32\nmax_side=32");
    dr_spawn("window", "[detect]: max_side must exceed min_side", buf);
    snprintf(buf, sizeof buf, DR_HEAD_NET "[convolutional]\nfilters=7\nsize=1\nstride=2\nactivation=linear\n\n[detect]\nclasses=3\n\n[route]\nlayers=0\n\n"
             "[convolutional]\nfilters=6\nsize=1\nstride=1\nactivation=linear\n\n[detect]\nclasses=2\n");
    dr_spawn("classes differ", "[detect]: layers disagree on classes", buf);
}

static void dr_report_refused(void)
{
    int k;
    for (k = 0; k < dr_nchildren; ++k) {
        dr_child *c = &dr_children[k];
        int died = WIFSIGNALED(c->status) || (WIFEXITED(c->status) && WEXITSTATUS(c->status) != 0);
        int said = strstr(c->out, c->message) != 0;
        DR_CHECK(S_REFUSED, died, "%s: the parse did not abort", c->name);
        DR_CHECK(S_REFUSED, said, "%s: the message \"%s\" was not printed", c->name, c->message);
        printf("  %-14s %s%s\n", c->name, died ? "aborts" : "DID NOT ABORT", said ? ", message printed" : ", MESSAGE MISSING");
    }
}

// the same cfgs with one value moved to the boundary or beyond: they must parse (in the parent)
static void dr_accepted(void)
{
    char buf[1024];
    network *net;
    dr_refusal_cfg(buf, sizeof buf, 7, "classes=3\nbox_gain=0\ncls_gain=0\ntal_alpha=0\ntal_beta=0\nmin_side=31\nmax_side=32\ntmax=.001\ntopk=1\nmax=1");
    dr_write("obj/detectref.ok.cfg", buf);
    net = dr_parse("obj/detectref.ok.cfg", -1);
    DR_CHECK(S_REFUSED, net->layers[1].type == DETECT && net->layers[1].box_gain == 0 && net->layers[1].tal_beta == 0 && net->layers[1].topk == 1 && net->layers[1].max_boxes == 1,
             "gains and exponents of 0, topk 1, max 1 and a window of 1 px parse");
    printf("  zero gains and exponents, topk 1, max 1, a window of 1 px: parse\n");
    free_network(net);
    remove("obj/detectref.ok.cfg");
}

// ---------------------------------------------------------------- parse
static void dr_check_keys(const char *what, const layer *l, int classes, int max, float jitter, int random, int topk, float ta, float tb, float bg, float cg, float tmax, float minside, float maxside)
{
    DR_CHECK(S_PARSE, l->type == DETECT, "%s: type %d", what, l->type);
    DR_CHECK(S_PARSE, l->classes == classes, "%s: classes %d, expected %d", what, l->classes, classes);
    DR_CHECK(S_PARSE, l->max_boxes == max, "%s: max_boxes %d, expected %d", what, l->max_boxes, max);
    DR_CHECK(S_PARSE, l->truths == 5 * max, "%s: truths %d, expected %d", what, l->truths, 5 * max);
    DR_CHECK(S_PARSE, fabs(l->jitter - jitter) < 1e-6, "%s: jitter %g, expected %g", what, l->jitter, jitter);
    DR_CHECK(S_PARSE, l->random == random, "%s: random %d, expected %d", what, l->random, random);
    DR_CHECK(S_PARSE, l->topk == topk, "%s: topk %d, expected %d", what, l->topk, topk);
    DR_CHECK(S_PARSE, l->tal_alpha == ta, "%s: tal_alpha %g, expected %g", what, l->tal_alpha, ta);
    DR_CHECK(S_PARSE, l->tal_beta == tb, "%s: tal_beta %g, expected %g", what, l->tal_beta, tb);
    DR_CHECK(S_PARSE, l->box_gain == bg, "%s: box_gain %g, expected %g", what, l->box_gain, bg);
    DR_CHECK(S_PARSE, l->cls_gain == cg, "%s: cls_gain %g, expected %g", what, l->cls_gain, cg);
    DR_CHECK(S_PARSE, l->tmax == tmax, "%s: tmax %g, expected %g", what, l->tmax, tmax);
    DR_CHECK(S_PARSE, l->min_side == minside, "%s: min_side %g, expected %g", what, l->min_side, minside);
    DR_CHECK(S_PARSE, l->max_side == maxside, "%s: max_side %g, expected %g", what, l->max_side, maxside);
}

static void dr_check_shape(const char *what, const layer *l, int w, int h, int c, int batch)
{
    int outputs = c * w * h;
    DR_CHECK(S_PARSE, l->w == w && l->h == h && l->c == c, "%s: w, h, c = %d, %d, %d, expected %d, %d, %d", what, l->w, l->h, l->c, w, h, c);
    DR_CHECK(S_PARSE, l->out_w == w && l->out_h == h && l->out_c == c, "%s: out_w, out_h, out_c = %d, %d, %d, expected %d, %d, %d", what, l->out_w, l->out_h, l->out_c, w, h, c);
    DR_CHECK(S_PARSE, l->outputs == outputs && l->inputs == outputs, "%s: outputs %d, inputs %d, expected %d", what, l->outputs, l->inputs, outputs);
    DR_CHECK(S_PARSE, l->batch == batch, "%s: batch %d, expected %d", what, l->batch, batch);
    DR_CHECK(S_PARSE, l->output && l->delta && l->cost, "%s: output, delta or cost not allocated", what);
}

static void dr_parse_section(void)
{
    network *net, *net2;
    layer *l;
    layer_tensor t[LAYER_TENSOR_MAX];
    size_t total = 0;
    float *w;
    int k;
    DR_CHECK(S_PARSE, DETECT == 31 && LAYERNORM == 30, "DETECT = %d, LAYERNORM = %d, expected 31 and 30", (int)DETECT, (int)LAYERNORM);
    printf("  DETECT = %d, LAYERNORM = %d\n", (int)DETECT, (int)LAYERNORM);

    // every key set: tests/cfg/detect_head.cfg
    net = dr_parse("tests/cfg/detect_head.cfg", -1);
    l = &net->layers[1];
    dr_check_shape("detect_head.cfg", l, 4, 4, 9, 2);
    dr_check_keys("detect_head.cfg", l, 5, 7, .35f, 1, 6, .75f, 4.5f, 6.25f, .125f, 4.5f, 8.f, 96.f);
    DR_CHECK(S_PARSE, net->truths == 35 && l->truth_stride == 35 && l->truth_offset == 0 && net->truth_blocks == 1, "detect_head.cfg: truths %d, stride %d, offset %d, blocks %d, expected 35, 35, 0, 1", net->truths,
             l->truth_stride, l->truth_offset, net->truth_blocks);
    DR_CHECK(S_PARSE, !strcmp(get_layer_string(DETECT), "detect") && !strcmp(get_layer_string(l->type), "detect"), "get_layer_string(DETECT) is \"%s\", expected \"detect\"", get_layer_string(DETECT));
    DR_CHECK(S_PARSE, layer_tensors(l, t, LAYER_TENSOR_MAX) == 0, "a [detect] layer lists saved tensors");
    // save and load: the weights file holds the convolution and nothing of the head
    h_save(net, "obj/detectref.save.w");
    w = h_read_weights(net, "obj/detectref.save.w", &total);
    DR_CHECK(S_PARSE, w != 0 && total == 9 + 9 * 3, "the weights file is not the header plus the convolution's %d floats", 9 + 9 * 3);
    net2 = dr_parse("tests/cfg/detect_head.cfg", -1);
    h_load_weights(net2, "obj/detectref.save.w");
    k = w != 0 && memcmp(net2->layers[0].weights, net->layers[0].weights, 27 * sizeof(float)) == 0 && memcmp(net2->layers[0].biases, net->layers[0].biases, 9 * sizeof(float)) == 0;
    DR_CHECK(S_PARSE, k, "load_weights does not give back the saved convolution");
    free(w);
    remove("obj/detectref.save.w");
    free_network(net2);
    free_network(net);
    printf("  detect_head.cfg: w, h, c, outputs, inputs, truths = 5 * max, every key, layer string, 0 tensors, save and load\n");

    // defaults: no key at all (classes 80 needs 84 channels)
    {
        char buf[512];
        snprintf(buf, sizeof buf, DR_HEAD_NET "[convolutional]\nfilters=84\nsize=1\nstride=2\nactivation=linear\n\n[detect]\n");
        dr_write("obj/detectref.default.cfg", buf);
        net = dr_parse("obj/detectref.default.cfg", -1);
        remove("obj/detectref.default.cfg");
        dr_check_shape("defaults", &net->layers[1], 4, 4, 84, 1);
        dr_check_keys("defaults", &net->layers[1], 80, 90, .2f, 0, 10, .5f, 6.f, 7.5f, .5f, 6.f, 0.f, 1e9f);
        DR_CHECK(S_PARSE, net->truths == 450, "defaults: truths %d, expected 450", net->truths);
        free_network(net);
        printf("  defaults: classes 80, max 90, truths 450, jitter .2, random 0, topk 10, tal .5 and 6, gains 7.5 and .5, tmax 6, window [0, 1e9)\n");
    }

    // a layer built outside the parser reads its own row
    {
        layer c = make_detect_layer(2, 4, 4, 3, 7);
        dr_check_shape("make_detect_layer", &c, 4, 4, 7, 2);
        dr_check_keys("make_detect_layer", &c, 3, 7, .2f, 0, 10, .5f, 6.f, 7.5f, .5f, 6.f, 0.f, 1e9f);
        DR_CHECK(S_PARSE, c.truth_stride == 35 && c.truth_offset == 0, "make_detect_layer: truth_stride %d, truth_offset %d, expected 35, 0", c.truth_stride, c.truth_offset);
        DR_CHECK(S_PARSE, c.forward == forward_detect_layer && c.backward == backward_detect_layer, "make_detect_layer: forward and backward are not set");
        free_layer(c);
        c = make_detect_layer(1, 3, 5, 2, 4);
        dr_check_shape("make_detect_layer 3 x 5", &c, 3, 5, 6, 1);
        free_layer(c);
        printf("  make_detect_layer(2, 4, 4, 3, 7): shape, defaults, truths 35, its own row; make_detect_layer(1, 3, 5, 2, 4): a grid that is not square\n");
    }

    // the truth layout of the multi-head cfgs
    {
        static const int off[3] = {0, 30, 60};
        int i;
        net = dr_parse("tests/cfg/truth_detect.cfg", -1);
        for (i = 0; i < 3; ++i) {
            l = &net->layers[1 + 3 * i];
            DR_CHECK(S_PARSE, l->type == DETECT && l->truth_block == i && l->truth_offset == off[i] && l->truth_stride == 90, "truth_detect.cfg head %d: block %d, offset %d, stride %d, expected %d, %d, 90", i,
                     l->truth_block, l->truth_offset, l->truth_stride, i, off[i]);
        }
        DR_CHECK(S_PARSE, net->truths == 90 && net->truth_blocks == 3 && net->truth_gather_n == 0 && net->truth_gather == 0, "truth_detect.cfg: truths %d, blocks %d, scratch %d, expected 90, 3, 0", net->truths,
                 net->truth_blocks, net->truth_gather_n);
        free_network(net);
        net = dr_parse("tests/cfg/detect_levels.cfg", -1);
        for (i = 0; i < 3; ++i) {
            l = &net->layers[1 + 3 * i];
            DR_CHECK(S_PARSE, l->type == DETECT && l->truth_offset == 0 && l->truth_stride == 30, "detect_levels.cfg head %d: offset %d, stride %d, expected 0, 30", i, l->truth_offset, l->truth_stride);
        }
        DR_CHECK(S_PARSE, net->truths == 30 && net->truth_blocks == 1 && net->truth_gather_n == 0, "detect_levels.cfg: truths %d, blocks %d, scratch %d, expected 30, 1, 0", net->truths, net->truth_blocks,
                 net->truth_gather_n);
        DR_CHECK(S_PARSE, net->layers[1].w == 16 && net->layers[4].w == 8 && net->layers[7].w == 4 && net->layers[1].min_side == 0 && net->layers[1].max_side == 32 && net->layers[4].min_side == 32 &&
                              net->layers[4].max_side == 64 && net->layers[7].min_side == 64 && net->layers[7].max_side == 1e9f,
                 "detect_levels.cfg: grids or windows are not 16, 8, 4 and [0, 32), [32, 64), [64, 1e9)");
        free_network(net);
        printf("  truth_detect.cfg: offsets 0, 30, 60, stride 90, truths 90, 3 blocks; detect_levels.cfg: offset 0, stride 30, truths 30, 1 block, 3 windows\n");
    }
}

// ---------------------------------------------------------------- decode
// the raw values of a 4 x 4 grid, C 3, batch 1: all 0 but the entries set
typedef struct {
    float raw[7 * 16];
} dr_grid;

static void dr_grid_zero(dr_grid *g)
{
    memset(g, 0, sizeof *g);
}

static void dr_grid_set(dr_grid *g, int ch, int i, int j, float v)
{
    g->raw[ch * 16 + j * 4 + i] = v;
}

static dr_cfg dr_decode_cfg(double tmax)
{
    dr_cfg c = dr_cfg_default(4, 4);
    c.batch = 1;
    c.wpx = c.hpx = 64;
    c.max = 4;
    c.tmax = tmax;
    return c;
}

static detection *dr_detect(network *net, const dr_cfg *c, const dr_grid *g, int w, int h, float thresh, int relative, int *n)
{
    dr_feed(net, c, g->raw, 1);
    network_predict(net, net->input);
    return get_network_boxes(net, w, h, thresh, .5f, 0, relative, n);
}

static int dr_box_close(box b, double x, double y, double w, double h, double tol)
{
    return dr_close(b.x, x, tol) && dr_close(b.y, y, tol) && dr_close(b.w, w, tol) && dr_close(b.h, h, tol);
}

static void dr_decode_levels(int gpu);

static void dr_decode_section(int gpu)
{
    // x and y are hand numbers; the sizes follow bw = exp(clamp(tw, -tmax, tmax)) / 4 and are computed below
    static const struct {
        const char *what;
        int ch;
        float v;
        double x, y;
    } one[] = {
        {"raw 0", 0, 0.f, .375, .625},
        {"tx = +30", 0, 30.f, .625, .625},
        {"tx = -30", 0, -30.f, .125, .625},
        {"ty = +30", 1, 30.f, .375, .875},
        {"ty = -30", 1, -30.f, .375, .375},
        {"tw = ln 2", 2, 0.69314718f, .375, .625},
        {"th = ln 2", 3, 0.69314718f, .375, .625},
        {"tw = +7 (clamped to 6)", 2, 7.f, .375, .625},
        {"tw = -7 (clamped to -6)", 2, -7.f, .375, .625},
        {"th = +7 (clamped to 6)", 3, 7.f, .375, .625},
        {"th = -7 (clamped to -6)", 3, -7.f, .375, .625},
    };
    int k, n, pl, i, j;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    const int sec = gpu < 0 ? S_DECODE : S_GPU;
    for (k = 0; k < (int)(sizeof one / sizeof one[0]); ++k) {
        dr_cfg c = dr_decode_cfg(6);
        network *net = dr_open(&c, gpu);
        dr_grid g;
        detection *d;
        double ew = one[k].ch == 2 ? exp(one[k].v > 6 ? 6.0 : (one[k].v < -6 ? -6.0 : one[k].v)) / 4 : .25;
        double eh = one[k].ch == 3 ? exp(one[k].v > 6 ? 6.0 : (one[k].v < -6 ? -6.0 : one[k].v)) / 4 : .25;
        dr_grid_zero(&g);
        dr_grid_set(&g, 4, 1, 2, 2.f);   // class 0 at cell (1, 2) scores above the threshold
        dr_grid_set(&g, one[k].ch, 1, 2, one[k].v);
        d = dr_detect(net, &c, &g, 64, 64, .5f, 1, &n);
        DR_CHECK(sec, n == 1, "%s %s: %d detections, expected 1", tag, one[k].what, n);
        if (n == 1) DR_CHECK(sec, dr_box_close(d[0].bbox, one[k].x, one[k].y, ew, eh, 1e-5), "%s %s: box (%g, %g, %g, %g), expected (%g, %g, %g, %g)", tag, one[k].what, d[0].bbox.x,
                             d[0].bbox.y, d[0].bbox.w, d[0].bbox.h, one[k].x, one[k].y, ew, eh);
        if (k == 0 || one[k].ch == 0 || one[k].ch == 2) {
            // the output planes of the layer: sigmoid on 0, 1 and 4.., raw tw and th
            layer *l = dr_head(net);
            int bad = 0;
            for (pl = 0; pl < 7; ++pl) {
                for (j = 0; j < 4; ++j) {
                    for (i = 0; i < 4; ++i) {
                        double want = dr_expect_out(pl, g.raw[pl * 16 + j * 4 + i]);
                        if (fabs((double)l->output[pl * 16 + j * 4 + i] - want) > 1e-6 * (fabs(want) > 1 ? fabs(want) : 1)) ++bad;
                    }
                }
            }
            DR_CHECK(sec, bad == 0, "%s %s: %d of 112 output values differ from sigmoid(raw) or raw", tag, one[k].what, bad);
        }
        free_detections(d, n);
        free_network(net);
    }
    // tmax 2
    for (k = 7; k < 11; ++k) {
        dr_cfg c = dr_decode_cfg(2);
        network *net = dr_open(&c, gpu);
        dr_grid g;
        detection *d;
        double e = exp(one[k].v > 0 ? 2.0 : -2.0) / 4;
        dr_grid_zero(&g);
        dr_grid_set(&g, 4, 1, 2, 2.f);
        dr_grid_set(&g, one[k].ch, 1, 2, one[k].v);
        d = dr_detect(net, &c, &g, 64, 64, .5f, 1, &n);
        DR_CHECK(sec, n == 1, "%s tmax 2, %s: %d detections", tag, one[k].what, n);
        if (n == 1) DR_CHECK(sec, dr_box_close(d[0].bbox, .375, .625, one[k].ch == 2 ? e : .25, one[k].ch == 3 ? e : .25, 1e-5), "%s tmax 2, %s: box (%g, %g, %g, %g), expected size %g", tag, one[k].what,
                             d[0].bbox.x, d[0].bbox.y, d[0].bbox.w, d[0].bbox.h, e);
        free_detections(d, n);
        free_network(net);
    }
    printf("  %s: box of cell (1, 2) for raw 0, tx, ty = +-30, tw, th = ln 2, tw, th = +-7 at tmax 6 and 2; output planes\n", tag);

    // several detections: count, order (row-major), boxes, prob, objectness, classes
    {
        dr_cfg c = dr_decode_cfg(6);
        network *net = dr_open(&c, gpu);
        dr_grid g;
        detection *d;
        int cells[3][2] = {{0, 0}, {3, 1}, {2, 3}};
        double s2 = 1 / (1 + exp(-2.0)), s1 = 1 / (1 + exp(-1.0)), sh = 1 / (1 + exp(-0.5)), sp2 = 1 / (1 + exp(-0.2));
        dr_grid_zero(&g);
        for (k = 4; k < 7; ++k) {
            for (j = 0; j < 4; ++j) {
                for (i = 0; i < 4; ++i) dr_grid_set(&g, k, i, j, -4.f);
            }
        }
        dr_grid_set(&g, 4, 0, 0, 2.f);                   // cell (0, 0): class 0 at sigmoid(2)
        dr_grid_set(&g, 5, 3, 1, 1.f);                   // cell (3, 1): class 1 at sigmoid(1), class 2 at sigmoid(.5)
        dr_grid_set(&g, 6, 3, 1, .5f);
        dr_grid_set(&g, 6, 2, 3, .2f);                   // cell (2, 3): class 2 at sigmoid(.2)
        dr_grid_set(&g, 0, 3, 1, 30.f);                  // and a box of its own at cell (3, 1): bx = (3 + 2 - .5) / 4
        d = dr_detect(net, &c, &g, 64, 64, .5f, 1, &n);
        DR_CHECK(sec, n == 3, "%s: %d detections, expected 3", tag, n);
        if (n == 3) {
            double bx[3] = {.125, 1.125, .625}, by[3] = {.125, .375, .875};
            double pr[3][3] = {{s2, 0, 0}, {0, s1, sh}, {0, 0, sp2}}, ob[3] = {s2, s1, sp2};
            for (k = 0; k < 3; ++k) {
                int q;
                DR_CHECK(sec, dr_box_close(d[k].bbox, bx[k], by[k], .25, .25, 1e-5), "%s: detection %d (cell %d, %d): box (%g, %g, %g, %g), expected (%g, %g, .25, .25)", tag, k, cells[k][0], cells[k][1],
                         d[k].bbox.x, d[k].bbox.y, d[k].bbox.w, d[k].bbox.h, bx[k], by[k]);
                DR_CHECK(sec, d[k].classes == 3, "%s: detection %d: classes %d, expected 3", tag, k, d[k].classes);
                DR_CHECK(sec, dr_close(d[k].objectness, ob[k], 1e-6), "%s: detection %d: objectness %g, expected the largest score %g", tag, k, d[k].objectness, ob[k]);
                for (q = 0; q < 3; ++q) DR_CHECK(sec, dr_close(d[k].prob[q], pr[k][q], 1e-6), "%s: detection %d: prob[%d] %g, expected %g", tag, k, q, d[k].prob[q], pr[k][q]);
            }
        }
        free_detections(d, n);
        free_network(net);
        printf("  %s: three detections: row-major order, boxes, prob (0 below the threshold), objectness = largest score, classes 3\n", tag);
    }

    // a score equal to the threshold (raw 0, thresh .5) is excluded; count equals fill
    {
        dr_cfg c = dr_decode_cfg(6);
        network *net = dr_open(&c, gpu);
        dr_grid g;
        detection *d;
        int num;
        dr_grid_zero(&g);
        d = dr_detect(net, &c, &g, 64, 64, .5f, 1, &n);
        DR_CHECK(sec, n == 0, "%s: %d detections for scores equal to the threshold, expected 0", tag, n);
        free_detections(d, n);
        dr_grid_set(&g, 4, 2, 2, 1e-3f);                 // a hair above .5
        dr_grid_set(&g, 5, 1, 1, -1e-3f);
        d = dr_detect(net, &c, &g, 64, 64, .5f, 1, &n);
        num = num_detections(net, .5f);
        DR_CHECK(sec, n == 1 && num == 1, "%s: %d detections (num_detections %d), expected 1", tag, n, num);
        if (n == 1) DR_CHECK(sec, d[0].objectness > .5f && d[0].prob[0] > .5f && d[0].prob[1] == 0 && d[0].prob[2] == 0, "%s: objectness %g, probs %g %g %g", tag, d[0].objectness, d[0].prob[0], d[0].prob[1], d[0].prob[2]);
        free_detections(d, n);
        free_network(net);
        printf("  %s: a score equal to the threshold is not a detection, one just above is\n", tag);
    }

    // cells that are not square: a 4 x 2 grid on a 64 x 32 net, cell (1, 1): bw = exp(tw) / W, bh = exp(th) / H
    {
        dr_cfg c = dr_cfg_default(4, 2);
        network *net;
        float raw[7 * 8];
        detection *d;
        int q;
        c.batch = 1;
        c.max = 4;
        net = dr_open(&c, gpu);
        for (q = 0; q < 2; ++q) {
            memset(raw, 0, sizeof raw);
            raw[4 * 8 + 1 * 4 + 1] = 2.f;                 // class 0 at cell (1, 1)
            if (q) raw[2 * 8 + 5] = raw[3 * 8 + 5] = 0.69314718f;
            dr_feed(net, &c, raw, 1);
            network_predict(net, net->input);
            d = get_network_boxes(net, 64, 32, .5f, .5f, 0, 1, &n);
            DR_CHECK(sec, n == 1 && dr_box_close(d[0].bbox, .375, .75, q ? .5 : .25, q ? 1.0 : .5, 1e-5), "%s 4 x 2 grid, %s: box (%g, %g, %g, %g), expected (.375, .75, %g, %g)", tag, q ? "tw = th = ln 2" : "raw 0",
                     n ? d[0].bbox.x : 0, n ? d[0].bbox.y : 0, n ? d[0].bbox.w : 0, n ? d[0].bbox.h : 0, q ? .5 : .25, q ? 1.0 : .5);
            free_detections(d, n);
        }
        free_network(net);
        printf("  %s: a 4 x 2 grid (cells not square): (.375, .75, .25, .5) at raw 0, (.375, .75, .5, 1) at tw = th = ln 2\n", tag);
    }

    // three detections on grids that are not square: the first, the last of the first row and the last cell
    // (W - 1, H - 1), with the classes 0, 2 and 1; the count, the boxes and the probs of each, and num_detections
    {
        static const int shape[3][2] = {{4, 2}, {2, 4}, {3, 5}};
        int s;
        for (s = 0; s < 3; ++s) {
            int W = shape[s][0], H = shape[s][1], hw = W * H, q, p;
            int at[3][2] = {{0, 0}, {W - 1, 0}, {W - 1, H - 1}}, cls[3] = {0, 2, 1};
            dr_cfg c = dr_cfg_default(W, H);
            network *net;
            float raw[7 * 15];
            detection *d;
            double sg = 1 / (1 + exp(-2.0));
            c.batch = 1;
            c.max = 4;
            net = dr_open(&c, gpu);
            memset(raw, 0, sizeof raw);
            for (p = 4; p < 7; ++p) {
                for (q = 0; q < hw; ++q) raw[p * hw + q] = -4.f;
            }
            for (q = 0; q < 3; ++q) raw[(4 + cls[q]) * hw + at[q][1] * W + at[q][0]] = 2.f;
            raw[2 * hw + (H - 1) * W + (W - 1)] = 0.69314718f;       // the last cell: tw = th = ln 2
            raw[3 * hw + (H - 1) * W + (W - 1)] = 0.69314718f;
            dr_feed(net, &c, raw, 1);
            network_predict(net, net->input);
            d = get_network_boxes(net, 64, 32, .5f, .5f, 0, 1, &n);
            DR_CHECK(sec, n == 3 && num_detections(net, .5f) == 3, "%s %d x %d grid: %d detections (num_detections %d), expected 3", tag, W, H, n, num_detections(net, .5f));
            if (n == 3) {
                for (q = 0; q < 3; ++q) {
                    double bw = q == 2 ? 2.0 / W : 1.0 / W, bh = q == 2 ? 2.0 / H : 1.0 / H;
                    DR_CHECK(sec, dr_box_close(d[q].bbox, (at[q][0] + .5) / W, (at[q][1] + .5) / H, bw, bh, 1e-5), "%s %d x %d grid, detection %d: box (%g, %g, %g, %g), expected cell (%d, %d) with size (%g, %g)", tag, W,
                             H, q, d[q].bbox.x, d[q].bbox.y, d[q].bbox.w, d[q].bbox.h, at[q][0], at[q][1], bw, bh);
                    for (p = 0; p < 3; ++p) {
                        DR_CHECK(sec, dr_close(d[q].prob[p], p == cls[q] ? sg : 0, 1e-6), "%s %d x %d grid, detection %d: prob[%d] %g, expected %g", tag, W, H, q, p, d[q].prob[p], p == cls[q] ? sg : 0.0);
                    }
                }
            }
            free_detections(d, n);
            free_network(net);
        }
        printf("  %s: grids 4 x 2, 2 x 4 and 3 x 5: three detections at the first, the last of the first row and the last cell, boxes, probs and num_detections\n", tag);
    }

    // the letterbox of a bigger image: 128 x 64 on a 64 x 64 net
    {
        dr_cfg c = dr_decode_cfg(6);
        network *net = dr_open(&c, gpu);
        dr_grid g;
        detection *d;
        dr_grid_zero(&g);
        dr_grid_set(&g, 4, 1, 2, 2.f);
        d = dr_detect(net, &c, &g, 128, 64, .5f, 1, &n);
        DR_CHECK(sec, n == 1 && dr_box_close(d[0].bbox, .375, .75, .25, .5, 1e-6), "%s: relative box (%g, %g, %g, %g), expected (.375, .75, .25, .5)", tag, n ? d[0].bbox.x : 0, n ? d[0].bbox.y : 0, n ? d[0].bbox.w : 0,
                 n ? d[0].bbox.h : 0);
        free_detections(d, n);
        d = dr_detect(net, &c, &g, 128, 64, .5f, 0, &n);
        DR_CHECK(sec, n == 1 && dr_box_close(d[0].bbox, 48, 48, 32, 32, 1e-6), "%s: pixel box (%g, %g, %g, %g), expected (48, 48, 32, 32)", tag, n ? d[0].bbox.x : 0, n ? d[0].bbox.y : 0, n ? d[0].bbox.w : 0,
                 n ? d[0].bbox.h : 0);
        free_detections(d, n);
        free_network(net);
        printf("  %s: 128 x 64 image on a 64 x 64 net: (.375, .75, .25, .5) relative, (48, 48, 32, 32) in pixels\n", tag);
    }
    dr_decode_levels(gpu);
}

// the three convolutions of detect_levels.cfg as identities
static void dr_levels_identity(network *net)
{
    dr_conv_affine(&net->layers[0], 1.0f, 0, 0);
    dr_conv_affine(&net->layers[3], 1.0f, 0, 0);
    dr_conv_affine(&net->layers[6], 1.0f, 0, 0);
}

// three levels: num_detections is the sum, fill_network_boxes follows the layer order, size_network = the sum of outputs
static void dr_decode_levels(int gpu)
{
    network *net;
    detection *d;
    int n, k, i;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    const int sec = gpu < 0 ? S_DECODE : S_GPU;
    // class 0 at the cells (0, 0), (2, 2), (4, 8) of head 0: head 1 reads every second cell of head 0 and head 2 every
    // second of head 1, so head 1 holds them at (0, 0), (1, 1), (2, 4) and head 2 at (0, 0) and (1, 2)
    static const int h0[3][2] = {{0, 0}, {2, 2}, {4, 8}};
    net = dr_open_net("tests/cfg/detect_levels.cfg", gpu, dr_levels_identity);
    memset(net->input, 0, (size_t)net->inputs * net->batch * sizeof(float));
    for (k = 0; k < 3; ++k) {
        // channel 4 (class 0) of the pixel (8 j, 8 i) of image 0
        net->input[((size_t)4 * 128 + 8 * h0[k][1]) * 128 + 8 * h0[k][0]] = 2.f;
    }
    network_predict(net, net->input);
    d = get_network_boxes(net, 128, 128, .5f, .5f, 0, 1, &n);
    DR_CHECK(sec, n == 8, "%s levels: %d detections, expected 3 + 3 + 2", tag, n);
    DR_CHECK(sec, num_detections(net, .5f) == 8, "%s levels: num_detections %d, expected 8", tag, num_detections(net, .5f));
#ifdef OPENCV
    DR_CHECK(sec, size_network(net) == 7 * (256 + 64 + 16), "%s levels: size_network %d, expected the sum of outputs %d", tag, size_network(net), 7 * (256 + 64 + 16));
#endif
    if (n == 8) {
        // layer order: head 0 (grid 16), head 1 (8), head 2 (4), each row-major
        static const int cx[8] = {0, 2, 4, 0, 1, 2, 0, 1}, cy[8] = {0, 2, 8, 0, 1, 4, 0, 2};
        static const int grid[8] = {16, 16, 16, 8, 8, 8, 4, 4};
        for (i = 0; i < 8; ++i) {
            DR_CHECK(sec, dr_box_close(d[i].bbox, (cx[i] + .5) / grid[i], (cy[i] + .5) / grid[i], 1.0 / grid[i], 1.0 / grid[i], 1e-5), "%s levels: detection %d: box (%g, %g, %g, %g), expected cell (%d, %d) of %d x %d",
                     tag, i, d[i].bbox.x, d[i].bbox.y, d[i].bbox.w, d[i].bbox.h, cx[i], cy[i], grid[i], grid[i]);
        }
    }
    free_detections(d, n);
    free_network(net);
#ifdef OPENCV
    printf("  %s: three levels: 8 detections in layer order, num_detections = sum, size_network = %d\n", tag, 7 * (256 + 64 + 16));
#else
    printf("  %s: three levels: 8 detections in layer order, num_detections = sum (size_network is compiled only with OPENCV=1: not run)\n", tag);
#endif
}

// ---------------------------------------------------------------- nms
static void dr_nms_section(int gpu)
{
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    const int sec = gpu < 0 ? S_NMS : S_GPU;
    int pass;
    for (pass = 0; pass < 2; ++pass) {
        dr_cfg c = dr_decode_cfg(6);
        network *net = dr_open(&c, gpu);
        dr_grid g;
        detection *d;
        int n, k, kept[3] = {0, 0, 0};
        double hi = 1 / (1 + exp(-2.2)), lo = 1 / (1 + exp(-1.4));
        dr_grid_zero(&g);
        // two boxes of .5 x .25 at cells (1, 1) and (2, 1): they overlap by a third (IoU .333)
        dr_grid_set(&g, 2, 1, 1, 0.69314718f);
        dr_grid_set(&g, 2, 2, 1, 0.69314718f);
        dr_grid_set(&g, 4, 1, 1, 2.2f);                  // class 0 at .9
        dr_grid_set(&g, pass == 0 ? 4 : 5, 2, 1, 1.4f);  // class 0 at .8 (suppressed) or class 1 at .8 (kept)
        d = dr_detect(net, &c, &g, 64, 64, .5f, 1, &n);
        DR_CHECK(sec, n == 2, "%s: %d detections, expected 2", tag, n);
        do_nms_sort(d, n, 3, .3f);
        for (k = 0; k < n; ++k) {
            int q;
            for (q = 0; q < 3; ++q) kept[q] += d[k].prob[q] > 0;
        }
        if (pass == 0) {
            DR_CHECK(sec, kept[0] == 1 && kept[1] == 0, "%s: same class: %d kept in class 0, expected 1 (the lower of two overlapping boxes is suppressed)", tag, kept[0]);
            for (k = 0; k < n; ++k) {
                if (d[k].prob[0] > 0) DR_CHECK(sec, dr_close(d[k].prob[0], hi, 1e-6), "%s: the box that stays has prob %g, expected the higher %g", tag, d[k].prob[0], hi);
            }
        } else {
            DR_CHECK(sec, kept[0] == 1 && kept[1] == 1, "%s: two classes: kept %d and %d, expected 1 and 1", tag, kept[0], kept[1]);
            for (k = 0; k < n; ++k) {
                if (d[k].prob[1] > 0) DR_CHECK(sec, dr_close(d[k].prob[1], lo, 1e-6), "%s: prob of class 1 %g, expected %g", tag, d[k].prob[1], lo);
            }
        }
        free_detections(d, n);
        free_network(net);
    }
    printf("  %s: do_nms_sort suppresses the lower of two overlapping same-class boxes, keeps two classes; free_detections\n", tag);
}

// ---------------------------------------------------------------- batch
// the forward of layer k alone, as forward_network runs it but without zeroing the layer's delta first
static void dr_layer_forward(network *net, int k, int gpu)
{
    network n = *net;
    layer l = net->layers[k];
    n.index = k;
    n.input = net->layers[k - 1].output;
#ifdef GPU
    if (gpu >= 0) {
        n.input_gpu = net->layers[k - 1].output_gpu;
        l.forward_gpu(l, n);
        return;
    }
#endif
    (void)gpu;
    l.forward(l, n);
}

static int dr_all_zero(const float *a, int n)
{
    int k;
    for (k = 0; k < n; ++k) {
        if (a[k] != 0) return 0;
    }
    return 1;
}

static void dr_batch_section(int gpu)
{
    static const int kinds[3] = {K_E, K_I, K_B};
    const int sec = gpu < 0 ? S_BATCH : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    int q;
    for (q = 0; q < 3; ++q) {
        static dr_case cs, one, sw;
        static oa A[2], A2[2];
        network *net2, *net1;
        dr_run run2, run1, again;
        int b, n, last, k;
        double c01 = 0, before;
        const char *why = "";
        if (dr_make(kinds[q], 4, 4, &cs, A) <= 0) {
            DR_CHECK(sec, 0, "%s: no case", dr_kname[kinds[q]]);
            continue;
        }
        n = 7 * 16;
        net2 = dr_open(&cs.cfg, gpu);
        run2 = dr_forward(net2, &cs);
        last = net2->n - 1;
        // image b alone at batch 1 gives its slice of the batch-2 delta; the costs add
        for (b = 0; b < 2; ++b) {
            int bad = 0;
            one = cs;
            one.cfg.batch = 1;
            memcpy(one.raw[0], cs.raw[b], sizeof cs.raw[0]);
            memcpy(one.rows[0], cs.rows[b], sizeof cs.rows[0]);
            net1 = dr_open(&one.cfg, gpu);
            run1 = dr_forward(net1, &one);
            for (k = 0; k < n; ++k) bad += !dr_close(run1.delta[k], run2.delta[b * n + k], gpu < 0 ? 1e-6 : 1e-4);
            DR_CHECK(sec, bad == 0, "%s %s: the delta of image %d alone differs from its slice of the batch-2 delta in %d of %d entries", tag, dr_kname[kinds[q]], b, bad, n);
            c01 += run1.cost;
            dr_run_free(&run1);
            free_network(net1);
        }
        DR_CHECK(sec, dr_close(c01, run2.cost, gpu < 0 ? 1e-6 : 1e-4), "%s %s: the costs of the two images alone add to %.7g, the batch-2 cost is %.7g", tag, dr_kname[kinds[q]], c01, run2.cost);
        // a second forward of the layer alone with the same truth: the same delta, not added
        dr_layer_forward(net2, last, gpu);
        again = dr_copy_run(net2);
        DR_CHECK(sec, memcmp(again.delta, run2.delta, (size_t)run2.n * sizeof(float)) == 0, "%s %s: a second forward gives another delta", tag, dr_kname[kinds[q]]);
        dr_run_free(&again);
        // another truth in the second forward: the delta of that truth alone, nothing left of the first
        sw = cs;
        memcpy(sw.rows[0], cs.rows[1], sizeof sw.rows[0]);
        memcpy(sw.rows[1], cs.rows[0], sizeof sw.rows[1]);
        if (dr_oracle_all(&sw, A2, &why)) {
            double wc = 0, wd = 0;
            dr_set_truth(net2, &sw.cfg, sw.rows);
            dr_layer_forward(net2, last, gpu);
            again = dr_copy_run(net2);
            dr_check_oracle(sec, "second forward, rows swapped", &sw, A2, &again, &wc, &wd);
            dr_run_free(&again);
            dr_set_truth(net2, &cs.cfg, cs.rows);
        } else {
            printf("  %s %s: the swapped truth is ambiguous (%s): that part skipped\n", tag, dr_kname[kinds[q]], why);
        }
        // net.train = 0: the delta is zero, the cost stays, net.truth is never read
        dr_layer_forward(net2, last, gpu);
        before = dr_head(net2)->cost[0];
        {
            float *saved = net2->truth;
            net2->truth = 0;
            net2->train = 0;
            dr_layer_forward(net2, last, gpu);
            net2->train = 1;
            net2->truth = saved;
        }
        DR_CHECK(sec, dr_all_zero(dr_head(net2)->delta, run2.n), "%s %s: the delta is not zero in a forward with net.train = 0", tag, dr_kname[kinds[q]]);
        DR_CHECK(sec, dr_head(net2)->cost[0] == (float)before, "%s %s: *l.cost changed in a forward with net.train = 0", tag, dr_kname[kinds[q]]);
#ifdef GPU
        if (gpu >= 0) {
            float *tmp = malloc((size_t)run2.n * sizeof(float));
            cuda_pull_array(dr_head(net2)->delta_gpu, tmp, run2.n);
            DR_CHECK(sec, dr_all_zero(tmp, run2.n), "%s %s: delta_gpu is not zero in a forward with net.train = 0", tag, dr_kname[kinds[q]]);
            free(tmp);
        }
#endif
        dr_run_free(&run2);
        free_network(net2);
    }
    printf("  %s: image 1 alone = its slice of the batch, costs add, a second forward gives the same delta (and a new truth the delta of the new truth), train = 0: zero delta, same cost, truth unread\n", tag);
}

// ---------------------------------------------------------------- multi: three heads of one trunk
typedef struct {
    int n;                // heads
    int hk[3], pk[3];     // the layer of the head and the layer that feeds it
    oc o[3];
    int off[3];           // offset of its block in the truth row of one image
    int stride;           // floats of one image's row
} dr_heads;

// the oracle's assignment of every head and image on the raw values the net's convolutions produced
static int dr_heads_assign(network *net, const dr_heads *H, oa A[3][2])
{
    int k, b, i;
    const char *why;
    for (k = 0; k < H->n; ++k) {
        layer *prev = &net->layers[H->pk[k]];
        int n = prev->outputs;
        for (b = 0; b < net->batch; ++b) {
            double raw[DR_RAWMAX];
            for (i = 0; i < n; ++i) raw[i] = prev->output[(size_t)b * n + i];
            if (!or_assign(&H->o[k], raw, net->truth + (size_t)b * H->stride + H->off[k], &A[k][b], &why)) return 0;
        }
    }
    return 1;
}

static void dr_heads_check(int sec, const char *label, network *net, const dr_heads *H, oa A[3][2])
{
    int k, b, i;
    double total = 0;
    for (k = 0; k < H->n; ++k) {
        layer *l = &net->layers[H->hk[k]], *prev = &net->layers[H->pk[k]];
        int n = prev->outputs, bad = 0, first = -1;
        double cost = 0, raw[DR_RAWMAX], ref[DR_RAWMAX];
        for (b = 0; b < net->batch; ++b) {
            for (i = 0; i < n; ++i) raw[i] = prev->output[(size_t)b * n + i];
            cost += or_loss(&H->o[k], raw, &A[k][b]);
            or_delta(&H->o[k], raw, &A[k][b], ref);
            for (i = 0; i < n; ++i) {
                double v = l->delta[(size_t)b * n + i];
                if (!h_finited(v) || fabs(v - ref[i]) > 1e-4 * (fabs(ref[i]) > 1 ? fabs(ref[i]) : 1)) {
                    if (first < 0) first = b * n + i;
                    ++bad;
                }
            }
        }
        total += l->cost[0];
        DR_CHECK(sec, dr_close(l->cost[0], cost, 1e-4), "%s head %d: *l.cost %.7g, oracle %.7g", label, k, l->cost[0], cost);
        DR_CHECK(sec, bad == 0, "%s head %d: %d of %d delta entries differ from the oracle (the first at %d)", label, k, bad, n * net->batch, first);
    }
    DR_CHECK(sec, dr_close(*net->cost, total / H->n, 1e-5), "%s: *net->cost %.7g, expected the mean of the layer costs %.7g", label, *net->cost, total / H->n);
}

// `n` rows of ground truths from the hash (x, y in [.2, .8], w, h in [.25, .6])
static void dr_rand_rows(float *rows, int n, uint32_t seed)
{
    int k;
    for (k = 0; k < n; ++k) {
        float u[5];
        h_fill(u, 5, seed * 131U + (uint32_t)k * 17U, 1.0f);   // [-1, 1)
        dr_put(rows, k, .5f + .3f * u[0], .5f + .3f * u[1], .425f + .175f * u[2], .425f + .175f * u[3], (float)(h_hash(seed + (uint32_t)k * 3U) % 3));
    }
}

static void dr_trunk_setup(network *net)
{
    dr_conv_affine(&net->layers[0], 1.0f, 0, 0);
    dr_conv_affine(&net->layers[3], 1.0f, 11, 0.3f);
    dr_conv_affine(&net->layers[6], 0.8f, 23, 0.3f);
}

static void dr_levels_setup(network *net)
{
    dr_conv_affine(&net->layers[0], 1.0f, 0, 0);
    dr_conv_affine(&net->layers[3], 1.0f, 11, 0.3f);
    dr_conv_affine(&net->layers[6], 0.8f, 23, 0.3f);
}

static void dr_heads_forward(network *net, const float *input, const float *truth)
{
    memcpy(net->input, input, (size_t)net->inputs * net->batch * sizeof(float));
    memcpy(net->truth, truth, (size_t)net->truths * net->batch * sizeof(float));
    net->train = 1;
    forward_network(net);
}

// CPU net against GPU net: the cost and delta of each head
#ifdef GPU
static void dr_heads_same(const char *label, network *cpu, network *gpu, const dr_heads *H)
{
    int k;
    for (k = 0; k < H->n; ++k) {
        layer *a = &cpu->layers[H->hk[k]], *b = &gpu->layers[H->hk[k]];
        int n = a->batch * a->outputs, i, bad = 0;
        for (i = 0; i < n; ++i) bad += !dr_close(b->delta[i], a->delta[i], 1e-4);
        DR_CHECK(S_GPU, dr_close(b->cost[0], a->cost[0], 1e-4) && bad == 0, "%s head %d: the GPU head differs from the CPU one (cost %.7g against %.7g, %d delta entries)", label, k, b->cost[0], a->cost[0], bad);
    }
    DR_CHECK(S_GPU, dr_close(*gpu->cost, *cpu->cost, 1e-4), "%s: *net->cost %.7g on the GPU, %.7g on the CPU", label, *gpu->cost, *cpu->cost);
}
#endif

static void dr_multi_section(void)
{
    // heads of one trunk, each on its own block of the truth row
    {
        dr_heads H;
        static oa A[3][2];
        network *net;
        float *input, *truth;
        int seed, k, b, found = 0;
        dr_cfg c = dr_cfg_default(4, 4);
        memset(&H, 0, sizeof H);
        c.wpx = c.hpx = 16;
        H.n = 3;
        for (k = 0; k < 3; ++k) {
            H.hk[k] = 1 + 3 * k;
            H.pk[k] = H.hk[k] - 1;
            H.off[k] = 30 * k;
            H.o[k] = or_config(&c);
        }
        H.stride = 90;
        H.o[1].topk = 3; H.o[1].bg = 5; H.o[1].cg = 1;
        H.o[2].ta = 1; H.o[2].tb = 3; H.o[2].tmax = 2;
        net = dr_open_net("tests/cfg/truth_detect.cfg", -1, dr_trunk_setup);
        input = malloc((size_t)net->inputs * net->batch * sizeof(float));
        truth = malloc((size_t)net->truths * net->batch * sizeof(float));
        for (seed = 1; seed <= 200 && !found; ++seed) {
            memset(truth, 0, (size_t)net->truths * net->batch * sizeof(float));
            for (b = 0; b < 2; ++b) {
                for (k = 0; k < 3; ++k) dr_rand_rows(truth + (size_t)b * 90 + 30 * k, 3 + (b + k) % 3, (uint32_t)(seed * 100 + b * 10 + k));
            }
            h_fill(input, (size_t)net->inputs * net->batch, (uint32_t)seed * 7919U, 1.5f);
            dr_heads_forward(net, input, truth);
            found = dr_heads_assign(net, &H, A);
        }
        DR_CHECK(S_MULTI, found, "truth_detect.cfg: no draw keeps every decision clear of rounding");
        if (found) {
            dr_heads_check(S_MULTI, "truth_detect.cfg", net, &H, A);
            DR_CHECK(S_MULTI, A[0][0].npos > 0 && A[1][0].npos > 0 && A[2][0].npos > 0 && A[0][1].npos > 0 && A[1][1].npos > 0 && A[2][1].npos > 0, "truth_detect.cfg: a head and image without a positive");
            printf("  truth_detect.cfg: draw %d, each head on its own block: positives %d/%d %d/%d %d/%d, cost %.4f\n", seed - 1, A[0][0].npos, A[0][1].npos, A[1][0].npos, A[1][1].npos, A[2][0].npos, A[2][1].npos, *net->cost);
#ifdef GPU
            {
                network *g = dr_open_net("tests/cfg/truth_detect.cfg", 0, dr_trunk_setup);
                dr_heads_forward(g, input, truth);
                dr_heads_same("truth_detect.cfg", net, g, &H);
                free_network(g);
            }
#endif
        }
        free(input);
        free(truth);
        free_network(net);
    }
    // three levels of one pyramid: windows of ground-truth sizes
    {
        dr_heads H;
        static oa A[3][2];
        network *net;
        float *input, *truth;
        int seed, k, b, found = 0, g, per_gt_ok = 1;
        static const int grid[3] = {16, 8, 4};
        static const double lo[3] = {0, 32, 64}, hi[3] = {32, 64, 1e9};
        dr_cfg c = dr_cfg_default(16, 16);
        memset(&H, 0, sizeof H);
        c.wpx = c.hpx = 128;
        H.n = 3;
        for (k = 0; k < 3; ++k) {
            c.W = c.H = grid[k];
            c.minside = lo[k];
            c.maxside = hi[k];
            H.hk[k] = 1 + 3 * k;
            H.pk[k] = H.hk[k] - 1;
            H.off[k] = 0;
            H.o[k] = or_config(&c);
        }
        H.stride = 30;
        net = dr_open_net("tests/cfg/detect_levels.cfg", -1, dr_levels_setup);
        input = malloc((size_t)net->inputs * net->batch * sizeof(float));
        truth = malloc((size_t)net->truths * net->batch * sizeof(float));
        memset(truth, 0, (size_t)net->truths * net->batch * sizeof(float));
        // image 0: sides 16, 32, 48, 64, 100, 128 px; image 1: sides set by the height or the width alone (25.6, 32, 57.6, 64)
        dr_put(truth, 0, .2f, .2f, .125f, .125f, 0);
        dr_put(truth, 1, .4f, .6f, .25f, .25f, 1);
        dr_put(truth, 2, .7f, .3f, .375f, .375f, 2);
        dr_put(truth, 3, .3f, .7f, .5f, .5f, 0);
        dr_put(truth, 4, .6f, .6f, .78125f, .78125f, 1);
        dr_put(truth, 5, .5f, .5f, 1.f, 1.f, 2);
        dr_put(truth + 30, 0, .3f, .3f, .1f, .25f, 0);
        dr_put(truth + 30, 1, .7f, .3f, .5f, .1f, 1);
        dr_put(truth + 30, 2, .5f, .7f, .2f, .2f, 2);
        dr_put(truth + 30, 3, .5f, .5f, .45f, .3f, 0);
        for (seed = 1; seed <= 300 && !found; ++seed) {
            h_fill(input, (size_t)net->inputs * net->batch, (uint32_t)seed * 104729U, 1.5f);
            dr_heads_forward(net, input, truth);
            found = dr_heads_assign(net, &H, A);
        }
        DR_CHECK(S_MULTI, found, "detect_levels.cfg: no draw keeps every decision clear of rounding");
        // every valid ground truth is eligible in exactly one level
        for (b = 0; b < 2; ++b) {
            for (g = 0; g < 6; ++g) {
                const float *r = truth + (size_t)b * 30 + 5 * g;
                double s;
                int levels = 0;
                if (r[0] == 0) break;
                s = r[2] * 128.0 > r[3] * 128.0 ? r[2] * 128.0 : r[3] * 128.0;
                for (k = 0; k < 3; ++k) levels += s >= lo[k] && s < hi[k];
                if (levels != 1) per_gt_ok = 0;
            }
        }
        DR_CHECK(S_MULTI, per_gt_ok, "a ground truth is eligible in %s one level", "not exactly");
        if (found) {
            int nel = 0, nvalid = 10;
            for (k = 0; k < 3; ++k) nel += A[k][0].n + A[k][1].n;
            DR_CHECK(S_MULTI, nel == nvalid, "the levels together hold %d eligible ground truths, expected the %d valid rows once each", nel, nvalid);
            dr_heads_check(S_MULTI, "detect_levels.cfg", net, &H, A);
            printf("  detect_levels.cfg: draw %d, windows [0, 32) [32, 64) [64, 1e9): eligible %d/%d %d/%d %d/%d (10 valid rows, once each), positives %d %d %d, *net->cost %.4f = mean of the layer costs\n", seed - 1,
                   A[0][0].n, A[0][1].n, A[1][0].n, A[1][1].n, A[2][0].n, A[2][1].n, A[0][0].npos + A[0][1].npos, A[1][0].npos + A[1][1].npos, A[2][0].npos + A[2][1].npos, *net->cost);
#ifdef GPU
            {
                network *g2 = dr_open_net("tests/cfg/detect_levels.cfg", 0, dr_levels_setup);
                dr_heads_forward(g2, input, truth);
                dr_heads_same("detect_levels.cfg", net, g2, &H);
                free_network(g2);
            }
#endif
        }
        free(input);
        free(truth);
        free_network(net);
    }
}

// ---------------------------------------------------------------- backward
static void dr_backward_section(int gpu)
{
    const int sec = gpu < 0 ? S_BACKWARD : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    static dr_case cs;
    static oa A[2];
    network *net;
    dr_run run;
    layer *l;
    int n, k, bad = 0;
    float *p, *got;
    if (dr_make(K_E, 4, 4, &cs, A) <= 0) {
        DR_CHECK(sec, 0, "no case");
        return;
    }
    net = dr_open(&cs.cfg, gpu);
    run = dr_forward(net, &cs);
    l = dr_head(net);
    n = l->batch * l->inputs;
    p = malloc((size_t)n * sizeof(float));
    got = malloc((size_t)n * sizeof(float));
    h_fill(p, (size_t)n, 4242, 1.0f);
    {
        network nn = *net;
        memcpy(got, p, (size_t)n * sizeof(float));
#ifdef GPU
        if (gpu >= 0) {
            float *dev = cuda_make_array(p, n);
            nn.delta_gpu = dev;
            l->backward_gpu(*l, nn);
            cuda_pull_array(dev, got, n);
            cuda_free(dev);
        } else
#endif
        {
            nn.delta = got;
            l->backward(*l, nn);
        }
    }
    for (k = 0; k < n; ++k) bad += !dr_close(got[k], (double)p[k] + run.delta[k], 1e-5);
    DR_CHECK(sec, bad == 0, "%s: backward does not turn the previous delta p into p + l.delta in %d of %d entries", tag, bad, n);
    printf("  %s: backward adds l.delta into a pre-filled previous delta (%d floats)\n", tag, n);
    free(p);
    free(got);
    dr_run_free(&run);
    free_network(net);
}

// ---------------------------------------------------------------- resize
static void dr_check_geometry(int sec, const char *what, network *net, int w, int h)
{
    layer *l = dr_head(net);
    int outputs = 7 * w * h;
    DR_CHECK(sec, l->w == w && l->h == h && l->out_w == w && l->out_h == h && l->out_c == 7 && l->outputs == outputs && l->inputs == outputs, "%s: w %d, h %d, out_w %d, out_h %d, outputs %d, inputs %d, expected %d x %d and %d",
             what, l->w, l->h, l->out_w, l->out_h, l->outputs, l->inputs, w, h, outputs);
    DR_CHECK(sec, net->truths == 5 * l->max_boxes && l->truth_stride == l->truths, "%s: truths %d, stride %d, expected %d", what, net->truths, l->truth_stride, 5 * l->max_boxes);
}

// A net of w1 x h1 pixels (a 1x1 convolution of stride 4, so w1 / 4 x h1 / 4 cells) resized to w2 x h2 and back: the geometry
// of the layer and the forward against the oracle at each size.
static void dr_resize_run(int gpu, int w1, int h1, int w2, int h2)
{
    const int sec = gpu < 0 ? S_RESIZE : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    static dr_case c1, c2;
    static oa A1[2], A2[2];
    network *net;
    dr_run run;
    double wc = 0, wd = 0;
    char label[96];
    int step;
    if (dr_make_px(K_E, w1 / 4, h1 / 4, w1, h1, 4, 4, &c1, A1) <= 0 || dr_make_px(K_E, w2 / 4, h2 / 4, w2, h2, 4, 4, &c2, A2) <= 0) {
        DR_CHECK(sec, 0, "no case");
        return;
    }
    net = dr_open(&c1.cfg, gpu);
    dr_check_geometry(sec, "start", net, w1 / 4, h1 / 4);
    for (step = 0; step < 3; ++step) {
        dr_case *cs = step == 1 ? &c2 : &c1;
        oa *A = step == 1 ? A2 : A1;
        if (step == 1) resize_network(net, w2, h2);
        if (step == 2) resize_network(net, w1, h1);
        snprintf(label, sizeof label, "%s resize %d x %d px %s", tag, w1, h1, step == 0 ? "none" : (step == 1 ? "to the other size" : "back"));
        if (step) dr_check_geometry(sec, label, net, (step == 1 ? w2 : w1) / 4, (step == 1 ? h2 : h1) / 4);
        run = dr_forward(net, cs);
        dr_check_oracle(sec, label, cs, A, &run, &wc, &wd);
        dr_run_free(&run);
    }
    printf("  %s: resize_network %d x %d to %d x %d and back: w, h, out_w, out_h, outputs, and the forward equals the oracle at each size (max |dcost| %.1e, max |ddelta| %.1e)\n", tag, w1, h1, w2, h2, wc, wd);
    free_network(net);
}

static void dr_resize_section(int gpu)
{
    dr_resize_run(gpu, 16, 16, 32, 32);
    dr_resize_run(gpu, 16, 32, 32, 16);        // 4 x 8 cells to 8 x 4 and back: a swap of w and h shows
    dr_resize_run(gpu, 12, 20, 28, 12);        // 3 x 5 to 7 x 3
}

// ---------------------------------------------------------------- finite
static void dr_finite_section(int gpu)
{
    const int sec = gpu < 0 ? S_FINITE : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    static dr_case cs;
    static oa A[2];
    network *net;
    dr_run run;
    int b, ch, cell, bad_out = 0, bad_delta = 0, nonzero_tw = 0, n = 7 * 16;
    if (dr_make(K_E, 4, 4, &cs, A) <= 0) {
        DR_CHECK(sec, 0, "no case");
        return;
    }
    for (b = 0; b < 2; ++b) {
        for (ch = 0; ch < 7; ++ch) {
            for (cell = 0; cell < 16; ++cell) {
                int neg = h_hash((uint32_t)(b * 1000 + ch * 16 + cell) + 99U) & 1;
                float mag = (ch == 2 || ch == 3) ? 1e4f : 30.f;
                cs.raw[b][ch * 16 + cell] = neg ? -mag : mag;
            }
        }
    }
    net = dr_open(&cs.cfg, gpu);
    run = dr_forward(net, &cs);
    for (b = 0; b < 2 * n; ++b) {
        bad_out += !h_finite(run.out[b]);
        bad_delta += !h_finite(run.delta[b]);
    }
    for (b = 0; b < 2; ++b) {
        for (ch = 2; ch < 4; ++ch) {
            for (cell = 0; cell < 16; ++cell) nonzero_tw += run.delta[b * n + ch * 16 + cell] != 0;
        }
    }
    DR_CHECK(sec, dr_bits_finite(run.cost_bits), "%s: *l.cost is not finite", tag);
    DR_CHECK(sec, bad_out == 0, "%s: %d output values are not finite", tag, bad_out);
    DR_CHECK(sec, bad_delta == 0, "%s: %d delta entries are not finite", tag, bad_delta);
    DR_CHECK(sec, nonzero_tw == 0, "%s: %d delta entries of tw, th are not 0 although every raw tw, th is beyond tmax", tag, nonzero_tw);
    printf("  %s: raw +-30 everywhere and tw, th = +-1e4: cost %g, output and delta finite, no gradient through the clamp\n", tag, run.cost);
    dr_run_free(&run);
    free_network(net);
}

// ---------------------------------------------------------------- main
int main(void)
{
    int i, fails = 0, total = 0;
    // the aborts first, before anything touches CUDA
    dr_spawn_all();
    printf("parse\n");
    dr_parse_section();
    printf("refused\n");
    dr_report_refused();
    dr_accepted();
    printf("decode\n");
    dr_decode_section(-1);
    printf("nms\n");
    dr_nms_section(-1);
    dr_cases();
    printf("hand\n");
    dr_hand(-1);
    printf("batch\n");
    dr_batch_section(-1);
    printf("multi\n");
    dr_multi_section();
    printf("backward\n");
    dr_backward_section(-1);
    printf("resize\n");
    dr_resize_section(-1);
    printf("finite\n");
    dr_finite_section(-1);
    printf("gpu\n");
#ifdef GPU
    dr_hand(0);
    dr_decode_section(0);
    dr_nms_section(0);
    dr_batch_section(0);
    dr_backward_section(0);
    dr_resize_section(0);
    dr_finite_section(0);
#else
    printf("  SKIP: built without GPU\n");
#endif
    for (i = 0; i < S_N; ++i) {
        fails += dr_fails[i];
        total += dr_checks[i];
    }
    if (fails) {
        printf("detectref: FAIL (%d of %d checks)\n", fails, total);
        for (i = 0; i < S_N; ++i) printf("  %-9s %5d checks, %d failed\n", dr_secname[i], dr_checks[i], dr_fails[i]);
        return 1;
    }
    printf("detectref: PASS (");
    for (i = 0; i < S_N; ++i) printf("%s%s %d", i ? ", " : "", dr_secname[i], dr_checks[i]);
    printf(" checks)\n");
    return 0;
}
