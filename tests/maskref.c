// Instance masks on the [detect] head: `mask=NM` coefficients, the [proto] layer, the mask loss.
//
// Spec: .planmcp/spec-m2c2-proto-masks.md, statements 1 to 15 (the sections below carry their names; a check
// prints `FAIL <section>:`). The nets are parsed from cfgs written to obj/ at run time (identity-style 1x1
// convolutions feed chosen raw values into [proto] and the heads) or from tests/cfg/truth_mask_*.cfg:
//
//   layer 0   1x1 convolution, the identity on all channels of the input (F)
//   layer 1   1x1 convolution of stride 4 that picks the first NM channels of F: the prototype planes
//   layer 2   [proto]
//   per head  [route] layers=0, a 1x1 convolution (stride sw, sh) that picks the head's own channels of F, [detect]
//
// so the input holds, per image, NM prototype channels (value P_k(py, px) at pixel (4 py, 4 px)) and, per head,
// 4 + C + NM channels (cell (i, j) at pixel (j sh, i sw)).
//
//   parse     constants, the keys of the cfg, defaults, [proto] and head fields, layer_tensors, save and load
//   layout    the two truth blocks, offsets and strides, check_truth_cols
//   refused   R1 to R12: the message, one child process each (forked before any CUDA call)
//   hand_a    the 4x4 plane, NM 2, one positive: the numbers are worked out in the source
//   hand_b    NM 1, a decoy for the packed index, a lower edge exactly on a pixel centre
//   edge      which pixels a box edge takes: the half-open centre rule
//   loss      *l.cost and every delta entry of random cases against the oracle
//   fd        the deltas of the coefficient and prototype planes against central differences of the oracle
//   rows      packed index against original row, windows, t = 0, plane values that are not row + 1, absent objects
//   heads     three heads on one prototype
//   batch     image 1 of a batch of 2 against batch 1, two forwards, net.train 0
//   backward  backward_proto_layer and the deltas reaching the layers before [proto] and before the heads
//   resize    resize_network 64 to 128 and back, a non-square net, a size that is not a multiple of 4
//   finite    coefficients and prototypes of +-1e4 and +-30, a NaN coefficient
//   gpu       the same on the GPU against the CPU (a build without GPU: SKIP)
//
// The oracle is double precision with another structure than the layer. The box and class parts are a renamed copy
// of the oracle section of tests/detectref.c (CIoU by dual numbers, assignment by counting, the M2a loss), with the
// truth row of each ground truth added. The mask part walks the whole prototype plane for every positive and takes
// the gradient of its own loss term by central differences (step 1e-5) in the `fd` section, and by the D9 formula
// walking the plane in the `loss` section. A random case is drawn again when a decision lies inside rounding (as
// M2a, plus a pixel centre within 1e-4 of a crop edge without sitting exactly on it).
//
// Departures from the spec text, each with its reason:
//  - two of the boxes of `edge` have their centre outside the image ((-1.5, 1.5) has x = 0, which ends the list of
//    truth rows, and (3.5, 5.5) has x > 1, which is an invalid row): they are (-1.375, 1.5) and (3.5, 4.5), which
//    take the same columns
//  - the finite differences of `fd` re-evaluate only the terms of the loss that depend on the perturbed entry (the
//    others cancel exactly in a central difference): the whole loss for each of about 700 entries of 300 cases
//    would take minutes
#include "harness.h"
#include "detect_layer.h"
#include "proto_layer.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

enum { S_PARSE, S_LAYOUT, S_REFUSED, S_HAND_A, S_HAND_B, S_EDGE, S_LOSS, S_FD, S_ROWS, S_HEADS, S_BATCH, S_BACKWARD, S_RESIZE, S_FINITE, S_GPU, S_N };
static const char *mr_secname[S_N] = {"parse", "layout", "refused", "hand_a", "hand_b", "edge", "loss", "fd", "rows", "heads", "batch", "backward", "resize", "finite", "gpu"};
static int mr_checks[S_N], mr_fails[S_N];

static void mr_note(int sec, int ok)
{
    ++mr_checks[sec];
    if (!ok) ++mr_fails[sec];
}

#define MR_CHECK(sec, cond, ...)                          \
    do {                                                  \
        int mr_ok_ = (cond) ? 1 : 0;                      \
        mr_note((sec), mr_ok_);                           \
        if (!mr_ok_) {                                    \
            printf("  FAIL %s: ", mr_secname[(sec)]);     \
            printf(__VA_ARGS__);                          \
            printf("\n");                                 \
        }                                                 \
    } while (0)

// Finiteness by bit pattern of a value read back from a volatile object: -Ofast on Apple clang assumes that a double that is later used in
// arithmetic is never NaN or infinite and folds a test on its bits (or isfinite) to "finite".
static int mr_fin(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// |got - want| <= tol * max(1, |want|)
static int mr_close(double got, double want, double tol)
{
    double a = fabs(want);
    return mr_fin(got) && fabs(got - want) <= tol * (a > 1 ? a : 1);
}

// ---------------------------------------------------------------- plumbing
static int mr_saved_out = -1, mr_saved_err = -1;

static void mr_mute(void)
{
    int nul;
    fflush(stdout);
    fflush(stderr);
    mr_saved_out = dup(1);
    mr_saved_err = dup(2);
    nul = open("/dev/null", O_WRONLY);
    if (nul >= 0) {
        dup2(nul, 1);
        dup2(nul, 2);
        close(nul);
    }
}

static void mr_unmute(void)
{
    fflush(stdout);
    fflush(stderr);
    if (mr_saved_out >= 0) dup2(mr_saved_out, 1);
    if (mr_saved_err >= 0) dup2(mr_saved_err, 2);
    if (mr_saved_out >= 0) close(mr_saved_out);
    if (mr_saved_err >= 0) close(mr_saved_err);
    mr_saved_out = mr_saved_err = -1;
}

static void mr_write(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    if (!f) {
        printf("  cannot write %s\n", path);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

static network *mr_parse(const char *cfg, int gpu)
{
    network *net;
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    mr_mute();
    net = parse_network_cfg((char *)cfg);
    mr_unmute();
    gpu_index = gpu;
    *net->seen = 0;
    return net;
}

// ---------------------------------------------------------------- the nets
#define MR_MAXH 3
#define MR_MAXNM 4
#define MR_MAXROWS 6
#define MR_MAXPP 1024         // the prototype plane of a 128 x 128 net (32 x 32)
#define MR_MAXCELL 256        // cells of the biggest grid (16 x 16)
#define MR_MAXGT 8

typedef struct {
    int batch, wpx, hpx;                  // the net input in pixels
    int nh, W[MR_MAXH], H[MR_MAXH];       // heads and their grids
    int sw[MR_MAXH], sh[MR_MAXH];         // stride of the convolution in front of the head, 0: mr_stride
    int C, NM, max, topk;
    double ta, tb, bg, cg, tmax;
    double gain[MR_MAXH], minside[MR_MAXH], maxside[MR_MAXH];
    int head_block, proto_block;          // the truth blocks of the heads and of [proto]
} mr_cfg;

static mr_cfg mr_cfg_default(int nh)
{
    mr_cfg c;
    int h;
    memset(&c, 0, sizeof c);
    c.batch = 2;
    c.wpx = 64;
    c.hpx = 32;
    c.nh = nh;
    c.C = 3;
    c.NM = 2;
    c.max = MR_MAXROWS;
    c.topk = 10;
    c.ta = 0.5;
    c.tb = 6;
    c.bg = 7.5;
    c.cg = 0.5;
    c.tmax = 6;
    c.head_block = 0;
    c.proto_block = 1;
    for (h = 0; h < MR_MAXH; ++h) {
        c.W[h] = c.H[h] = 4;
        c.gain[h] = 2.5;
        c.minside[h] = 0;
        c.maxside[h] = 1e9;
    }
    return c;
}

// the stride of the 1x1 convolution that turns `px` pixels into `grid` cells
static int mr_stride(int px, int grid)
{
    return grid > 1 ? (px - 1) / (grid - 1) : px;
}

static int mr_sw(const mr_cfg *c, int h)
{
    return c->sw[h] ? c->sw[h] : mr_stride(c->wpx, c->W[h]);
}

static int mr_sh(const mr_cfg *c, int h)
{
    return c->sh[h] ? c->sh[h] : mr_stride(c->hpx, c->H[h]);
}

static int mr_per(const mr_cfg *c)
{
    return 4 + c->C + c->NM;
}

static int mr_channels(const mr_cfg *c)
{
    return c->NM + c->nh * mr_per(c);
}

#define MR_PROTO 2
static int mr_hk(int h)
{
    return 5 + 3 * h;   // the layer index of head h
}

static void mr_cfg_text(char *buf, size_t n, const mr_cfg *c)
{
    int h, ch = mr_channels(c), per = mr_per(c);
    size_t o = (size_t)snprintf(buf, n,
                                "[net]\nbatch=%d\nheight=%d\nwidth=%d\nchannels=%d\nlearning_rate=0.001\nmomentum=0.9\ndecay=0.0005\npolicy=constant\nmax_batches=100\n\n"
                                "[convolutional]\nfilters=%d\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
                                "[convolutional]\nfilters=%d\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
                                "[proto]\ntruth_block=%d\n\n",
                                c->batch, c->hpx, c->wpx, ch, ch, c->NM, c->proto_block);
    for (h = 0; h < c->nh; ++h) {
        o += (size_t)snprintf(buf + o, n - o,
                              "[route]\nlayers=0\n\n[convolutional]\nfilters=%d\nsize=1\nstride_w=%d\nstride_h=%d\npad=0\nactivation=linear\n\n"
                              "[detect]\nclasses=%d\nmax=%d\ntopk=%d\ntal_alpha=%.9g\ntal_beta=%.9g\nbox_gain=%.9g\ncls_gain=%.9g\ntmax=%.9g\nmin_side=%.9g\nmax_side=%.9g\n"
                              "mask=%d\nproto=%d\nmask_gain=%.9g\ntruth_block=%d\n\n",
                              per, mr_sw(c, h), mr_sh(c, h), c->C, c->max, c->topk, c->ta, c->tb, c->bg, c->cg, c->tmax, c->minside[h], c->maxside[h], c->NM, MR_PROTO, c->gain[h],
                              c->head_block);
    }
}

// every convolution a selection: output f reads channel `from + f` of its input
static void mr_select(layer *cv, int from, int count)
{
    int f;
    memset(cv->weights, 0, (size_t)cv->nweights * sizeof(float));
    memset(cv->biases, 0, (size_t)cv->n * sizeof(float));
    for (f = 0; f < count; ++f) cv->weights[(size_t)f * cv->c + (size_t)(from + f)] = 1.0f;
}

static void mr_setup(network *net, const mr_cfg *c)
{
    int h, per = mr_per(c);
    mr_select(&net->layers[0], 0, mr_channels(c));
    mr_select(&net->layers[1], 0, c->NM);
    for (h = 0; h < c->nh; ++h) mr_select(&net->layers[mr_hk(h) - 1], c->NM + h * per, per);
}

// Parse the cfg, set the weights of the CPU net and, for a GPU net, move them over through a weights file.
static network *mr_open_text(const char *text, const mr_cfg *c, int gpu)
{
    network *net;
    mr_write("obj/maskref.cfg", text);
    net = mr_parse("obj/maskref.cfg", -1);
    mr_setup(net, c);
    if (gpu < 0) return net;
    h_save(net, "obj/maskref.w");
    free_network(net);
    net = mr_parse("obj/maskref.cfg", gpu);
    h_load_weights(net, "obj/maskref.w");
    remove("obj/maskref.w");
    return net;
}

static network *mr_open(const mr_cfg *c, int gpu)
{
    char text[8192];
    mr_cfg_text(text, sizeof text, c);
    return mr_open_text(text, c, gpu);
}

// ---------------------------------------------------------------- the oracle
typedef struct {
    int W, H, C, max, topk, netw, neth;
    double ta, tb, bg, cg, tmax, minside, maxside;
} moc;

typedef struct {
    double x, y, w, h;
} mob;

// forward-mode dual number: a value and its derivatives with respect to the four
// components (x, y, w, h) of the predicted box
typedef struct {
    double v, d[4];
} mdn;

static mdn mdn_c(double v)
{
    mdn r;
    memset(&r, 0, sizeof r);
    r.v = v;
    return r;
}

static mdn mdn_var(double v, int k)
{
    mdn r = mdn_c(v);
    r.d[k] = 1;
    return r;
}

static mdn mdn_add(mdn a, mdn b)
{
    mdn r;
    int k;
    r.v = a.v + b.v;
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] + b.d[k];
    return r;
}

static mdn mdn_sub(mdn a, mdn b)
{
    mdn r;
    int k;
    r.v = a.v - b.v;
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] - b.d[k];
    return r;
}

static mdn mdn_mul(mdn a, mdn b)
{
    mdn r;
    int k;
    r.v = a.v * b.v;
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] * b.v + a.v * b.d[k];
    return r;
}

static mdn mdn_div(mdn a, mdn b)
{
    mdn r;
    int k;
    r.v = a.v / b.v;
    for (k = 0; k < 4; ++k) r.d[k] = (a.d[k] * b.v - a.v * b.d[k]) / (b.v * b.v);
    return r;
}

static mdn mdn_atan(mdn a)
{
    mdn r;
    int k;
    r.v = atan(a.v);
    for (k = 0; k < 4; ++k) r.d[k] = a.d[k] / (1 + a.v * a.v);
    return r;
}

static mdn mdn_min(mdn a, mdn b)
{
    return a.v < b.v ? a : b;
}

static mdn mdn_max(mdn a, mdn b)
{
    return a.v > b.v ? a : b;
}

static mdn mdn_half(mdn a)
{
    return mdn_mul(a, mdn_c(0.5));
}

typedef struct {
    mdn ciou;
    double alpha;   // the alpha of the point (live), whichever alpha was used
} mo_res;

// CIoU of the box (bx, by, bw, bh) against the ground truth g. alpha_frozen < 0: alpha of the
// point. Alpha is a constant for the derivatives either way.
static mo_res mo_ciou(double bx, double by, double bw, double bh, mob g, double alpha_frozen)
{
    const double eps = 1e-9, pi = 3.14159265358979323846;
    mdn x = mdn_var(bx, 0), y = mdn_var(by, 1), w = mdn_var(bw, 2), h = mdn_var(bh, 3);
    mdn l = mdn_sub(x, mdn_half(w)), r = mdn_add(x, mdn_half(w)), t = mdn_sub(y, mdn_half(h)), b = mdn_add(y, mdn_half(h));
    mdn gl = mdn_c(g.x - g.w / 2), gr = mdn_c(g.x + g.w / 2), gt = mdn_c(g.y - g.h / 2), gb = mdn_c(g.y + g.h / 2);
    mdn ow = mdn_sub(mdn_min(r, gr), mdn_max(l, gl));
    mdn oh = mdn_sub(mdn_min(b, gb), mdn_max(t, gt));
    mdn inter = (ow.v > 0 && oh.v > 0) ? mdn_mul(ow, oh) : mdn_c(0);
    mdn uni = mdn_sub(mdn_add(mdn_mul(w, h), mdn_c(g.w * g.h)), inter);
    mdn iou = mdn_div(inter, mdn_add(uni, mdn_c(eps)));
    mdn cw = mdn_sub(mdn_max(r, gr), mdn_min(l, gl));
    mdn ch = mdn_sub(mdn_max(b, gb), mdn_min(t, gt));
    mdn c2 = mdn_add(mdn_add(mdn_mul(cw, cw), mdn_mul(ch, ch)), mdn_c(eps));
    mdn dx = mdn_sub(x, mdn_c(g.x)), dy = mdn_sub(y, mdn_c(g.y));
    mdn rho2 = mdn_add(mdn_mul(dx, dx), mdn_mul(dy, dy));
    mdn th = mdn_sub(mdn_atan(mdn_c(g.w / g.h)), mdn_atan(mdn_div(w, h)));
    mdn v = mdn_mul(mdn_c(4 / (pi * pi)), mdn_mul(th, th));
    mo_res out;
    out.alpha = v.v / (1 - iou.v + v.v + eps);
    out.ciou = mdn_sub(mdn_sub(iou, mdn_div(rho2, c2)), mdn_mul(mdn_c(alpha_frozen >= 0 ? alpha_frozen : out.alpha), v));
    return out;
}

static double mo_sig(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

// the decoded box of cell `cell` from the raw values of one image
static void mo_pred(const moc *c, const double *raw, int cell, double *bx, double *by, double *bw, double *bh)
{
    int cells = c->W * c->H, i = cell % c->W, j = cell / c->W;
    double tw = raw[2 * cells + cell], th = raw[3 * cells + cell];
    tw = tw < -c->tmax ? -c->tmax : (tw > c->tmax ? c->tmax : tw);
    th = th < -c->tmax ? -c->tmax : (th > c->tmax ? c->tmax : th);
    *bx = (i + 2 * mo_sig(raw[cell]) - 0.5) / c->W;
    *by = (j + 2 * mo_sig(raw[cells + cell]) - 0.5) / c->H;
    *bw = exp(tw) / c->W;
    *bh = exp(th) / c->H;
}

typedef struct {
    int n;                                        // eligible ground truths
    mob g[MR_MAXGT];
    int row[MR_MAXGT];                            // the row of the truth block of each eligible ground truth
    int cls[MR_MAXGT];
    double m[MR_MAXGT][MR_MAXCELL], u[MR_MAXGT][MR_MAXCELL], alpha[MR_MAXGT][MR_MAXCELL];
    char cand[MR_MAXGT][MR_MAXCELL], keep[MR_MAXGT][MR_MAXCELL];
    int owner[MR_MAXCELL];                        // the ground truth that owns the cell, -1
    double t[MR_MAXCELL];
    double T;
    int npos, nconf, later_wins, earlier_wins;    // positives; cells kept by several ground truths and who won them
} moa;

// The assignment of one image. 0: a decision of the case lies inside rounding (why says which).
static int mo_assign(const moc *c, const double *raw, const float *rows, moa *A, const char **why)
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
        if (A->n == MR_MAXGT) break;
        A->g[A->n].x = x; A->g[A->n].y = y; A->g[A->n].w = w; A->g[A->n].h = h;
        A->cls[A->n] = (int)cl;
        A->row[A->n] = k;
        ++A->n;
    }
    for (g = 0; g < A->n; ++g) {
        const mob *b = &A->g[g];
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
            mo_res r;
            if (!A->cand[g][cell]) continue;
            mo_pred(c, raw, cell, &bx, &by, &bw, &bh);
            r = mo_ciou(bx, by, bw, bh, *b, -1);
            ciou = r.ciou.v;
            if (fabs(ciou) < 1e-4) { *why = "a CIoU within 1e-4 of 0"; return 0; }
            s = mo_sig(raw[(4 + A->cls[g]) * cells + cell]);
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
static double mo_loss(const moc *c, const double *raw, const moa *A)
{
    int cells = c->W * c->H, cell, k;
    double norm = A->T > 1 ? A->T : 1, box = 0, cls = 0;
    for (cell = 0; cell < cells; ++cell) {
        int g = A->owner[cell];
        double bx, by, bw, bh;
        if (g >= 0) {
            mo_res r;
            mo_pred(c, raw, cell, &bx, &by, &bw, &bh);
            r = mo_ciou(bx, by, bw, bh, A->g[g], A->alpha[g][cell]);
            box += A->t[cell] * (1 - r.ciou.v);
        }
        for (k = 0; k < c->C; ++k) {
            double p = mo_sig(raw[(4 + k) * cells + cell]), y = (g >= 0 && A->cls[g] == k) ? A->t[cell] : 0;
            p = p < 1e-7 ? 1e-7 : (p > 1 - 1e-7 ? 1 - 1e-7 : p);
            cls -= y * log(p) + (1 - y) * log(1 - p);
        }
    }
    return (c->bg * box + c->cg * cls) / norm;
}

// minus the gradient of mo_loss with respect to the raw values, in closed form
static void mo_delta(const moc *c, const double *raw, const moa *A, double *delta)
{
    int cells = c->W * c->H, cell, k;
    double norm = A->T > 1 ? A->T : 1;
    memset(delta, 0, (size_t)(4 + c->C) * cells * sizeof(double));
    for (cell = 0; cell < cells; ++cell) {
        int g = A->owner[cell];
        for (k = 0; k < c->C; ++k) {
            double p = mo_sig(raw[(4 + k) * cells + cell]), y = (g >= 0 && A->cls[g] == k) ? A->t[cell] : 0;
            delta[(4 + k) * cells + cell] = c->cg / norm * (y - p);
        }
        if (g >= 0) {
            double bx, by, bw, bh, w = c->bg * A->t[cell] / norm;
            double px = mo_sig(raw[cell]), py = mo_sig(raw[cells + cell]);
            double tw = raw[2 * cells + cell], th = raw[3 * cells + cell];
            mo_res r;
            mo_pred(c, raw, cell, &bx, &by, &bw, &bh);
            r = mo_ciou(bx, by, bw, bh, A->g[g], A->alpha[g][cell]);
            delta[cell] = w * r.ciou.d[0] * (2.0 / c->W) * px * (1 - px);
            delta[cells + cell] = w * r.ciou.d[1] * (2.0 / c->H) * py * (1 - py);
            delta[2 * cells + cell] = (tw < -c->tmax || tw > c->tmax) ? 0 : w * r.ciou.d[2] * bw;
            delta[3 * cells + cell] = (th < -c->tmax || th > c->tmax) ? 0 : w * r.ciou.d[3] * bh;
        }
    }
}

static moc mr_oc(const mr_cfg *c, int h)
{
    moc o;
    o.W = c->W[h]; o.H = c->H[h]; o.C = c->C; o.max = c->max; o.topk = c->topk; o.netw = c->wpx; o.neth = c->hpx;
    o.ta = c->ta; o.tb = c->tb; o.bg = c->bg; o.cg = c->cg; o.tmax = c->tmax; o.minside = c->minside[h]; o.maxside = c->maxside[h];
    return o;
}

// ---------------------------------------------------------------- the oracle: the mask term
// One positive of a head: the cell, the row of the truth block, the crop in plane pixels, the number of pixels in it.
typedef struct {
    int cell, row, n;
    double x1, x2, y1, y2;
} mm_pos;

// the pixel centre p + .5 lies in [lo, hi): the lower edge is in, the upper one is out
static int mm_in(double lo, double hi, int p)
{
    return p + 0.5 >= lo && p + 0.5 < hi;
}

// The positives (owner >= 0 and t > 0) of one head and image, with their crops; the pixels of a crop are counted by a
// walk over the whole plane. *clear = 0 when a pixel centre lies within 1e-4 of a crop edge without sitting exactly on it.
static int mm_positives(const mr_cfg *c, int h, const moa *A, const float *rows, mm_pos *out, int *clear)
{
    int Wp = c->wpx / 4, Hp = c->hpx / 4, cells = c->W[h] * c->H[h], cell, np = 0, px, py, q;
    *clear = 1;
    for (cell = 0; cell < cells; ++cell) {
        int g = A->owner[cell];
        const float *r;
        mm_pos *P;
        double gx, gy, gw, gh, edge[4];
        if (g < 0 || !(A->t[cell] > 0)) continue;
        P = &out[np++];
        P->cell = cell;
        P->row = A->row[g];
        r = rows + 5 * P->row;
        gx = r[0]; gy = r[1]; gw = r[2]; gh = r[3];
        P->x1 = (gx - gw / 2) * Wp;
        P->x2 = (gx + gw / 2) * Wp;
        P->y1 = (gy - gh / 2) * Hp;
        P->y2 = (gy + gh / 2) * Hp;
        P->n = 0;
        for (py = 0; py < Hp; ++py) {
            for (px = 0; px < Wp; ++px) P->n += mm_in(P->x1, P->x2, px) && mm_in(P->y1, P->y2, py);
        }
        for (px = 0; px < (Wp > Hp ? Wp : Hp); ++px) {
            edge[0] = px + 0.5 - P->x1; edge[1] = px + 0.5 - P->x2; edge[2] = px + 0.5 - P->y1; edge[3] = px + 0.5 - P->y2;
            for (q = 0; q < 4; ++q) {
                if (fabs(edge[q]) < 1e-4 && edge[q] != 0) *clear = 0;
            }
        }
    }
    return np;
}

// The mask term of one head and image: gain / norm * sum over the positives of the mean over the crop of
// BCE(z, plane == row + 1), z = sum_k coef_k proto_k, BCE = softplus(z) - y z. coef: NM * cells doubles, proto: NM * pp
// doubles. dcoef and dproto (when not NULL) collect minus the gradient (D9: c (sigmoid(z) - y) proto_k and c (sigmoid(z) -
// y) coef_k, c = gain / (norm n)). only_cell >= 0: only the positive of that cell; only_pixel >= 0: only the terms of that
// pixel: the other terms do not depend on a coefficient of that cell or a prototype entry at that pixel, so they cancel in a
// central difference.
static double mm_term(const mr_cfg *c, int h, const moa *A, const float *plane, const mm_pos *pl, int np, const double *coef, const double *proto, double *dcoef, double *dproto,
                      int only_cell, int only_pixel)
{
    int Wp = c->wpx / 4, Hp = c->hpx / 4, pp = Wp * Hp, cells = c->W[h] * c->H[h], NM = c->NM, i, k, p;
    double norm = A->T > 1 ? A->T : 1, total = 0;
    for (i = 0; i < np; ++i) {
        const mm_pos *P = &pl[i];
        double loss = 0, cc;
        if (only_cell >= 0 && P->cell != only_cell) continue;
        if (P->n == 0) continue;
        cc = c->gain[h] / (norm * P->n);
        for (p = 0; p < pp; ++p) {
            double z = 0, y, s;
            if (only_pixel >= 0 && p != only_pixel) continue;
            if (!(mm_in(P->x1, P->x2, p % Wp) && mm_in(P->y1, P->y2, p / Wp))) continue;
            for (k = 0; k < NM; ++k) z += coef[k * cells + P->cell] * proto[k * pp + p];
            y = plane[p] == (float)(P->row + 1) ? 1 : 0;
            loss += (z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))) - y * z;
            if (dcoef && dproto) {
                s = 1 / (1 + exp(-z));
                for (k = 0; k < NM; ++k) {
                    dcoef[k * cells + P->cell] -= cc * (s - y) * proto[k * pp + p];
                    dproto[k * pp + p] -= cc * (s - y) * coef[k * cells + P->cell];
                }
            }
        }
        total += loss / P->n;
    }
    (void)Hp;
    return c->gain[h] / norm * total;
}

// ---------------------------------------------------------------- the cases
typedef struct {
    char name[64];
    mr_cfg cfg;
    float rows[2][5 * MR_MAXROWS];            // per image: the truth row the loader would write
    float plane[2][MR_MAXPP];                 // per image: the ground-truth plane
    float proto[2][MR_MAXNM * MR_MAXPP];      // per image: NM prototype planes
    float raw[MR_MAXH][2][7 * MR_MAXCELL];    // per head and image: (4 + C) planes of cells
    float coef[MR_MAXH][2][MR_MAXNM * MR_MAXCELL];
    int overlap;                              // two objects of a plane were painted over each other
    int nrows[2];                             // rows before the terminator, valid or not
} mr_case;

typedef struct {
    moa A[MR_MAXH][2];
    mm_pos pos[MR_MAXH][2][MR_MAXCELL];
    int np[MR_MAXH][2];
} mr_assign;

// the oracle on every head and image; 0 when a decision of the case lies inside rounding
static int mr_oracle_all(const mr_case *cs, mr_assign *A, const char **why)
{
    const mr_cfg *c = &cs->cfg;
    int h, b, k, cl;
    double raw[7 * MR_MAXCELL];
    for (h = 0; h < c->nh; ++h) {
        moc o = mr_oc(c, h);
        int n = (4 + c->C) * c->W[h] * c->H[h];
        for (b = 0; b < c->batch; ++b) {
            for (k = 0; k < n; ++k) raw[k] = cs->raw[h][b][k];
            if (!mo_assign(&o, raw, cs->rows[b], &A->A[h][b], why)) return 0;
            A->np[h][b] = mm_positives(c, h, &A->A[h][b], cs->rows[b], A->pos[h][b], &cl);
            if (!cl) {
                *why = "a pixel centre within 1e-4 of a crop edge";
                return 0;
            }
        }
    }
    return 1;
}

// ---------------------------------------------------------------- drawing a case
static uint32_t mr_rs;

static double mr_u(void)
{
    mr_rs = h_hash(mr_rs * 747796405U + 2891336453U);
    return (double)(mr_rs >> 8) * (1.0 / 16777216.0);
}

static int mr_i(int n)
{
    return (int)(mr_u() * n);
}

static void mr_put(float *rows, int k, double x, double y, double w, double h, double cl)
{
    float *r = rows + 5 * k;
    r[0] = (float)x; r[1] = (float)y; r[2] = (float)w; r[3] = (float)h; r[4] = (float)cl;
}

// A valid row, of the kinds the loss must handle: ordinary, smaller than a plane pixel, hanging over the edge, almost full.
static void mr_valid_row(float *rows, int k, int C)
{
    double x, y, w, h, u = mr_u();
    if (u < 0.5) {
        x = 0.12 + 0.76 * mr_u(); y = 0.12 + 0.76 * mr_u(); w = 0.12 + 0.55 * mr_u(); h = 0.12 + 0.55 * mr_u();
    } else if (u < 0.65) {
        x = 0.1 + 0.8 * mr_u(); y = 0.1 + 0.8 * mr_u(); w = 0.03 + 0.06 * mr_u(); h = 0.03 + 0.06 * mr_u();
    } else if (u < 0.9) {
        x = mr_i(2) ? 0.02 + 0.2 * mr_u() : 0.78 + 0.2 * mr_u();
        y = mr_i(2) ? 0.02 + 0.2 * mr_u() : 0.78 + 0.2 * mr_u();
        w = 0.4 + 0.5 * mr_u(); h = 0.4 + 0.5 * mr_u();
    } else {
        x = 0.4 + 0.2 * mr_u(); y = 0.4 + 0.2 * mr_u(); w = 0.85 + 0.15 * mr_u(); h = 0.85 + 0.15 * mr_u();
    }
    mr_put(rows, k, x, y, w, h, mr_i(C));
}

// a row that the loss must skip: size 0, a class outside, h > 1, x > 1 (x is never 0: that ends the list)
static void mr_invalid_row(float *rows, int k, int C)
{
    switch (mr_i(4)) {
    case 0: mr_put(rows, k, 0.5, 0.5, 0.0, 0.3, 1); break;
    case 1: mr_put(rows, k, 0.4, 0.6, 0.3, 0.3, C); break;
    case 2: mr_put(rows, k, 0.5, 0.5, 0.3, 1.2, 0); break;
    default: mr_put(rows, k, 1.2, 0.5, 0.3, 0.3, 1); break;
    }
}

static void mr_gen_rows(mr_case *cs, int b)
{
    int nvalid = mr_i(5), ninv = mr_i(3), total, k, placed = 0;
    int inv[MR_MAXROWS];
    if (nvalid + ninv > MR_MAXROWS) ninv = MR_MAXROWS - nvalid;
    total = nvalid + ninv;
    memset(cs->rows[b], 0, sizeof cs->rows[b]);
    for (k = 0; k < MR_MAXROWS; ++k) inv[k] = 0;
    while (placed < ninv) {
        k = mr_i(total);
        if (!inv[k]) {
            inv[k] = 1;
            ++placed;
        }
    }
    for (k = 0; k < total; ++k) {
        if (inv[k]) mr_invalid_row(cs->rows[b], k, cs->cfg.C);
        else mr_valid_row(cs->rows[b], k, cs->cfg.C);
    }
    cs->nrows[b] = total;
}

// Half the planes hold a random index in every pixel (objects of any shape, overlapping, some indices belong to no object);
// the others paint the box of each row, a pixel centre rule and a jitter of up to half a pixel, the later row over the earlier.
static void mr_gen_plane(mr_case *cs, int b)
{
    int Wp = cs->cfg.wpx / 4, Hp = cs->cfg.hpx / 4, pp = Wp * Hp, n = cs->nrows[b], p, j;
    float *pl = cs->plane[b];
    memset(pl, 0, sizeof cs->plane[b]);
    if (mr_i(2) == 0) {
        for (p = 0; p < pp; ++p) pl[p] = (float)mr_i(n + 2);
        return;
    }
    for (j = 0; j < n; ++j) {
        const float *r = cs->rows[b] + 5 * j;
        double x1, x2, y1, y2;
        if (mr_u() < 0.2) continue;   // an object missing from the plane
        if (r[2] > 0 && r[3] > 0 && r[3] <= 1 && r[0] <= 1) {
            x1 = ((double)r[0] - r[2] / 2) * Wp + mr_u() - 0.5; x2 = ((double)r[0] + r[2] / 2) * Wp + mr_u() - 0.5;
            y1 = ((double)r[1] - r[3] / 2) * Hp + mr_u() - 0.5; y2 = ((double)r[1] + r[3] / 2) * Hp + mr_u() - 0.5;
        } else {
            x1 = Wp * mr_u() * 0.5; x2 = x1 + 1 + Wp * 0.4 * mr_u(); y1 = Hp * mr_u() * 0.5; y2 = y1 + 1 + Hp * 0.4 * mr_u();
        }
        for (p = 0; p < pp; ++p) {
            if (mm_in(x1, x2, p % Wp) && mm_in(y1, y2, p / Wp)) {
                if (pl[p] != 0) cs->overlap = 1;
                pl[p] = (float)(j + 1);
            }
        }
    }
    for (p = 0; p < pp; ++p) {
        if (mr_u() < 0.04) pl[p] = (float)mr_i(n + 2);
    }
}

// The raw box and class values of head h, image b: a cell predicts, three times in four (half the times with tal_beta 0), about
// the nearest eligible ground truth of its image; otherwise anything.
static void mr_gen_raw(mr_case *cs, int h, int b)
{
    const mr_cfg *c = &cs->cfg;
    int W = c->W[h], H = c->H[h], cells = W * H, C = c->C, cell, k, ch;
    for (cell = 0; cell < cells; ++cell) {
        int near = -1;
        double best = 1e30, tgt[4] = {0, 0, 0, 0}, u[7];
        int use_gt = c->tb == 0 ? (int)(mr_u() < 0.5) : (int)(mr_u() < 0.75);
        for (ch = 0; ch < 7; ++ch) u[ch] = 2 * mr_u() - 1;
        for (k = 0; k < c->max; ++k) {
            const float *r = cs->rows[b] + 5 * k;
            double dx, dy, d, side;
            if (r[0] == 0) break;
            if (!(r[2] > 0 && r[2] <= 1 && r[3] > 0 && r[3] <= 1 && r[0] >= 0 && r[0] <= 1 && r[1] >= 0 && r[1] <= 1 && r[4] >= 0 && r[4] < C)) continue;
            side = r[2] * c->wpx > r[3] * c->hpx ? r[2] * c->wpx : r[3] * c->hpx;
            if (!(side >= c->minside[h] && side < c->maxside[h])) continue;
            dx = ((cell % W + 0.5) / W - r[0]);
            dy = ((cell / W + 0.5) / H - r[1]);
            d = dx * dx + dy * dy;
            if (d < best) {
                best = d;
                near = k;
                tgt[0] = r[0] * W - cell % W + 0.5;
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
            cs->raw[h][b][ch * cells + cell] = (float)v;
        }
    }
}

static void mr_gen_values(mr_case *cs)
{
    const mr_cfg *c = &cs->cfg;
    int b, h, k, pp = (c->wpx / 4) * (c->hpx / 4);
    for (b = 0; b < c->batch; ++b) {
        for (k = 0; k < c->NM * pp; ++k) cs->proto[b][k] = (float)(2.4 * (mr_u() - 0.5));
        for (h = 0; h < c->nh; ++h) {
            int cells = c->W[h] * c->H[h];
            mr_gen_raw(cs, h, b);
            for (k = 0; k < c->NM * cells; ++k) cs->coef[h][b][k] = (float)(3.0 * (mr_u() - 0.5));
        }
    }
}

static int mr_windows;          // 1: three heads with the windows [0, 16), [16, 32), [32, 1e9) of ground-truth sizes
static int mr_forced;           // 1: the net is mr_forced_cfg, only rows and values are drawn
static mr_cfg mr_forced_cfg;

static void mr_draw(mr_case *cs, int seed)
{
    static const int grids[3][2] = {{4, 4}, {2, 2}, {3, 5}};
    mr_cfg c = mr_cfg_default(mr_windows ? 3 + 0 * mr_i(3) : 1 + mr_i(3));
    int h, b;
    memset(cs, 0, sizeof *cs);
    c.wpx = mr_i(2) ? 64 : 32;
    c.hpx = 32;
    c.NM = 1 + mr_i(MR_MAXNM);
    c.C = 2 + mr_i(2);
    for (h = 0; h < c.nh; ++h) {
        int g = mr_i(3);
        static const double gains[3] = {2.5, 1.25, 4.0};
        c.W[h] = grids[g][0];
        c.H[h] = grids[g][1];
        c.gain[h] = gains[mr_i(3)];
    }
    if (mr_i(2)) {
        c.bg = 3.25; c.cg = 1.5;
    }
    if (mr_i(4) == 0) c.ta = 1;
    if (mr_i(8) == 0) c.tb = 0;
    else if (mr_i(5) == 0) c.tb = 2;
    if (mr_i(8) == 0) c.topk = 3;
    if (mr_i(5) == 0) {
        c.head_block = 1;
        c.proto_block = 0;
    }
    if (mr_windows) {
        static const double lo[3] = {0, 16, 32}, hi[3] = {16, 32, 1e9};
        for (h = 0; h < 3; ++h) {
            c.minside[h] = lo[h];
            c.maxside[h] = hi[h];
        }
    }
    if (mr_forced) c = mr_forced_cfg;
    cs->cfg = c;
    snprintf(cs->name, sizeof cs->name, "case %d (%d heads, NM %d, C %d, %dx%d)", seed, c.nh, c.NM, c.C, c.wpx, c.hpx);
    for (b = 0; b < c.batch; ++b) {
        mr_gen_rows(cs, b);
        mr_gen_plane(cs, b);
    }
    mr_gen_values(cs);
}

// A case whose decisions are all clear: drawn again until they are. Returns the number of draws, -1 when none works.
static int mr_make(int seed, mr_case *cs, mr_assign *A)
{
    int attempt;
    const char *why = "";
    for (attempt = 1; attempt <= 300; ++attempt) {
        mr_rs = h_hash((uint32_t)seed * 7919U + (uint32_t)attempt * 104729U + 12345U);
        mr_draw(cs, seed);
        if (mr_oracle_all(cs, A, &why)) return attempt;
    }
    printf("  no unambiguous draw for case %d: %s\n", seed, why);
    return -1;
}

// ---------------------------------------------------------------- running a case on a net
// the heads' blocks and [proto]'s, from the hand numbers of the layout: block 0 first
static void mr_offsets(const mr_cfg *c, int *hoff, int *poff, int *total)
{
    int nrow = 5 * c->max, pp = (c->wpx / 4) * (c->hpx / 4);
    *hoff = c->head_block < c->proto_block ? 0 : pp;
    *poff = c->head_block < c->proto_block ? nrow : 0;
    *total = nrow + pp;
}

// image b of the net is image first + b of the case
static void mr_feed(network *net, const mr_case *cs, int first)
{
    const mr_cfg *c = &cs->cfg;
    int b, h, k, ch, i, j, py, px, wp = c->wpx / 4, hp = c->hpx / 4, per = mr_per(c), CH = mr_channels(c);
    memset(net->input, 0, (size_t)net->inputs * net->batch * sizeof(float));
    for (b = 0; b < net->batch; ++b) {
        int cb = first + b;
        for (k = 0; k < c->NM; ++k) {
            for (py = 0; py < hp; ++py) {
                for (px = 0; px < wp; ++px) net->input[((size_t)(b * CH + k) * c->hpx + (size_t)4 * py) * c->wpx + (size_t)4 * px] = cs->proto[cb][k * wp * hp + py * wp + px];
            }
        }
        for (h = 0; h < c->nh; ++h) {
            int cells = c->W[h] * c->H[h], sw = mr_sw(c, h), sh = mr_sh(c, h);
            for (ch = 0; ch < per; ++ch) {
                int chan = c->NM + h * per + ch;
                for (j = 0; j < c->H[h]; ++j) {
                    for (i = 0; i < c->W[h]; ++i) {
                        float v = ch < 4 + c->C ? cs->raw[h][cb][ch * cells + j * c->W[h] + i] : cs->coef[h][cb][(ch - 4 - c->C) * cells + j * c->W[h] + i];
                        net->input[((size_t)(b * CH + chan) * c->hpx + (size_t)j * sh) * c->wpx + (size_t)i * sw] = v;
                    }
                }
            }
        }
    }
}

static void mr_set_truth(network *net, const mr_case *cs, int first)
{
    const mr_cfg *c = &cs->cfg;
    int b, hoff, poff, total, pp = (c->wpx / 4) * (c->hpx / 4);
    mr_offsets(c, &hoff, &poff, &total);
    memset(net->truth, 0, (size_t)net->truths * net->batch * sizeof(float));
    for (b = 0; b < net->batch; ++b) {
        memcpy(net->truth + (size_t)b * total + hoff, cs->rows[first + b], 5 * (size_t)c->max * sizeof(float));
        memcpy(net->truth + (size_t)b * total + poff, cs->plane[first + b], (size_t)pp * sizeof(float));
    }
}

typedef struct {
    int nh, batch;
    float cost[MR_MAXH];
    uint32_t cost_bits[MR_MAXH];   // copied from memory: -Ofast on clang folds a finiteness test of a float that is later used in arithmetic
    float *out[MR_MAXH], *delta[MR_MAXH];
    int nout[MR_MAXH];
    float *pdelta;
    int npd;
} mr_run;

static void mr_run_free(mr_run *r)
{
    int h;
    for (h = 0; h < r->nh; ++h) {
        free(r->out[h]);
        free(r->delta[h]);
    }
    free(r->pdelta);
    memset(r, 0, sizeof *r);
}

static mr_run mr_copy_run(network *net, const mr_cfg *c)
{
    mr_run r;
    layer *p = &net->layers[MR_PROTO];
    int h;
    memset(&r, 0, sizeof r);
    r.nh = c->nh;
    r.batch = net->batch;
    for (h = 0; h < c->nh; ++h) {
        layer *l = &net->layers[mr_hk(h)];
        r.nout[h] = l->batch * l->outputs;
        r.cost[h] = l->cost[0];
        memcpy(&r.cost_bits[h], l->cost, sizeof r.cost_bits[h]);
        r.out[h] = malloc((size_t)r.nout[h] * sizeof(float));
        r.delta[h] = malloc((size_t)r.nout[h] * sizeof(float));
        memcpy(r.out[h], l->output, (size_t)r.nout[h] * sizeof(float));
        memcpy(r.delta[h], l->delta, (size_t)r.nout[h] * sizeof(float));
    }
    r.npd = p->batch * p->outputs;
    r.pdelta = malloc((size_t)r.npd * sizeof(float));
    memcpy(r.pdelta, p->delta, (size_t)r.npd * sizeof(float));
    return r;
}

// feed the case (images first, first + 1, ...), train = 1, forward
static mr_run mr_forward(network *net, const mr_case *cs, int first)
{
    mr_feed(net, cs, first);
    mr_set_truth(net, cs, first);
    net->train = 1;
    forward_network(net);
    return mr_copy_run(net, &cs->cfg);
}

// ---------------------------------------------------------------- checking a run against the oracle
// the case's values of image b as doubles
static void mr_doubles(const float *a, int n, double *d)
{
    int k;
    for (k = 0; k < n; ++k) d[k] = a[k];
}

// The cost of head h on image cb of the case: M2a plus the mask term; ref (4 + C + NM planes) the oracle's delta of the head's
// input on that image; dproto adds the head's share of the prototype delta (NM * pp doubles).
static double mr_head_oracle(const mr_case *cs, const mr_assign *A, int h, int cb, double *ref, double *dproto)
{
    const mr_cfg *c = &cs->cfg;
    moc o = mr_oc(c, h);
    int cells = c->W[h] * c->H[h], C = c->C, NM = c->NM, pp = (c->wpx / 4) * (c->hpx / 4), k;
    double raw[7 * MR_MAXCELL], coef[MR_MAXNM * MR_MAXCELL], proto[MR_MAXNM * MR_MAXPP], dcoef[MR_MAXNM * MR_MAXCELL], cost;
    mr_doubles(cs->raw[h][cb], (4 + C) * cells, raw);
    mr_doubles(cs->coef[h][cb], NM * cells, coef);
    mr_doubles(cs->proto[cb], NM * pp, proto);
    memset(dcoef, 0, sizeof dcoef);
    cost = mo_loss(&o, raw, &A->A[h][cb]);
    mo_delta(&o, raw, &A->A[h][cb], ref);
    cost += mm_term(c, h, &A->A[h][cb], cs->plane[cb], A->pos[h][cb], A->np[h][cb], coef, proto, dcoef, dproto, -1, -1);
    for (k = 0; k < NM * cells; ++k) ref[(4 + C) * cells + k] = dcoef[k];
    return cost;
}

// output, cost and every delta entry of the run against the oracle (case images first .. first + net batch - 1)
static void mr_check_oracle(int sec, const char *label, const mr_case *cs, const mr_assign *A, const mr_run *r, int first, double *worst_cost, double *worst_delta)
{
    const mr_cfg *c = &cs->cfg;
    int h, b, k, per = mr_per(c), pp = (c->wpx / 4) * (c->hpx / 4), NM = c->NM, C = c->C;
    int bad_pd = 0, first_pd = -1;
    double *pref = calloc((size_t)r->batch * NM * pp, sizeof(double));
    for (h = 0; h < c->nh; ++h) {
        int cells = c->W[h] * c->H[h], n = per * cells, bad_out = 0, bad_delta = 0, first_bad = -1;
        double cost = 0;
        for (b = 0; b < r->batch; ++b) {
            double ref[(7 + MR_MAXNM) * MR_MAXCELL], raw[7 * MR_MAXCELL];
            cost += mr_head_oracle(cs, A, h, first + b, ref, pref + (size_t)b * NM * pp);
            mr_doubles(cs->raw[h][first + b], (4 + C) * cells, raw);
            for (k = 0; k < n; ++k) {
                int ch = k / cells;
                double e = fabs((double)r->delta[h][(size_t)b * n + k] - ref[k]), tol = 1e-4 * (fabs(ref[k]) > 1 ? fabs(ref[k]) : 1), want;
                if (!mr_fin(r->delta[h][(size_t)b * n + k]) || e > tol) {
                    if (first_bad < 0) first_bad = b * n + k;
                    ++bad_delta;
                }
                if (worst_delta && e > *worst_delta) *worst_delta = e;
                if (ch < 4 + C) want = (ch == 2 || ch == 3) ? raw[k] : 1.0 / (1.0 + exp(-raw[k]));
                else want = cs->coef[h][first + b][k - (4 + C) * cells];
                if (fabs((double)r->out[h][(size_t)b * n + k] - want) > 1e-5) ++bad_out;
            }
        }
        MR_CHECK(sec, bad_out == 0, "%s head %d: %d of %d output values differ from the sigmoid, the raw value or the coefficient of the contract", label, h, bad_out, n * r->batch);
        MR_CHECK(sec, !!((r->cost_bits[h] & 0x7f800000U) != 0x7f800000U) && mr_close(r->cost[h], cost, 1e-4), "%s head %d: *l.cost %.7g, oracle %.7g", label, h, r->cost[h], cost);
        MR_CHECK(sec, bad_delta == 0, "%s head %d: %d of %d delta entries differ from the oracle (the first at %d: %.6g)", label, h, bad_delta, n * r->batch, first_bad,
                 first_bad >= 0 ? (double)r->delta[h][first_bad] : 0.0);
        if (worst_cost) {
            double e = fabs((double)r->cost[h] - cost) / (fabs(cost) > 1 ? fabs(cost) : 1);
            if (e > *worst_cost) *worst_cost = e;
        }
    }
    for (k = 0; k < r->batch * NM * pp; ++k) {
        double e = fabs((double)r->pdelta[k] - pref[k]), tol = 1e-4 * (fabs(pref[k]) > 1 ? fabs(pref[k]) : 1);
        if (!mr_fin(r->pdelta[k]) || e > tol) {
            if (first_pd < 0) first_pd = k;
            ++bad_pd;
        }
        if (worst_delta && e > *worst_delta) *worst_delta = e;
    }
    MR_CHECK(sec, bad_pd == 0, "%s: %d of %d prototype delta entries differ from the oracle (the first at %d: %.6g, oracle %.6g)", label, bad_pd, r->batch * NM * pp, first_pd,
             first_pd >= 0 ? (double)r->pdelta[first_pd] : 0.0, first_pd >= 0 ? pref[first_pd] : 0.0);
    free(pref);
}

// the coefficient and prototype deltas against minus central differences of the oracle's mask term
static void mr_check_fd(const char *label, const mr_case *cs, const mr_assign *A, const mr_run *r, double *worst, int *nentries)
{
    const mr_cfg *c = &cs->cfg;
    int b, h, k, p, cell, per = mr_per(c), pp = (c->wpx / 4) * (c->hpx / 4), NM = c->NM, C = c->C, bad = 0, first_bad = -1;
    const double step = 1e-5;
    for (b = 0; b < r->batch; ++b) {
        double coef[MR_MAXH][MR_MAXNM * MR_MAXCELL], proto[MR_MAXNM * MR_MAXPP];
        mr_doubles(cs->proto[b], NM * pp, proto);
        for (h = 0; h < c->nh; ++h) mr_doubles(cs->coef[h][b], NM * c->W[h] * c->H[h], coef[h]);
        for (h = 0; h < c->nh; ++h) {
            int cells = c->W[h] * c->H[h], n = per * cells;
            for (k = 0; k < NM; ++k) {
                for (cell = 0; cell < cells; ++cell) {
                    double lp, lm, fd, e, got = r->delta[h][(size_t)b * n + (size_t)(4 + C + k) * cells + cell];
                    coef[h][k * cells + cell] += step;
                    lp = mm_term(c, h, &A->A[h][b], cs->plane[b], A->pos[h][b], A->np[h][b], coef[h], proto, 0, 0, cell, -1);
                    coef[h][k * cells + cell] -= 2 * step;
                    lm = mm_term(c, h, &A->A[h][b], cs->plane[b], A->pos[h][b], A->np[h][b], coef[h], proto, 0, 0, cell, -1);
                    coef[h][k * cells + cell] += step;
                    fd = -(lp - lm) / (2 * step);
                    e = fabs(got - fd);
                    if (e > *worst) *worst = e;
                    if (!mr_fin((float)got) || e > 1e-3 * (fabs(fd) > 1 ? fabs(fd) : 1)) {
                        if (first_bad < 0) first_bad = 0;
                        ++bad;
                    }
                    ++*nentries;
                }
            }
        }
        for (k = 0; k < NM; ++k) {
            for (p = 0; p < pp; ++p) {
                double lp = 0, lm = 0, fd, e, got = r->pdelta[(size_t)b * NM * pp + (size_t)k * pp + p];
                proto[k * pp + p] += step;
                for (h = 0; h < c->nh; ++h) lp += mm_term(c, h, &A->A[h][b], cs->plane[b], A->pos[h][b], A->np[h][b], coef[h], proto, 0, 0, -1, p);
                proto[k * pp + p] -= 2 * step;
                for (h = 0; h < c->nh; ++h) lm += mm_term(c, h, &A->A[h][b], cs->plane[b], A->pos[h][b], A->np[h][b], coef[h], proto, 0, 0, -1, p);
                proto[k * pp + p] += step;
                fd = -(lp - lm) / (2 * step);
                e = fabs(got - fd);
                if (e > *worst) *worst = e;
                if (!mr_fin((float)got) || e > 1e-3 * (fabs(fd) > 1 ? fabs(fd) : 1)) {
                    if (first_bad < 0) first_bad = 0;
                    ++bad;
                }
                ++*nentries;
            }
        }
    }
    MR_CHECK(S_FD, bad == 0, "%s: %d coefficient or prototype delta entries differ from the central differences", label, bad);
}

// two runs of the same case: output, cost and every delta within tol
static int mr_same_runs(const mr_run *a, const mr_run *b, double tol)
{
    int h, k, ok = 1;
    for (h = 0; h < a->nh; ++h) {
        ok &= mr_close(b->cost[h], a->cost[h], tol);
        for (k = 0; k < a->nout[h]; ++k) ok &= mr_close(b->delta[h][k], a->delta[h][k], tol) && mr_close(b->out[h][k], a->out[h][k], tol);
    }
    for (k = 0; k < a->npd; ++k) ok &= mr_close(b->pdelta[k], a->pdelta[k], tol);
    return ok;
}

// ---------------------------------------------------------------- children (forked before any CUDA call)
// kinds: 0 parse a cfg, 1 train_network on data of `a` columns, 2 resize_network to a x b
typedef struct {
    const char *name, *message;
    char out[2048];
    int status, kind, a, b;
    char path[96];
} mr_child;

static mr_child mr_children[64];
static int mr_nchildren;

static void mr_child_body(const mr_child *c)
{
    network *net;
    gpu_index = -1;
    net = parse_network_cfg((char *)c->path);
    if (c->kind == 1) {
        data d;
        int k;
        memset(&d, 0, sizeof d);
        d.X = make_matrix(net->batch, net->inputs);
        d.y = make_matrix(net->batch, c->a);
        for (k = 0; k < net->batch; ++k) h_fill(d.X.vals[k], (size_t)net->inputs, 77U + (uint32_t)k, 1.0f);
        train_network(net, d);
    }
    if (c->kind == 2) resize_network(net, c->a, c->b);
}

static void mr_spawn(const char *name, const char *message, int kind, int a, int b, const char *cfg_text)
{
    int fds[2];
    pid_t pid;
    mr_child *c = &mr_children[mr_nchildren++];
    c->name = name;
    c->message = message;
    c->out[0] = 0;
    c->kind = kind;
    c->a = a;
    c->b = b;
    snprintf(c->path, sizeof c->path, "obj/maskref.child%d.cfg", mr_nchildren);
    mr_write(c->path, cfg_text);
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
        mr_child_body(c);
        fflush(stdout);
        fflush(stderr);
        _exit(0);   // nothing refused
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
    remove(c->path);
}

// A 16 x 16 net with a plane of 4 x 4: conv 0 (head_f filters, stride 4, the trunk), conv 1 (proto_f filters), [proto], route, [detect] classes C.
static void mr_mini(char *buf, size_t n, int C, int head_f, int proto_f, const char *proto_keys, const char *head_keys)
{
    snprintf(buf, n,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n"
             "[convolutional]\nfilters=%d\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=%d\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
             "[proto]\n%s\n\n[route]\nlayers=0\n\n[detect]\nclasses=%d\nmax=2\n%s\n",
             head_f, proto_f, proto_keys, C, head_keys);
}

#define MR_OKP "truth_block=1"

static void mr_spawn_all(void)
{
    char buf[2048];
    // the layout of the committed cfg: a net with two blocks refuses rows of the width of one
    {
        FILE *f = fopen("tests/cfg/truth_mask_levels.cfg", "r");
        size_t n;
        char *text;
        if (!f) {
            printf("  cannot read tests/cfg/truth_mask_levels.cfg\n");
            exit(2);
        }
        text = calloc(1, 8192);
        n = fread(text, 1, 8191, f);
        text[n] = 0;
        fclose(f);
        mr_spawn("train 30 columns", "train: d.y.cols must equal net->truths", 1, 30, 0, text);
        free(text);
    }
    // R1 to R12
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=-1\nproto=2");
    mr_spawn("R1 mask -1", "[detect]: mask must be 0 to 64", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 70, 64, MR_OKP, "mask=65\nproto=2");
    mr_spawn("R1 mask 65", "[detect]: mask must be 0 to 64", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2");
    mr_spawn("R2 no proto", "[detect]: mask needs proto=<layer>", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 5, 2, MR_OKP, "proto=2");
    mr_spawn("R3 proto without mask", "[detect]: proto and mask_gain need mask > 0", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 5, 2, MR_OKP, "mask_gain=1");
    mr_spawn("R3 mask_gain without mask", "[detect]: proto and mask_gain need mask > 0", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=5");
    mr_spawn("R4 a later layer", "[detect]: proto layer 5 is not an earlier [proto] layer", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=4");
    mr_spawn("R4 itself", "[detect]: proto layer 4 is not an earlier [proto] layer", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=1");
    mr_spawn("R4 a convolution", "[detect]: proto layer 1 is not an earlier [proto] layer", 0, 0, 0, buf);
    // the number is read as a whole (review of M2c2: atoi made proto=abc layer 0, and proto=-100 was printed as layer -96)
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=abc");
    mr_spawn("R4 not a number", "[detect]: proto must be a layer number", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=2x");
    mr_spawn("R4 trailing text", "[detect]: proto must be a layer number", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=-100");
    mr_spawn("R4 back past the first layer", "[detect]: proto layer -100 is not an earlier [proto] layer", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 3, MR_OKP, "mask=2\nproto=2");
    mr_spawn("R5 channels", "[detect]: proto layer has 3 channels, mask is 2", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 6, 2, MR_OKP, "mask=2\nproto=2");
    mr_spawn("R6 head channels", "[detect]: input must have 4 + classes + mask channels", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=2\nmask_gain=0");
    mr_spawn("R7 gain 0", "[detect]: mask_gain must be positive", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, MR_OKP, "mask=2\nproto=2\nmask_gain=-1");
    mr_spawn("R7 gain -1", "[detect]: mask_gain must be positive", 0, 0, 0, buf);
    // R8: a second head with another NM (its own [proto] of 1 channel), another proto, and no mask
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
             "[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\n\n[route]\nlayers=0\n\n[convolutional]\nfilters=1\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
             "[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n[convolutional]\nfilters=6\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[detect]\nclasses=1\nmax=2\nmask=1\nproto=-3\n");
    mr_spawn("R8 NM differs", "[detect]: layers disagree on mask", 0, 0, 0, buf);
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
             "[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\n\n[route]\nlayers=0\n\n[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
             "[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n[detect]\nclasses=1\nmax=2\nmask=2\nproto=-2\n");
    mr_spawn("R8 proto differs", "[detect]: layers disagree on mask", 0, 0, 0, buf);
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
             "[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\n\n[route]\nlayers=0\n\n[convolutional]\nfilters=5\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[detect]\nclasses=1\nmax=2\n");
    mr_spawn("R8 mask 0 after a mask head", "[detect]: layers disagree on mask", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 5, 65, MR_OKP, "mask=0");
    mr_spawn("R9 65 channels", "[proto]: channels must be 1 to 64", 0, 0, 0, buf);
    // R10: a net of 62 (a 15.5 plane), and the prototype at 1/2 of the net
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=62\nwidth=62\nchannels=3\n\n[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\n");
    mr_spawn("R10 net of 62", "masks need a net width and height that are multiples of 4", 0, 0, 0, buf);
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n[convolutional]\nfilters=7\nsize=1\nstride=2\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\n");
    mr_spawn("R10 proto at 1/2", "[proto]: size 8x8 is not 1/4 of the net input 16x16", 0, 0, 0, buf);
    // R11: the default blocks (both 0), and both 1
    mr_mini(buf, sizeof buf, 1, 7, 2, "", "mask=2\nproto=2");
    mr_spawn("R11 default blocks", "[proto]: truth_block 0 is also the block of a [detect] head", 0, 0, 0, buf);
    mr_mini(buf, sizeof buf, 1, 7, 2, "truth_block=1", "mask=2\nproto=2\ntruth_block=1");
    mr_spawn("R11 block 1", "[proto]: truth_block 1 is also the block of a [detect] head", 0, 0, 0, buf);
    // R12: two heads with masks in blocks 0 and 2
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
             "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
             "[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\ntruth_block=0\n\n[route]\nlayers=0\n\n[detect]\nclasses=1\nmax=2\nmask=2\nproto=2\ntruth_block=2\n");
    mr_spawn("R12 two blocks", "[detect]: heads with masks must share one truth_block", 0, 0, 0, buf);
    // a resize to a size that is not a multiple of 4 (R10 again, at run time)
    {
        mr_cfg c = mr_cfg_default(1);
        char text[4096];
        c.batch = 1;
        c.wpx = c.hpx = 64;
        c.W[0] = c.H[0] = 8;
        c.sw[0] = c.sh[0] = 8;
        c.C = 2;
        mr_cfg_text(text, sizeof text, &c);
        mr_spawn("resize to 62", "masks need a net width and height that are multiples of 4", 2, 62, 62, text);
    }
}

static void mr_report_refused(void)
{
    int k;
    for (k = 0; k < mr_nchildren; ++k) {
        mr_child *c = &mr_children[k];
        int died = WIFSIGNALED(c->status) || (WIFEXITED(c->status) && WEXITSTATUS(c->status) != 0);
        int said = strstr(c->out, c->message) != 0;
        int sec = k == 0 ? S_LAYOUT : S_REFUSED;
        if (k == mr_nchildren - 1) sec = S_RESIZE;
        MR_CHECK(sec, died, "%s: the program did not abort", c->name);
        MR_CHECK(sec, said, "%s: the message \"%s\" was not printed", c->name, c->message);
        printf("  %-28s %s%s\n", c->name, died ? "aborts" : "DID NOT ABORT", said ? ", message printed" : ", MESSAGE MISSING");
    }
}

// ---------------------------------------------------------------- parse
static void mr_check_head(const char *what, const layer *l, int NM, int C, int W, double gain, int proto)
{
    int per = 4 + C + NM;
    MR_CHECK(S_PARSE, l->type == DETECT && l->mask_n == NM && l->coords == 4 + NM && l->c == per && l->out_c == per, "%s: type %d, mask_n %d, coords %d, c %d, out_c %d", what, (int)l->type, l->mask_n, l->coords, l->c, l->out_c);
    MR_CHECK(S_PARSE, l->w == W && l->h == W && l->outputs == per * W * W && l->inputs == per * W * W, "%s: w %d, h %d, outputs %d, inputs %d, expected %d x %d and %d", what, l->w, l->h, l->outputs, l->inputs, W, W, per * W * W);
    MR_CHECK(S_PARSE, l->proto_layer == proto, "%s: proto_layer %d, expected %d", what, l->proto_layer, proto);
    MR_CHECK(S_PARSE, fabs((double)l->mask_gain - gain) < 1e-6, "%s: mask_gain %.9g, expected %.9g", what, l->mask_gain, gain);
}

static long mr_filesize(const char *path)
{
    FILE *f = fopen(path, "rb");
    long n;
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    return n;
}

static void mr_parse_section(void)
{
    network *net;
    layer_tensor t[LAYER_TENSOR_MAX];
    char buf[2048], what[64];
    int h, k;
    MR_CHECK(S_PARSE, (int)PROTO == 32 && (int)DETECT == 31, "PROTO %d, DETECT %d, expected 32 and 31", (int)PROTO, (int)DETECT);
    MR_CHECK(S_PARSE, strcmp(get_layer_string(PROTO), "proto") == 0, "get_layer_string(PROTO) is '%s'", get_layer_string(PROTO));
    net = mr_parse("tests/cfg/truth_mask_levels.cfg", -1);
    MR_CHECK(S_PARSE, net->n == 11, "the layers of truth_mask_levels.cfg: %d, expected 11", net->n);
    {
        static const int idx[3] = {4, 7, 10}, grid[3] = {16, 8, 4};
        static const double gain[3] = {2.5, 2.5, 1.25};
        for (h = 0; h < 3; ++h) {
            snprintf(what, sizeof what, "head %d", h);
            mr_check_head(what, &net->layers[idx[h]], 3, 3, grid[h], gain[h], 2);
        }
    }
    {
        layer *p = &net->layers[2];
        MR_CHECK(S_PARSE, p->type == PROTO && p->c == 3 && p->out_c == 3 && p->w == 16 && p->h == 16 && p->out_w == 16 && p->out_h == 16, "[proto]: type %d, c %d, out_c %d, %d x %d", (int)p->type, p->c, p->out_c, p->w, p->h);
        MR_CHECK(S_PARSE, p->outputs == 768 && p->inputs == 768 && p->truths == 256, "[proto]: outputs %d, inputs %d, truths %d, expected 768, 768 and 256", p->outputs, p->inputs, p->truths);
        MR_CHECK(S_PARSE, p->cost == 0, "[proto] has a cost");
        MR_CHECK(S_PARSE, layer_tensors(p, t, LAYER_TENSOR_MAX) == 0, "[proto] lists saved tensors");
        MR_CHECK(S_PARSE, p->forward != 0 && p->backward != 0, "[proto] has no forward or backward");
    }
    // save: the convolutions alone are in the file (20 bytes of header, then 110 + 33 + 110 + 110 floats), and a load round trip gives them back
    {
        float *w0 = 0;
        size_t nw;
        long want = 12 + 8 + 4 * (110 + 33 + 110 + 110);
        h_fill(net->layers[0].weights, (size_t)net->layers[0].nweights, 99U, 1.0f);
        h_fill(net->layers[6].weights, (size_t)net->layers[6].nweights, 98U, 1.0f);
        h_save(net, "obj/maskref.w");
        MR_CHECK(S_PARSE, mr_filesize("obj/maskref.w") == want, "the weights file has %ld bytes, expected %ld (the convolutions alone)", mr_filesize("obj/maskref.w"), want);
        nw = (size_t)net->layers[0].nweights;
        w0 = malloc(nw * sizeof(float));
        memcpy(w0, net->layers[0].weights, nw * sizeof(float));
        free_network(net);
        net = mr_parse("tests/cfg/truth_mask_levels.cfg", -1);
        h_load_weights(net, "obj/maskref.w");
        MR_CHECK(S_PARSE, memcmp(w0, net->layers[0].weights, nw * sizeof(float)) == 0, "the weights of layer 0 differ after a save and a load");
        remove("obj/maskref.w");
        free(w0);
    }
    free_network(net);
    // proto=-3 and the absolute index name the same layer; a head with no mask; NM 64
    snprintf(buf, sizeof buf,
             "[net]\nbatch=1\nheight=16\nwidth=16\nchannels=3\n\n[convolutional]\nfilters=2\nsize=1\nstride=4\npad=0\nactivation=linear\n\n[proto]\ntruth_block=1\n\n"
             "[convolutional]\nfilters=7\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[convolutional]\nfilters=7\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
             "[detect]\nclasses=1\nmax=2\nmask=2\nproto=-3\n\n[convolutional]\nfilters=7\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[detect]\nclasses=1\nmax=2\nmask=2\nproto=1\n");
    mr_write("obj/maskref.cfg", buf);
    net = mr_parse("obj/maskref.cfg", -1);
    MR_CHECK(S_PARSE, net->layers[4].proto_layer == 1 && net->layers[6].proto_layer == 1, "proto=-3 gives layer %d and proto=1 gives %d, both name layer 1", net->layers[4].proto_layer, net->layers[6].proto_layer);
    free_network(net);
    mr_mini(buf, sizeof buf, 1, 5, 2, MR_OKP, "");
    mr_write("obj/maskref.cfg", buf);
    net = mr_parse("obj/maskref.cfg", -1);
    MR_CHECK(S_PARSE, net->layers[4].type == DETECT && net->layers[4].mask_n == 0 && net->layers[4].coords == 0 && net->layers[4].c == 5 && net->layers[4].outputs == 5 * 16,
             "a head with no mask: mask_n %d, coords %d, c %d, outputs %d, expected 0, 0, 5 and 80", net->layers[4].mask_n, net->layers[4].coords, net->layers[4].c, net->layers[4].outputs);
    free_network(net);
    mr_mini(buf, sizeof buf, 1, 69, 64, MR_OKP, "mask=64\nproto=2");
    mr_write("obj/maskref.cfg", buf);
    net = mr_parse("obj/maskref.cfg", -1);
    MR_CHECK(S_PARSE, net->layers[4].mask_n == 64 && net->layers[4].coords == 68 && net->layers[2].c == 64, "NM 64: mask_n %d, coords %d, proto channels %d", net->layers[4].mask_n, net->layers[4].coords, net->layers[2].c);
    free_network(net);
    (void)k;
    printf("  truth_mask_levels.cfg: 3 heads (16, 8, 4), [proto] 16 x 16 x 3, proto=-2, 2 and -8 name layer 2; mask_gain 2.5, 2.5, 1.25; no saved tensors; file of 1472 bytes\n");
}

// ---------------------------------------------------------------- layout
static void mr_check_layout(const char *what, network *net, int head_off, int proto_off)
{
    static const int idx[3] = {4, 7, 10};
    int h;
    MR_CHECK(S_LAYOUT, net->truth_blocks == 2 && net->truths == 286, "%s: truth_blocks %d, truths %d, expected 2 and 286 (30 + 256)", what, net->truth_blocks, net->truths);
    for (h = 0; h < 3; ++h) {
        layer *l = &net->layers[idx[h]];
        MR_CHECK(S_LAYOUT, l->truth_offset == head_off && l->truth_stride == 286, "%s: head %d: offset %d, stride %d, expected %d and 286", what, h, l->truth_offset, l->truth_stride, head_off);
    }
    MR_CHECK(S_LAYOUT, net->layers[2].truth_offset == proto_off && net->layers[2].truth_stride == 286, "%s: [proto]: offset %d, stride %d, expected %d and 286", what, net->layers[2].truth_offset,
             net->layers[2].truth_stride, proto_off);
}

static void mr_layout_section(void)
{
    network *net;
    char *text, *p;
    FILE *f;
    size_t n;
    net = mr_parse("tests/cfg/truth_mask_levels.cfg", -1);
    mr_check_layout("heads in block 0, [proto] in block 1", net, 0, 30);
    // 286 columns run (the loss reads both blocks)
    {
        data d;
        int k;
        float loss;
        memset(&d, 0, sizeof d);
        d.X = make_matrix(net->batch, net->inputs);
        d.y = make_matrix(net->batch, 286);
        for (k = 0; k < net->batch; ++k) h_fill(d.X.vals[k], (size_t)net->inputs, 77U + (uint32_t)k, 1.0f);
        mr_mute();
        loss = train_network(net, d);
        mr_unmute();
        MR_CHECK(S_LAYOUT, mr_fin(loss), "train_network on 286 columns: loss %g", loss);
        free_matrix(d.X);
        free_matrix(d.y);
    }
    free_network(net);
    // the numbers swapped: heads in block 1, [proto] in block 0
    f = fopen("tests/cfg/truth_mask_levels.cfg", "r");
    text = calloc(1, 8192);
    n = f ? fread(text, 1, 8191, f) : 0;
    text[n] = 0;
    if (f) fclose(f);
    for (p = text; (p = strstr(p, "truth_block=")) != 0; p += 12) p[12] = p[12] == '0' ? '1' : '0';
    mr_write("obj/maskref.cfg", text);
    free(text);
    net = mr_parse("obj/maskref.cfg", -1);
    mr_check_layout("heads in block 1, [proto] in block 0", net, 256, 0);
    free_network(net);
    printf("  blocks 0/1: offsets 0 and 30; blocks 1/0: offsets 256 and 0; stride 286; 30 columns abort, 286 run\n");
}

// ---------------------------------------------------------------- hand cases
// the 16 x 16 net of the hand cases: [proto] of 4 x 4, one head of 2 x 2
static mr_cfg mr_hand_cfg(int NM, int max)
{
    mr_cfg c = mr_cfg_default(1);
    c.batch = 1;
    c.wpx = c.hpx = 16;
    c.W[0] = c.H[0] = 2;
    c.C = 1;
    c.NM = NM;
    c.max = max;
    return c;
}

static mr_case mr_hand_case;

// the hand case on `gpu`: forward, then the head layer and [proto] are left to the caller
static network *mr_hand_run(mr_case *cs, int gpu, mr_run *run)
{
    network *net = mr_open(&cs->cfg, gpu);
    *run = mr_forward(net, cs, 0);
    return net;
}

// Hand numbers (statement 4). Net 16 x 16, [proto] 4 x 4, NM 2, one head 2 x 2, C 1, max 2. Row 0 = (.25, .25, .5, .5): the box of
// cell 0 of the head, which is also the plane box x, y in [0, 2) pixels: the crop is the pixels (y, x) in {0, 1}^2, 4 of them.
// All raw box and class values 0: the box of cell 0 is the ground truth (CIoU 1, one candidate, t = 1, T = 1, norm 1), a score .5.
// M2a: class loss .5 * (4 BCE(.5)) = 2 ln 2 = 1.386294, box loss 0. Mask: the coefficients at cell 0 are (1, 1), P1 = [[1, 2], [3, 4]]
// on the crop and P2 = -P1 there, so z = 0 on the crop and every pixel costs ln 2 whatever its target: M = 2.5 ln 2 = 1.732868
// (gain 2.5, norm 1, mean over 4 pixels). *l.cost = 1.386294 + 1.732868 = 3.119162. The 12 pixels outside the crop get z = 3 and
// the plane value 1 at (2, 2) and (3, 3): a loss that leaks outside the crop changes the numbers. The plane is 1 at (0, 0), (0, 1)
// and (1, 0), 0 at (1, 1): c = 2.5 / (1 * 4) = .625; sigmoid(0) - y = -.5 at the three and +.5 at (1, 1);
//   coefficient 1: -c sum (s - y) P1 = -.625 (-.5 * 1 - .5 * 2 - .5 * 3 + .5 * 4) = -.625 * -1 = +.625 (plane 5), coefficient 2: -.625 (plane 6)
//   prototype, both planes: -c (s - y) a = +.3125 at the three, -.3125 at (1, 1), 0 elsewhere
//   M2a class delta: .5 / 1 * (y - p) = +.25 at cell 0, -.25 at the other three
static void mr_hand_a(int gpu)
{
    const int sec = gpu < 0 ? S_HAND_A : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    mr_case *cs = &mr_hand_case;
    mr_run run;
    network *net;
    int k, py, px, bad = 0;
    memset(cs, 0, sizeof *cs);
    cs->cfg = mr_hand_cfg(2, 2);
    mr_put(cs->rows[0], 0, .25, .25, .5, .5, 0);
    for (k = 0; k < 4; ++k) {
        cs->coef[0][0][0 * 4 + k] = k == 0 ? 1.f : .5f;   // cells 1..3 are no positives: their coefficients never count
        cs->coef[0][0][1 * 4 + k] = k == 0 ? 1.f : .5f;
    }
    for (py = 0; py < 4; ++py) {
        for (px = 0; px < 4; ++px) {
            int in = py < 2 && px < 2;
            cs->proto[0][0 * 16 + py * 4 + px] = in ? (float)(py * 2 + px + 1) : 3.f;
            cs->proto[0][1 * 16 + py * 4 + px] = in ? -(float)(py * 2 + px + 1) : 0.f;
        }
    }
    cs->plane[0][0 * 4 + 0] = cs->plane[0][0 * 4 + 1] = cs->plane[0][1 * 4 + 0] = 1;
    cs->plane[0][2 * 4 + 2] = cs->plane[0][3 * 4 + 3] = 1;
    net = mr_hand_run(cs, gpu, &run);
    MR_CHECK(sec, fabs((double)run.cost[0] - 3.119162) <= 1e-5, "%s: *l.cost %.7f, expected 1.386294 + 2.5 ln 2 = 3.119162", tag, run.cost[0]);
    MR_CHECK(sec, fabs((double)run.delta[0][5 * 4 + 0] - 0.625) <= 1e-6 && fabs((double)run.delta[0][6 * 4 + 0] + 0.625) <= 1e-6, "%s: coefficient deltas at cell 0 %.7f and %.7f, expected +.625 and -.625", tag, run.delta[0][20], run.delta[0][24]);
    for (k = 1; k < 4; ++k) bad += run.delta[0][5 * 4 + k] != 0 || run.delta[0][6 * 4 + k] != 0;
    MR_CHECK(sec, bad == 0, "%s: a cell that is no positive has a coefficient delta", tag);
    for (k = 0; k < 4; ++k) MR_CHECK(sec, fabs((double)run.delta[0][4 * 4 + k] - (k == 0 ? 0.25 : -0.25)) <= 1e-6, "%s: class delta of cell %d: %.6f", tag, k, run.delta[0][16 + k]);
    bad = 0;
    for (k = 0; k < 2; ++k) {
        for (py = 0; py < 4; ++py) {
            for (px = 0; px < 4; ++px) {
                double want = (py < 2 && px < 2) ? ((py == 1 && px == 1) ? -0.3125 : 0.3125) : 0.0;
                bad += fabs((double)run.pdelta[k * 16 + py * 4 + px] - want) > 1e-6;
            }
        }
    }
    MR_CHECK(sec, bad == 0, "%s: %d prototype delta entries differ from +-.3125 on the crop and 0 outside", tag, bad);
    printf("  %s: *l.cost %.6f (hand 3.119162), coefficient deltas %+.5f %+.5f (hand +-.625), prototype delta at (0,0) %+.5f at (1,1) %+.5f (hand +-.3125)\n", tag, run.cost[0], run.delta[0][20], run.delta[0][24],
           run.pdelta[0], run.pdelta[5]);
    mr_run_free(&run);
    free_network(net);
}

// Hand numbers (statement 5). The same net with NM 1 and max 3, C 1. Row 0 = (.5, .5, 0, .5, 0) has w = 0: skipped, so row 1 is the
// first eligible one (packed index 0) and its plane value is 2. Row 1 = (.40625, .5, .5625, .5): plane box x in [.5, 2.75), y in
// [1, 3): the crop is columns 0 to 2 of rows 1 and 2 (the lower edge .5 is exactly on the centre of pixel 0 and is in): 6 pixels
// against a continuous area of 2.25 * 2 = 4.5. No cell centre is strictly inside the box of the head's 2 x 2 grid (the box edges
// .25 and .75 pass through the centres), so the candidate is the cell of its centre, (i, j) = (0, 1), cell 2: CIoU .1303 (worked
// out in the source of the check), t = u, T < 1, norm 1. Coefficient 1 at cell 2, P = z with z (1,0) 0, (1,1) ln 3, (1,2) ln 3,
// (2,0) -ln 3, (2,1) 0, (2,2) -ln 3 and 5 elsewhere. Plane value 2 at (1,0), (1,1), (2,2) (the object of row 1: y = 1), value 1 at
// (1,2), (2,0), (2,1) (the packed index: y = 0). BCE = softplus(z) - y z: ln 2, ln(4/3), ln 4, ln(4/3), ln 2, ln 4, their sum is
// 2 ln(32/3), M = 2.5 / 6 * 2 ln(32/3) = 1.972603. Gradient: c = 2.5 / 6, sigmoid(z) = .5, .75, .25:
//   (s - y) P = 0, -.25 ln 3, .75 ln 3, -.25 ln 3, 0, +.75 ln 3, sum ln 3: coefficient delta -c ln 3 = -(5/12) ln 3 = -0.457755
//   prototype -c (s - y): (1,0) +5/24, (1,1) +5/48, (1,2) -5/16, (2,0) -5/48, (2,1) -5/24, (2,2) +5/16, 0 elsewhere
static void mr_hand_b(int gpu)
{
    const int sec = gpu < 0 ? S_HAND_B : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    mr_case *cs = &mr_hand_case;
    mr_run run;
    network *net;
    static mr_assign A;
    const double l3 = log(3.0);
    int py, px, bad = 0;
    double want_p[4][4];
    const char *why = "";
    memset(cs, 0, sizeof *cs);
    cs->cfg = mr_hand_cfg(1, 3);
    mr_put(cs->rows[0], 0, .5, .5, 0, .5, 0);
    mr_put(cs->rows[0], 1, .40625, .5, .5625, .5, 0);
    cs->nrows[0] = 2;
    cs->coef[0][0][2] = 1.f;
    for (py = 0; py < 4; ++py) {
        for (px = 0; px < 4; ++px) {
            cs->proto[0][py * 4 + px] = 5.f;
            want_p[py][px] = 0;
        }
    }
    cs->proto[0][1 * 4 + 0] = 0.f;
    cs->proto[0][1 * 4 + 1] = (float)l3;
    cs->proto[0][1 * 4 + 2] = (float)l3;
    cs->proto[0][2 * 4 + 0] = -(float)l3;
    cs->proto[0][2 * 4 + 1] = 0.f;
    cs->proto[0][2 * 4 + 2] = -(float)l3;
    cs->plane[0][1 * 4 + 0] = cs->plane[0][1 * 4 + 1] = cs->plane[0][2 * 4 + 2] = 2;
    cs->plane[0][1 * 4 + 2] = cs->plane[0][2 * 4 + 0] = cs->plane[0][2 * 4 + 1] = 1;
    want_p[1][0] = 5.0 / 24; want_p[1][1] = 5.0 / 48; want_p[1][2] = -5.0 / 16;
    want_p[2][0] = -5.0 / 48; want_p[2][1] = -5.0 / 24; want_p[2][2] = 5.0 / 16;
    net = mr_hand_run(cs, gpu, &run);
    {
        // the assignment of the oracle: the positive is cell 2 of row 1, T = u < 1 with u = .1303 (worked out: pred box centre (.25, .75), size .5 x .5
        // against (.40625, .5, .5625, .5): inter .09375, union .4375, IoU .214286; rho^2 / c^2 = .0869141 / 1.0351563 = .083962; v = 4/pi^2 (atan 1.125 -
        // atan 1)^2 = .0013989, alpha v = 2.5e-6: CIoU = .214286 - .083962 - .0000025 = .130322)
        int ok = mr_oracle_all(cs, &A, &why);
        int g = ok ? A.A[0][0].owner[2] : -1;
        MR_CHECK(sec, ok && g >= 0 && A.A[0][0].row[g] == 1 && A.A[0][0].npos == 1 && A.A[0][0].T < 1 && fabs(A.A[0][0].T - 0.130322) < 1e-4, "%s: the oracle's assignment: owner %d, T %.6f (%s)", tag, g, ok ? A.A[0][0].T : -1.0, why);
        if (ok) {
            moc o = mr_oc(&cs->cfg, 0);
            double raw[5 * 4], m2a, mask = 2.5 / 6 * 2 * log(32.0 / 3.0);
            mr_doubles(cs->raw[0][0], 5 * 4, raw);
            m2a = mo_loss(&o, raw, &A.A[0][0]);
            MR_CHECK(sec, fabs(mask - 1.972603) < 1e-6, "%s: the hand number 2.5/6 * 2 ln(32/3) is %.7f, not 1.972603", tag, mask);
            MR_CHECK(sec, fabs((double)run.cost[0] - m2a - 1.972603) <= 1e-5, "%s: *l.cost %.7f, M2a part %.7f, mask part %.7f, expected 1.972603", tag, run.cost[0], m2a, (double)run.cost[0] - m2a);
        }
    }
    MR_CHECK(sec, fabs((double)run.delta[0][5 * 4 + 2] + 5.0 / 12 * l3) <= 1e-6, "%s: coefficient delta %.7f, expected -(5/12) ln 3 = -0.457755", tag, run.delta[0][22]);
    for (py = 0; py < 4; ++py) {
        for (px = 0; px < 4; ++px) bad += fabs((double)run.pdelta[py * 4 + px] - want_p[py][px]) > 1e-6;
    }
    MR_CHECK(sec, bad == 0, "%s: %d prototype delta entries differ from the hand numbers", tag, bad);
    bad = 0;
    for (px = 0; px < 4; ++px) {
        if (px != 2) bad += run.delta[0][5 * 4 + px] != 0;
    }
    MR_CHECK(sec, bad == 0, "%s: a coefficient delta outside the positive cell", tag);
    printf("  %s: *l.cost %.6f, coefficient delta %+.6f (hand -0.457755), prototype delta at (1,0) %+.6f (5/24 = %.6f)\n", tag, (double)run.cost[0], run.delta[0][22], run.pdelta[4], 5.0 / 24);
    mr_run_free(&run);
    free_network(net);
}

// Statement 6: which pixels of a 4 x 4 plane a box takes. The row is (xc, .5, w, 1) (full height: rows 0 to 3) or (.5, yc, 1, h); z = 20
// everywhere and the plane 0, so every pixel of a crop costs about 20 and its prototype delta is -c sigmoid(20) a, not 0, while a pixel
// outside every crop has delta exactly 0.
typedef struct {
    double lo, hi;       // the box edges in plane pixels
    const char *cols;    // the pixels that must be in the crop, as digits
} mr_edge;

static void mr_edge_one(int gpu, int axis, const mr_edge *e)
{
    const int sec = gpu < 0 ? S_EDGE : S_GPU;
    mr_case *cs = &mr_hand_case;
    static mr_assign A;
    mr_run run;
    network *net;
    int k, p, bad = 0, nin = 0;
    const char *why = "";
    double centre = (e->lo + e->hi) / 2 / 4, size = (e->hi - e->lo) / 4;
    memset(cs, 0, sizeof *cs);
    cs->cfg = mr_hand_cfg(1, 1);
    if (axis == 0) mr_put(cs->rows[0], 0, centre, .5, size, 1, 0);
    else mr_put(cs->rows[0], 0, .5, centre, 1, size, 0);
    cs->nrows[0] = 1;
    for (k = 0; k < 4; ++k) cs->coef[0][0][k] = 1.f;
    for (p = 0; p < 16; ++p) cs->proto[0][p] = 20.f;
    net = mr_hand_run(cs, gpu, &run);
    for (p = 0; p < 16; ++p) {
        int idx = axis == 0 ? p % 4 : p / 4, want = strchr(e->cols, (char)('0' + idx)) != 0;
        int got = run.pdelta[p] != 0;
        nin += want;
        bad += got != want || (want && !(run.pdelta[p] < -1e-4f));
    }
    MR_CHECK(sec, bad == 0, "%s edges (%g, %g) on %c: the pixels with a delta are not {%s}", gpu < 0 ? "cpu" : "gpu", e->lo, e->hi, axis ? 'y' : 'x', e->cols);
    if (nin == 0) {
        int nz = 0;
        for (k = 0; k < 4; ++k) nz += run.delta[0][(4 + 1 + 0) * 4 + k] != 0;
        MR_CHECK(sec, nz == 0, "%s edges (%g, %g): a box with no pixel centre inside has a coefficient delta", gpu < 0 ? "cpu" : "gpu", e->lo, e->hi);
    }
    if (mr_oracle_all(cs, &A, &why)) {
        mr_check_oracle(sec, "edge", cs, &A, &run, 0, 0, 0);
    } else {
        MR_CHECK(sec, 0, "edge (%g, %g): the oracle refuses the case: %s", e->lo, e->hi, why);
    }
    mr_run_free(&run);
    free_network(net);
}

static void mr_edge_section(int gpu)
{
    static const mr_edge xs[] = {
        {0.5, 2.5, "01"}, {0.375, 2.5, "01"}, {0.5, 2.625, "012"}, {0.625, 2.5, "1"}, {1.5, 3.5, "12"}, {-1.375, 1.5, "0"}, {3.5, 4.5, "3"}, {0.0, 4.0, "0123"}, {1.6, 2.0, ""},
    };
    int k, axis;
    for (axis = 0; axis < 2; ++axis) {
        for (k = 0; k < (int)(sizeof xs / sizeof xs[0]); ++k) mr_edge_one(gpu, axis, &xs[k]);
    }
    printf("  %s: %d boxes on each axis take exactly the pixels whose centre is in [lower, upper)\n", gpu < 0 ? "cpu" : "gpu", (int)(sizeof xs / sizeof xs[0]));
}

// ---------------------------------------------------------------- loss and fd: the random cases
enum { P_EMPTY, P_BEYOND, P_TGT1, P_TLT1, P_ROWNE, P_INELIG, P_ABSENT, P_OVERLAP, P_NOPOS, P_NM1, P_NM2, P_NM3, P_NM4, P_N };
static const char *mr_pname[P_N] = {"a positive with an empty crop", "a box beyond the plane", "an image with T > 1", "an image with 0 < T < 1", "a row index unequal to the packed index",
                                    "an ineligible row whose index is in the plane", "an absent object", "overlapping objects", "a head with no positive", "NM 1", "NM 2", "NM 3", "NM 4"};

static int mr_plane_has(const mr_case *cs, int b, int value)
{
    int p, pp = (cs->cfg.wpx / 4) * (cs->cfg.hpx / 4);
    for (p = 0; p < pp; ++p) {
        if (cs->plane[b][p] == (float)value) return 1;
    }
    return 0;
}

static void mr_props(const mr_case *cs, const mr_assign *A, int *cnt)
{
    const mr_cfg *c = &cs->cfg;
    int h, b, i, k, Wp = c->wpx / 4, Hp = c->hpx / 4;
    cnt[P_NM1 + c->NM - 1]++;
    for (h = 0; h < c->nh; ++h) {
        for (b = 0; b < c->batch; ++b) {
            const moa *a = &A->A[h][b];
            int np = A->np[h][b];
            if (np == 0) cnt[P_NOPOS]++;
            if (a->T > 1) cnt[P_TGT1]++;
            if (a->T > 0 && a->T < 1) cnt[P_TLT1]++;
            for (i = 0; i < np; ++i) {
                const mm_pos *P = &A->pos[h][b][i];
                int g = a->owner[P->cell];
                if (P->n == 0) cnt[P_EMPTY]++;
                if (P->x1 < 0 || P->x2 > Wp || P->y1 < 0 || P->y2 > Hp) cnt[P_BEYOND]++;
                if (P->row != g) cnt[P_ROWNE]++;
                if (!mr_plane_has(cs, b, P->row + 1)) cnt[P_ABSENT]++;
            }
            if (np > 0) {
                for (k = 0; k < cs->nrows[b]; ++k) {
                    int eligible = 0, j;
                    for (j = 0; j < a->n; ++j) eligible |= a->row[j] == k;
                    if (!eligible && mr_plane_has(cs, b, k + 1)) cnt[P_INELIG]++;
                }
                if (cs->overlap) cnt[P_OVERLAP]++;
            }
        }
    }
}

#ifdef GPU
// the delta the heads and [proto] pushed to the device equals the host delta (the whole running total after the last head)
static void mr_check_gpu_deltas(const char *label, network *net, const mr_cfg *c, const mr_run *r)
{
    int h, k, bad = 0;
    for (h = 0; h < c->nh; ++h) {
        layer *l = &net->layers[mr_hk(h)];
        int n = l->batch * l->outputs;
        float *tmp = malloc((size_t)n * sizeof(float));
        cuda_pull_array(l->delta_gpu, tmp, n);
        for (k = 0; k < n; ++k) bad += !mr_close(tmp[k], r->delta[h][k], 1e-6);
        free(tmp);
    }
    MR_CHECK(S_GPU, bad == 0, "%s: delta_gpu differs from l.delta in %d entries", label, bad);
    {
        layer *p = &net->layers[MR_PROTO];
        float *tmp = malloc((size_t)r->npd * sizeof(float));
        cuda_pull_array(p->delta_gpu, tmp, r->npd);
        bad = 0;
        for (k = 0; k < r->npd; ++k) bad += !mr_close(tmp[k], r->pdelta[k], 1e-6);
        free(tmp);
        MR_CHECK(S_GPU, bad == 0, "%s: [proto] delta_gpu differs from the host delta in %d of %d entries", label, bad, r->npd);
    }
}

// the case on the GPU, two forwards in a row, against the CPU run
static void mr_gpu_case(const char *label, const mr_case *cs, const mr_run *cpu)
{
    network *gnet = mr_open(&cs->cfg, 0);
    mr_run g1 = mr_forward(gnet, cs, 0), g2 = mr_forward(gnet, cs, 0);
    MR_CHECK(S_GPU, mr_same_runs(cpu, &g1, 1e-4), "%s: the GPU forward differs from the CPU one (cost %.7g against %.7g)", label, g1.cost[0], cpu->cost[0]);
    MR_CHECK(S_GPU, mr_same_runs(cpu, &g2, 1e-4), "%s: the second GPU forward differs from the CPU one (accumulation? cost %.7g against %.7g)", label, g2.cost[0], cpu->cost[0]);
    mr_check_gpu_deltas(label, gnet, &cs->cfg, &g2);
    mr_run_free(&g1);
    mr_run_free(&g2);
    free_network(gnet);
}
#endif

#define MR_NCASES 300
#define MR_MINCOUNT 15

static void mr_loss_section(void)
{
    static mr_case cs;
    static mr_assign A;
    int seed, cnt[P_N], k, redraws = 0, entries = 0, ncases = 0, nh[MR_MAXH + 1], gpu_cases = 0;
    double wc = 0, wd = 0, wfd = 0;
    memset(cnt, 0, sizeof cnt);
    memset(nh, 0, sizeof nh);
    printf("loss, fd (and gpu): %d random cases\n", MR_NCASES);
    for (seed = 1; seed <= MR_NCASES; ++seed) {
        int draws = mr_make(seed, &cs, &A);
        network *net;
        mr_run run;
        if (draws < 0) {
            MR_CHECK(S_LOSS, 0, "case %d: no draw keeps every decision clear of rounding", seed);
            continue;
        }
        redraws += draws - 1;
        ++ncases;
        ++nh[cs.cfg.nh];
        net = mr_open(&cs.cfg, -1);
        run = mr_forward(net, &cs, 0);
        mr_check_oracle(S_LOSS, cs.name, &cs, &A, &run, 0, &wc, &wd);
        mr_check_fd(cs.name, &cs, &A, &run, &wfd, &entries);
        mr_props(&cs, &A, cnt);
#ifdef GPU
        if (seed % 15 == 0) {
            mr_gpu_case(cs.name, &cs, &run);
            ++gpu_cases;
        }
#endif
        mr_run_free(&run);
        free_network(net);
    }
    (void)gpu_cases;
    printf("  %d cases (%d redraws), heads 1/2/3: %d/%d/%d, max |dcost| %.1e, max |ddelta| %.1e, %d entries against central differences, max |d fd| %.1e\n", ncases, redraws, nh[1], nh[2], nh[3], wc, wd,
           entries, wfd);
    for (k = 0; k < P_N; ++k) {
        printf("  %-44s %4d\n", mr_pname[k], cnt[k]);
        MR_CHECK(S_LOSS, cnt[k] >= MR_MINCOUNT, "the random cases hold %d of '%s', at least %d needed", cnt[k], mr_pname[k], MR_MINCOUNT);
    }
#ifdef GPU
    printf("  gpu: %d cases against the CPU run, two forwards each\n", gpu_cases);
#endif
}

// ---------------------------------------------------------------- rows
// the rows are set; draw the plane and the values until the oracle accepts them
static int mr_finish(mr_case *cs, mr_assign *A, int seed, void (*fix)(mr_case *))
{
    int attempt, b;
    const char *why = "";
    for (attempt = 1; attempt <= 300; ++attempt) {
        mr_rs = h_hash((uint32_t)seed * 31337U + (uint32_t)attempt * 104729U + 7U);
        for (b = 0; b < cs->cfg.batch; ++b) mr_gen_plane(cs, b);
        mr_gen_values(cs);
        if (fix) fix(cs);
        if (mr_oracle_all(cs, A, &why)) return attempt;
    }
    printf("  no unambiguous draw: %s\n", why);
    return -1;
}

// the raw box values of the t = 0 case: every cell predicts a tiny box at its own centre
static void mr_tiny_boxes(mr_case *cs)
{
    int b, cell, cells = 16;
    for (b = 0; b < cs->cfg.batch; ++b) {
        for (cell = 0; cell < cells; ++cell) {
            cs->raw[0][b][0 * cells + cell] = 0.f;
            cs->raw[0][b][1 * cells + cell] = 0.f;
            cs->raw[0][b][2 * cells + cell] = -6.f;
            cs->raw[0][b][3 * cells + cell] = -6.f;
        }
    }
}

static void mr_rows_section(void)
{
    static mr_case cs;
    static mr_assign A;
    network *net;
    mr_run run;
    int b, h, k, bad;
    // (a) two heads with windows [0, 16) and [16, 1e9) px on a 64 x 32 net: row 0 (side 6.4 px) belongs to head 0, row 1 (side 32 px) to head 1; the plane holds both
    // objects, and a head trains only the ground truth of its window
    memset(&cs, 0, sizeof cs);
    cs.cfg = mr_cfg_default(2);
    cs.cfg.minside[0] = 0; cs.cfg.maxside[0] = 16; cs.cfg.minside[1] = 16; cs.cfg.maxside[1] = 1e9;
    cs.cfg.NM = 3;
    cs.cfg.C = 2;
    for (b = 0; b < 2; ++b) {
        mr_put(cs.rows[b], 0, .3, .3, .1, .2, 0);
        mr_put(cs.rows[b], 1, .65, .6, .5, .6, 1);
        cs.nrows[b] = 2;
    }
    cs.overlap = 0;
    if (mr_finish(&cs, &A, 1, 0) > 0) {
        net = mr_open(&cs.cfg, -1);
        run = mr_forward(net, &cs, 0);
        mr_check_oracle(S_ROWS, "windows", &cs, &A, &run, 0, 0, 0);
        for (b = 0; b < 2; ++b) {
            MR_CHECK(S_ROWS, A.A[0][b].n == 1 && A.A[0][b].row[0] == 0 && A.A[1][b].n == 1 && A.A[1][b].row[0] == 1, "windows: head 0 has %d ground truths (row %d), head 1 has %d (row %d)", A.A[0][b].n,
                     A.A[0][b].n ? A.A[0][b].row[0] : -1, A.A[1][b].n, A.A[1][b].n ? A.A[1][b].row[0] : -1);
        }
        // the plane holds an index of the row that is outside the head's window, and that row is no positive of that head
        MR_CHECK(S_ROWS, mr_plane_has(&cs, 0, 1) && mr_plane_has(&cs, 0, 2), "windows: the plane must hold both objects");
        for (b = 0; b < 2; ++b) {
            for (h = 0; h < 2; ++h) {
                int cells = cs.cfg.W[h] * cs.cfg.H[h], per = mr_per(&cs.cfg), cell, bad2 = 0;
                for (cell = 0; cell < cells; ++cell) {
                    int owner = A.A[h][b].owner[cell];
                    if (owner >= 0 && A.A[h][b].t[cell] > 0) continue;
                    for (k = 0; k < cs.cfg.NM; ++k) bad2 += run.delta[h][(size_t)b * per * cells + (size_t)(4 + cs.cfg.C + k) * cells + cell] != 0;
                }
                MR_CHECK(S_ROWS, bad2 == 0, "windows: head %d image %d: a cell that is no positive has a coefficient delta", h, b);
            }
        }
        mr_run_free(&run);
        free_network(net);
    }
    // (b) t = 0: tal_beta 0 and every candidate of the ground truth has CIoU < 0 (the raw boxes are tiny and off the centre), so every
    // positive has t = 0 and T = 0: the box and class terms see them, the mask term does not
    memset(&cs, 0, sizeof cs);
    cs.cfg = mr_cfg_default(1);
    cs.cfg.wpx = cs.cfg.hpx = 32;
    cs.cfg.tb = 0;
    cs.cfg.ta = 1;
    cs.cfg.NM = 2;
    cs.cfg.C = 2;
    for (b = 0; b < 2; ++b) {
        mr_put(cs.rows[b], 0, .5, .5, .5, .5, 0);
        cs.nrows[b] = 1;
    }
    {
        const char *why = "";
        int cells = 16, cell, ok = mr_finish(&cs, &A, 2, mr_tiny_boxes) > 0;
        MR_CHECK(S_ROWS, ok, "t = 0: no draw of the plane and the coefficients is accepted by the oracle: %s", why);
        if (ok) {
            int npos = 0, owned = 0;
            for (cell = 0; cell < cells; ++cell) {
                owned += A.A[0][0].owner[cell] >= 0;
                npos += A.A[0][0].owner[cell] >= 0 && A.A[0][0].t[cell] > 0;
            }
            MR_CHECK(S_ROWS, owned >= 1 && npos == 0 && A.A[0][0].T == 0, "t = 0: %d cells kept by the assignment, %d with t > 0, T %g (4 kept, none with t > 0, T 0 expected)", owned, npos, A.A[0][0].T);
            net = mr_open(&cs.cfg, -1);
            run = mr_forward(net, &cs, 0);
            mr_check_oracle(S_ROWS, "t = 0", &cs, &A, &run, 0, 0, 0);
            bad = 0;
            for (k = 0; k < run.nout[0]; ++k) {
                int per = mr_per(&cs.cfg), plane = (k % (per * cells)) / cells;
                if (plane >= 4 + cs.cfg.C) bad += run.delta[0][k] != 0;
            }
            for (k = 0; k < run.npd; ++k) bad += run.pdelta[k] != 0;
            MR_CHECK(S_ROWS, bad == 0, "t = 0: %d mask deltas for positives that have t = 0", bad);
            mr_run_free(&run);
            free_network(net);
        }
    }
}

// the hand cases of statement 9 on the net of the hand cases: one row (.25, .25, .5, .5), crop {0, 1}^2, coefficient 1 at cell 0, P = pv everywhere
static void mr_rows_values(void)
{
    mr_case *cs = &mr_hand_case;
    mr_run run;
    network *net;
    int p, which;
    const char *name[2] = {"plane values 1, 0, t + 1.5, NaN", "an object absent from the plane"};
    for (which = 0; which < 2; ++which) {
        double pv = which == 0 ? 5.0 : 2.0, mean = 0, M, c, dcoef = 0;
        int py, px;
        memset(cs, 0, sizeof *cs);
        cs->cfg = mr_hand_cfg(1, 2);
        mr_put(cs->rows[0], 0, .25, .25, .5, .5, 0);
        cs->nrows[0] = 1;
        cs->coef[0][0][0] = 1.f;
        for (p = 0; p < 16; ++p) cs->proto[0][p] = (float)pv;
        if (which == 0) {
            uint32_t nan_bits = 0x7fc00000U;
            float nanv;
            memcpy(&nanv, &nan_bits, sizeof nanv);
            cs->plane[0][0 * 4 + 0] = 1.f;      // t + 1: foreground
            cs->plane[0][0 * 4 + 1] = 0.f;
            cs->plane[0][1 * 4 + 0] = 1.5f;     // t + 1.5
            cs->plane[0][1 * 4 + 1] = nanv;
        }
        // the expected numbers: the crop is the four pixels (0,0), (0,1), (1,0), (1,1); target 1 at (0,0) in the first case, 0 at all in the second
        c = 2.5 / 4;
        for (py = 0; py < 2; ++py) {
            for (px = 0; px < 2; ++px) {
                double y = (which == 0 && py == 0 && px == 0) ? 1 : 0;
                mean += (log(1 + exp(pv)) - y * pv) / 4;
                dcoef -= c * (1 / (1 + exp(-pv)) - y) * pv;
            }
        }
        M = 2.5 * mean;
        net = mr_hand_run(cs, -1, &run);
        MR_CHECK(S_ROWS, fabs((double)run.cost[0] - 1.386294361 - M) <= 1e-5 * (1 + M), "%s: *l.cost %.7f, expected 1.386294 + %.7f", name[which], run.cost[0], M);
        MR_CHECK(S_ROWS, fabs((double)run.delta[0][5 * 4 + 0] - dcoef) <= 1e-5 * (1 + fabs(dcoef)), "%s: coefficient delta %.7f, expected %.7f", name[which], run.delta[0][20], dcoef);
        printf("  %s: mask part %.6f (hand %.6f), coefficient delta %+.6f (hand %+.6f)\n", name[which], (double)run.cost[0] - 1.386294361, M, run.delta[0][20], dcoef);
        mr_run_free(&run);
        free_network(net);
    }
}

// ---------------------------------------------------------------- heads
static void mr_heads_section(void)
{
    static mr_case cs;
    static mr_assign A;
    int seed, ngt[MR_MAXH] = {0, 0, 0}, h, b, i, bad_other = 0, nobj_ok = 1, cases = 0;
    mr_windows = 1;
    for (seed = 1; seed <= 40; ++seed) {
        network *net;
        mr_run run;
        if (mr_make(1000 + seed, &cs, &A) < 0) {
            MR_CHECK(S_HEADS, 0, "windows case %d: no draw", seed);
            continue;
        }
        ++cases;
        net = mr_open(&cs.cfg, -1);
        run = mr_forward(net, &cs, 0);
        mr_check_oracle(S_HEADS, cs.name, &cs, &A, &run, 0, 0, 0);
        for (b = 0; b < 2; ++b) {
            // a ground truth is trained by the head of its window only: its row is in one head's list
            for (h = 0; h < 3; ++h) {
                ngt[h] += A.A[h][b].n;
                for (i = 0; i < A.A[h][b].n; ++i) {
                    int g = A.A[h][b].row[i], other;
                    for (other = 0; other < 3; ++other) {
                        int j;
                        if (other == h) continue;
                        for (j = 0; j < A.A[other][b].n; ++j) nobj_ok &= A.A[other][b].row[j] != g;
                    }
                }
            }
        }
        // no other layer's delta holds anything after the forward: the prototype delta is in [proto] and the coefficient deltas in the heads
        for (i = 0; i < net->n; ++i) {
            layer *l = &net->layers[i];
            int is_head = 0;
            for (h = 0; h < 3; ++h) is_head |= i == mr_hk(h);
            if (i == MR_PROTO || is_head) continue;
            bad_other += h_maxabs(l->delta, (size_t)l->batch * l->outputs) != 0;
        }
        {
            int any = 0;
            for (h = 0; h < 3; ++h) any |= A.np[h][0] > 0 || A.np[h][1] > 0;
            MR_CHECK(S_HEADS, !any || h_maxabs(net->layers[MR_PROTO].delta, (size_t)net->layers[MR_PROTO].batch * net->layers[MR_PROTO].outputs) > 0, "%s: the [proto] delta is all 0", cs.name);
        }
        mr_run_free(&run);
        free_network(net);
    }
    mr_windows = 0;
    MR_CHECK(S_HEADS, nobj_ok, "a ground truth is in the lists of two heads");
    MR_CHECK(S_HEADS, bad_other == 0, "%d layers other than [proto] and the heads hold a delta after the forward", bad_other);
    MR_CHECK(S_HEADS, ngt[0] >= 10 && ngt[1] >= 10 && ngt[2] >= 10, "ground truths per head %d, %d, %d (at least 10 each needed)", ngt[0], ngt[1], ngt[2]);
    printf("  %d cases of three heads with windows [0,16), [16,32), [32,1e9) px: ground truths per head %d, %d, %d; each head's cost is its M2a cost plus its own mask term\n", cases, ngt[0], ngt[1], ngt[2]);
}

// ---------------------------------------------------------------- batch
static int mr_all_zero(const float *a, int n)
{
    int k;
    for (k = 0; k < n; ++k) {
        if (a[k] != 0) return 0;
    }
    return 1;
}

static void mr_batch_section(int gpu)
{
    const int sec = gpu < 0 ? S_BATCH : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    static mr_case cs;
    static mr_assign A;
    int h, k, b, seed = 9;
    mr_cfg c1;
    network *net2, *net1;
    mr_run r2, r2b, r10, r11;
    if (mr_make(seed, &cs, &A) < 0) {
        MR_CHECK(sec, 0, "no case");
        return;
    }
    net2 = mr_open(&cs.cfg, gpu);
    r2 = mr_forward(net2, &cs, 0);
    c1 = cs.cfg;
    c1.batch = 1;
    net1 = mr_open(&c1, gpu);
    r10 = mr_forward(net1, &cs, 0);
    r11 = mr_forward(net1, &cs, 1);
    {
        int pn = r10.npd;
        for (h = 0; h < cs.cfg.nh; ++h) {
            int n = r10.nout[h], bad = 0;
            MR_CHECK(sec, mr_close(r2.cost[h], (double)r10.cost[h] + r11.cost[h], 1e-5), "%s head %d: the cost of the batch %.7g, the sum of its images at batch 1 %.7g", tag, h, r2.cost[h], (double)r10.cost[h] + r11.cost[h]);
            for (b = 0; b < 2; ++b) {
                const mr_run *r1 = b ? &r11 : &r10;
                for (k = 0; k < n; ++k) bad += !mr_close(r2.delta[h][(size_t)b * n + k], r1->delta[h][k], 1e-6);
            }
            MR_CHECK(sec, bad == 0, "%s head %d: %d delta entries of the batch differ from the images at batch 1", tag, h, bad);
        }
        {
            int bad = 0;
            for (b = 0; b < 2; ++b) {
                const mr_run *r1 = b ? &r11 : &r10;
                for (k = 0; k < pn; ++k) bad += !mr_close(r2.pdelta[(size_t)b * pn + k], r1->pdelta[k], 1e-6);
            }
            MR_CHECK(sec, bad == 0, "%s: %d prototype delta entries of the batch differ from the slices of the images at batch 1", tag, bad);
        }
    }
    // a second forward gives the same values (no accumulation across forwards)
    r2b = mr_forward(net2, &cs, 0);
    MR_CHECK(sec, mr_same_runs(&r2, &r2b, 1e-7), "%s: a second forward gives other values (cost %.7g, then %.7g)", tag, r2.cost[0], r2b.cost[0]);
    // train 0: the cost is left alone, the deltas are zero, net.truth is never read
    {
        float *truth = net2->truth;
        int ok = 1;
        net2->train = 0;
        net2->truth = 0;
        forward_network(net2);
        net2->truth = truth;
        for (h = 0; h < cs.cfg.nh; ++h) {
            layer *l = &net2->layers[mr_hk(h)];
            ok &= l->cost[0] == r2b.cost[h];
#ifdef GPU
            if (gpu >= 0) {
                float *tmp = malloc((size_t)r2b.nout[h] * sizeof(float));
                cuda_pull_array(l->delta_gpu, tmp, r2b.nout[h]);
                ok &= mr_all_zero(tmp, r2b.nout[h]);
                free(tmp);
            }
#endif
            ok &= mr_all_zero(l->delta, r2b.nout[h]);
        }
#ifdef GPU
        if (gpu >= 0) {
            float *tmp = malloc((size_t)r2b.npd * sizeof(float));
            cuda_pull_array(net2->layers[MR_PROTO].delta_gpu, tmp, r2b.npd);
            ok &= mr_all_zero(tmp, r2b.npd);
            free(tmp);
        } else
#endif
        ok &= mr_all_zero(net2->layers[MR_PROTO].delta, r2b.npd);
        MR_CHECK(sec, ok, "%s: with net.train 0 a cost changed or a delta (head or [proto]) is not 0", tag);
    }
    printf("  %s: image 1 of a batch of 2 equals the image at batch 1 (cost, head delta, prototype slice); a second forward is identical; train 0 leaves cost and deltas alone\n", tag);
    mr_run_free(&r2);
    mr_run_free(&r2b);
    mr_run_free(&r10);
    mr_run_free(&r11);
    free_network(net2);
    free_network(net1);
}

// ---------------------------------------------------------------- backward
static void mr_backward_section(int gpu)
{
    const int sec = gpu < 0 ? S_BACKWARD : S_GPU;
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    static mr_case cs;
    static mr_assign A;
    network *net;
    mr_run run;
    layer *p;
    int n, k, bad = 0, h;
    float *pre, *got;
    if (mr_make(21, &cs, &A) < 0) {
        MR_CHECK(sec, 0, "no case");
        return;
    }
    net = mr_open(&cs.cfg, gpu);
    run = mr_forward(net, &cs, 0);
    p = &net->layers[MR_PROTO];
    n = p->batch * p->inputs;
    pre = malloc((size_t)n * sizeof(float));
    got = malloc((size_t)n * sizeof(float));
    h_fill(pre, (size_t)n, 4242, 1.0f);
    // backward_proto_layer alone: p + l.delta
    {
        network nn = *net;
        memcpy(got, pre, (size_t)n * sizeof(float));
#ifdef GPU
        if (gpu >= 0) {
            float *dev = cuda_make_array(pre, n);
            nn.delta_gpu = dev;
            p->backward_gpu(*p, nn);
            cuda_pull_array(dev, got, n);
            cuda_free(dev);
        } else
#endif
        {
            nn.delta = got;
            p->backward(*p, nn);
        }
    }
    for (k = 0; k < n; ++k) bad += !mr_close(got[k], (double)pre[k] + run.pdelta[k], 1e-5);
    MR_CHECK(sec, bad == 0, "%s: backward_proto_layer does not turn the previous delta p into p + l.delta in %d of %d entries", tag, bad, n);
    // backward_network: the layer before [proto] (layer 1) holds its pre-filled delta plus the prototype delta, the convolution before a head holds the head's delta
    {
        layer *prev = &net->layers[MR_PROTO - 1];
        int m = prev->batch * prev->outputs;
        float *after = malloc((size_t)m * sizeof(float));
        MR_CHECK(sec, m == n, "%s: the layer before [proto] has %d outputs, [proto] %d", tag, m, n);
        memcpy(got, pre, (size_t)n * sizeof(float));
#ifdef GPU
        if (gpu >= 0) cuda_push_array(prev->delta_gpu, pre, n);
        else
#endif
        memcpy(prev->delta, pre, (size_t)n * sizeof(float));
        backward_network(net);
#ifdef GPU
        if (gpu >= 0) cuda_pull_array(prev->delta_gpu, after, m);
        else
#endif
        memcpy(after, prev->delta, (size_t)m * sizeof(float));
        bad = 0;
        for (k = 0; k < m; ++k) bad += !mr_close(after[k], (double)pre[k] + run.pdelta[k], 1e-5);
        MR_CHECK(sec, bad == 0, "%s: after backward_network the layer before [proto] differs from its pre-filled delta plus the prototype delta in %d of %d entries", tag, bad, m);
        free(after);
        for (h = 0; h < cs.cfg.nh; ++h) {
            layer *cv = &net->layers[mr_hk(h) - 1];
            int mm = cv->batch * cv->outputs;
            float *d = malloc((size_t)mm * sizeof(float));
#ifdef GPU
            if (gpu >= 0) cuda_pull_array(cv->delta_gpu, d, mm);
            else
#endif
            memcpy(d, cv->delta, (size_t)mm * sizeof(float));
            bad = 0;
            for (k = 0; k < mm; ++k) bad += !mr_close(d[k], run.delta[h][k], 1e-5);
            MR_CHECK(sec, mm == run.nout[h] && bad == 0, "%s head %d: the convolution before the head holds %d of %d entries unlike the head's delta (coefficient planes included)", tag, h, bad, mm);
            free(d);
        }
    }
    printf("  %s: backward adds l.delta into a pre-filled previous delta (%d floats); after backward_network the layer before [proto] and the convolutions before the heads hold the deltas\n", tag, n);
    free(pre);
    free(got);
    mr_run_free(&run);
    free_network(net);
}

// ---------------------------------------------------------------- resize
static mr_cfg mr_resize_cfg(int w, int h)
{
    mr_cfg c = mr_cfg_default(1);
    c.wpx = w;
    c.hpx = h;
    c.C = 2;
    c.NM = 2;
    c.sw[0] = c.sh[0] = 8;
    c.W[0] = (w - 1) / 8 + 1;
    c.H[0] = (h - 1) / 8 + 1;
    return c;
}

// the hand numbers of the layers at the net size w x h (grid (w - 1) / 8 + 1, plane w / 4)
static void mr_check_geometry(int sec, const char *what, network *net, int w, int h)
{
    layer *p = &net->layers[MR_PROTO], *l = &net->layers[mr_hk(0)];
    int pw = w / 4, ph = h / 4, gw = (w - 1) / 8 + 1, gh = (h - 1) / 8 + 1, per = 4 + 2 + 2;
    MR_CHECK(sec, p->out_w == pw && p->out_h == ph && p->w == pw && p->h == ph && p->outputs == 2 * pw * ph && p->inputs == p->outputs && p->truths == pw * ph, "%s: [proto] %d x %d, out %d x %d, outputs %d, truths %d, expected %d x %d, %d and %d", what, p->w,
             p->h, p->out_w, p->out_h, p->outputs, p->truths, pw, ph, 2 * pw * ph, pw * ph);
    MR_CHECK(sec, l->w == gw && l->h == gh && l->outputs == per * gw * gh, "%s: head %d x %d, outputs %d, expected %d x %d and %d", what, l->w, l->h, l->outputs, gw, gh, per * gw * gh);
    MR_CHECK(sec, net->truths == 5 * l->max_boxes + pw * ph && net->truth_blocks == 2, "%s: net->truths %d (blocks %d), expected %d (2)", what, net->truths, net->truth_blocks, 5 * l->max_boxes + pw * ph);
    MR_CHECK(sec, l->truth_offset == 0 && p->truth_offset == 5 * l->max_boxes && l->truth_stride == net->truths && p->truth_stride == net->truths, "%s: offsets %d and %d, strides %d and %d, expected 0, %d and %d", what, l->truth_offset,
             p->truth_offset, l->truth_stride, p->truth_stride, 5 * l->max_boxes, net->truths);
}

static void mr_resize_run(int gpu, int w1, int h1, int w2, int h2)
{
    const int sec = gpu < 0 ? S_RESIZE : S_GPU;
    static mr_case cs;
    static mr_assign A;
    mr_cfg c1 = mr_resize_cfg(w1, h1);
    network *net = mr_open(&c1, gpu);
    int step;
    char what[96];
    const int sizes[3][2] = {{w1, h1}, {w2, h2}, {w1, h1}};
    for (step = 0; step < 3; ++step) {
        int w = sizes[step][0], h = sizes[step][1];
        mr_run run;
        if (step > 0) {
            resize_network(net, w, h);
            if (gpu >= 0) gpu_index = gpu;
        }
        snprintf(what, sizeof what, "%s %dx%d%s", gpu < 0 ? "cpu" : "gpu", w, h, step ? (step == 1 ? " (resized)" : " (back)") : "");
        mr_check_geometry(sec, what, net, w, h);
        mr_forced = 1;
        mr_forced_cfg = mr_resize_cfg(w, h);
        if (mr_make(300 + step, &cs, &A) < 0) {
            mr_forced = 0;
            MR_CHECK(sec, 0, "%s: no case", what);
            continue;
        }
        mr_forced = 0;
        run = mr_forward(net, &cs, 0);
        mr_check_oracle(sec, what, &cs, &A, &run, 0, 0, 0);
        mr_run_free(&run);
    }
    printf("  %s: %dx%d -> %dx%d -> %dx%d: geometry by hand, forward and loss against the oracle at each size\n", gpu < 0 ? "cpu" : "gpu", w1, h1, w2, h2, w1, h1);
    free_network(net);
}

static void mr_resize_section(int gpu)
{
    mr_resize_run(gpu, 64, 64, 128, 128);
    mr_resize_run(gpu, 64, 32, 96, 64);
}

// ---------------------------------------------------------------- finite
static int mr_run_finite(const mr_run *r)
{
    int h, k, ok = 1;
    for (h = 0; h < r->nh; ++h) {
        ok &= (r->cost_bits[h] & 0x7f800000U) != 0x7f800000U;
        for (k = 0; k < r->nout[h]; ++k) ok &= mr_fin(r->delta[h][k]) && mr_fin(r->out[h][k]);
    }
    for (k = 0; k < r->npd; ++k) ok &= mr_fin(r->pdelta[k]);
    return ok;
}

static void mr_finite_section(void)
{
    static mr_case cs;
    static mr_assign A;
    int kind, k, b, h;
    for (kind = 0; kind < 3; ++kind) {
        static const double mag[3] = {1e4, 30, 1e4};
        const mr_cfg *c;
        network *net;
        mr_run run;
        char label[160];
        if (mr_make(11 + kind, &cs, &A) < 0) {
            MR_CHECK(S_FINITE, 0, "no case");
            continue;
        }
        c = &cs.cfg;
        for (b = 0; b < c->batch; ++b) {
            for (k = 0; k < c->NM * (c->wpx / 4) * (c->hpx / 4); ++k) cs.proto[b][k] = (h_hash((uint32_t)(k * 7 + b)) & 1) ? (float)mag[kind] : -(float)mag[kind];
            for (h = 0; h < c->nh; ++h) {
                int cells = c->W[h] * c->H[h];
                for (k = 0; k < c->NM * cells; ++k) cs.coef[h][b][k] = (h_hash((uint32_t)(k * 13 + h * 5 + b)) & 1) ? (float)mag[kind] : -(float)mag[kind];
            }
        }
        // the third round also puts tw, th at +-1e4 (as M2a) on every other cell
        if (kind == 2) {
            for (b = 0; b < c->batch; ++b) {
                for (h = 0; h < c->nh; ++h) {
                    int cells = c->W[h] * c->H[h], cell;
                    for (cell = 0; cell < cells; cell += 2) {
                        cs.raw[h][b][2 * cells + cell] = (cell & 2) ? 1e4f : -1e4f;
                        cs.raw[h][b][3 * cells + cell] = (cell & 1) ? -1e4f : 1e4f;
                    }
                }
            }
        }
        snprintf(label, sizeof label, "%s %s", cs.name, kind == 1 ? "+-30" : (kind == 0 ? "+-1e4" : "+-1e4 and tw, th +-1e4"));
        if (mr_oracle_all(&cs, &A, &(const char *){""}) == 0 && kind != 2) {
            MR_CHECK(S_FINITE, 0, "%s: the oracle refuses the case", label);
            continue;
        }
        net = mr_open(c, -1);
        run = mr_forward(net, &cs, 0);
        MR_CHECK(S_FINITE, mr_run_finite(&run), "%s: the cost, an output or a delta is not finite (cost %g)", label, run.cost[0]);
        if (kind != 2) mr_check_oracle(S_FINITE, label, &cs, &A, &run, 0, 0, 0);
        printf("  %s: cost %.6g finite, every delta finite\n", label, run.cost[0]);
        mr_run_free(&run);
        free_network(net);
    }
    // a NaN coefficient at a positive: the layer alone is run again on its input with the NaN put in (a NaN through the convolutions would
    // spread to every channel). That positive's pixels have no finite logit: they add nothing to the loss or the deltas; the other positives are unchanged.
    {
        network *net;
        mr_run run;
        const mr_cfg *c;
        int cell = -1, i, kk, found = 0;
        // one head: a case with at least two positives of non-empty crops in image 0
        c = &cs.cfg;
        for (kk = 17; kk < 600 && !found; ++kk) {
            int np = 0;
            if (mr_make(kk, &cs, &A) < 0) continue;
            if (c->nh != 1) continue;
            for (i = 0; i < A.np[0][0]; ++i) np += A.pos[0][0][i].n > 0;
            found = np >= 2;
        }
        MR_CHECK(S_FINITE, found, "no case with one head and two positives for the NaN coefficient");
        if (found) {
        net = mr_open(c, -1);
        run = mr_forward(net, &cs, 0);
        mr_run_free(&run);
        for (i = 0; i < A.np[0][0]; ++i) {
            if (A.pos[0][0][i].n > 0) {
                cell = A.pos[0][0][i].cell;
                break;
            }
        }
        {
            layer *l = &net->layers[mr_hk(0)], *prev = &net->layers[mr_hk(0) - 1], *p = &net->layers[MR_PROTO];
            network nn = *net;
            int cells = c->W[0] * c->H[0], per = mr_per(c), n = l->batch * l->outputs, pn = p->batch * p->outputs, k2, bad = 0, nz = 0;
            uint32_t nan_bits = 0x7fc00000U;
            float nanv, *in = malloc((size_t)n * sizeof(float));
            double cost, ref[(7 + MR_MAXNM) * MR_MAXCELL], dproto[MR_MAXNM * MR_MAXPP], coef[MR_MAXNM * MR_MAXCELL], proto[MR_MAXNM * MR_MAXPP], dcoef[MR_MAXNM * MR_MAXCELL];
            mm_pos reduced[MR_MAXCELL];
            int nr = 0;
            moc o = mr_oc(c, 0);
            memcpy(&nanv, &nan_bits, sizeof nanv);
            memcpy(in, prev->output, (size_t)n * sizeof(float));
            in[(size_t)(4 + c->C) * cells + cell] = nanv;   // image 0, coefficient plane 0
            memset(p->delta, 0, (size_t)pn * sizeof(float));
            nn.input = in;
            nn.train = 1;
            l->forward(*l, nn);
            // oracle: image 0 without the positive at `cell`; image 1 as it is
            cost = 0;
            memset(dproto, 0, sizeof dproto);
            for (i = 0; i < A.np[0][0]; ++i) {
                if (A.pos[0][0][i].cell != cell) reduced[nr++] = A.pos[0][0][i];
            }
            {
                double raw[7 * MR_MAXCELL];
                mr_doubles(cs.raw[0][0], (4 + c->C) * cells, raw);
                mr_doubles(cs.coef[0][0], c->NM * cells, coef);
                mr_doubles(cs.proto[0], c->NM * (c->wpx / 4) * (c->hpx / 4), proto);
                memset(dcoef, 0, sizeof dcoef);
                cost = mo_loss(&o, raw, &A.A[0][0]);
                mo_delta(&o, raw, &A.A[0][0], ref);
                cost += mm_term(c, 0, &A.A[0][0], cs.plane[0], reduced, nr, coef, proto, dcoef, dproto, -1, -1);
            }
            {
                double c1 = cost, d1[MR_MAXNM * MR_MAXPP];
                double raw[7 * MR_MAXCELL], cf[MR_MAXNM * MR_MAXCELL], pr[MR_MAXNM * MR_MAXPP], dc[MR_MAXNM * MR_MAXCELL];
                memset(d1, 0, sizeof d1);
                memset(dc, 0, sizeof dc);
                mr_doubles(cs.raw[0][1], (4 + c->C) * cells, raw);
                mr_doubles(cs.coef[0][1], c->NM * cells, cf);
                mr_doubles(cs.proto[1], c->NM * (c->wpx / 4) * (c->hpx / 4), pr);
                c1 += mo_loss(&o, raw, &A.A[0][1]);
                c1 += mm_term(c, 0, &A.A[0][1], cs.plane[1], A.pos[0][1], A.np[0][1], cf, pr, dc, d1, -1, -1);
                cost = c1;
                for (k2 = 0; k2 < c->NM * (c->wpx / 4) * (c->hpx / 4); ++k2) bad += !mr_close(p->delta[(size_t)(c->NM * (c->wpx / 4) * (c->hpx / 4)) + k2], d1[k2], 1e-4);
            }
            for (k2 = 0; k2 < c->NM * (c->wpx / 4) * (c->hpx / 4); ++k2) bad += !mr_close(p->delta[k2], dproto[k2], 1e-4);
            for (k2 = 0; k2 < c->NM; ++k2) nz += l->delta[(size_t)(4 + c->C + k2) * cells + cell] != 0;
            MR_CHECK(S_FINITE, mr_fin(l->cost[0]) && mr_close(l->cost[0], cost, 1e-4), "NaN coefficient: *l.cost %g, oracle without that positive %g", l->cost[0], cost);
            MR_CHECK(S_FINITE, nz == 0, "NaN coefficient: the cell has %d non-zero coefficient deltas", nz);
            MR_CHECK(S_FINITE, bad == 0, "NaN coefficient: %d prototype delta entries are not finite or differ from the oracle without that positive", bad);
            for (k2 = 0; k2 < n; ++k2) bad += !mr_fin(l->delta[k2]);
            MR_CHECK(S_FINITE, bad == 0, "NaN coefficient: a delta entry is not finite");
            printf("  NaN coefficient at cell %d of image 0: cost %.6g finite, the positive adds nothing\n", cell, l->cost[0]);
            (void)per;
            free(in);
        }
        free_network(net);
        }
    }
}

// ---------------------------------------------------------------- main
int main(void)
{
    int i, fails = 0, total = 0;
    // the aborts first, before anything touches CUDA
    mr_spawn_all();
    printf("parse\n");
    mr_parse_section();
    printf("layout\n");
    mr_layout_section();
    printf("refused\n");
    mr_report_refused();
    printf("hand_a, hand_b, edge\n");
    mr_hand_a(-1);
    mr_hand_b(-1);
    mr_edge_section(-1);
    printf("loss, fd\n");
    mr_loss_section();
    printf("rows\n");
    mr_rows_section();
    mr_rows_values();
    printf("heads\n");
    mr_heads_section();
    printf("batch\n");
    mr_batch_section(-1);
    printf("backward\n");
    mr_backward_section(-1);
    printf("resize\n");
    mr_resize_section(-1);
    printf("finite\n");
    mr_finite_section();
    printf("gpu\n");
#ifdef GPU
    mr_hand_a(0);
    mr_hand_b(0);
    mr_edge_section(0);
    mr_batch_section(0);
    mr_backward_section(0);
    mr_resize_section(0);
#else
    printf("  SKIP: built without GPU\n");
#endif
    remove("obj/maskref.cfg");
    for (i = 0; i < S_N; ++i) {
        fails += mr_fails[i];
        total += mr_checks[i];
    }
    if (fails) {
        printf("maskref: FAIL (%d of %d checks)\n", fails, total);
        for (i = 0; i < S_N; ++i) printf("  %-9s %5d checks, %d failed\n", mr_secname[i], mr_checks[i], mr_fails[i]);
        return 1;
    }
    printf("maskref: PASS (");
    for (i = 0; i < S_N; ++i) printf("%s%s %d", i ? ", " : "", mr_secname[i], mr_checks[i]);
    printf(" checks)\n");
    return 0;
}
