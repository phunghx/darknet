// Truth blocks: several loss heads read different parts of one net->truth row.
//
// The cfg key truth_block puts a loss head ([yolo], [region], [detection],
// [iseg], [logistic], [cost], [softmax] unless noloss=1) in a block of the
// per-sample truth row. The parser lays the blocks out by number (layout_truth),
// the host consumers index b * truth_stride + truth_offset, and the flat ones
// ([softmax], [logistic], [cost]) gather their rows (truth_view). This program
// checks the layout against hand numbers and every head against a reference:
//
//   layout    truth_offset, truth_stride, truth_block, truths, truth_blocks and
//             truth_gather_n of the nets of tests/cfg/truth_*.cfg equal the numbers
//             written down below (never read back from the code under test); every
//             cfg of cfg/ and tests/cfg/ has the one-block layout of old
//   host      [yolo], [region], [detection], [iseg] at an offset > 0, batch 2,
//             distinct rows: cost and delta equal those of a single-head reference net
//             that is fed only that sub-row
//   flat      [softmax], [logistic], [cost] (sse, L1) likewise: cost, delta, output
//   trunk     the gradient into the shared trunk equals the sum of the references'
//   gpu       the same on the GPU, CPU against GPU for the flat heads, [cost] smooth
//   resize    resize_network keeps offsets, strides, truths and the scratch right
//   refused   the parser refuses what it must, and only that
//   train     train_network and train_network_sgd refuse a row of the wrong width
//   predict   network_predict on a net with two blocks
//
// A reference net is built from its own cfg (tests/cfg/truth_ref_*.cfg: the trunk,
// one head, no truth_block key) and shares no code with layout_truth or truth_view:
// one block, so every layer reads b * s(l) from the start of its sub-row, as before
// this change. The rows of the multi-head net are laid out here by the hand numbers.
//
// The aborts (refusals, the train checks, predict, whose mutant dies on a null
// read) run in child processes forked first, before any CUDA call: a child forked
// after the parent used CUDA cannot use it. A build without GPU prints SKIP for the
// gpu section.
#include "harness.h"
#include "detection_layer.h"
#include "iseg_layer.h"
#include "region_layer.h"
#include "yolo_layer.h"

#include <fcntl.h>
#include <glob.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

enum { S_LAYOUT, S_HOST, S_FLAT, S_TRUNK, S_GPU, S_RESIZE, S_REFUSED, S_TRAIN, S_PREDICT, S_N };
static const char *tr_secname[S_N] = {"layout", "host", "flat", "trunk", "gpu", "resize", "refused", "train", "predict"};
static int tr_checks[S_N], tr_fails[S_N];

static void tr_note(int sec, int ok)
{
    ++tr_checks[sec];
    if (!ok) ++tr_fails[sec];
}

#define TR_CHECK(sec, cond, ...)                          \
    do {                                                  \
        int tr_ok_ = (cond) ? 1 : 0;                      \
        tr_note((sec), tr_ok_);                           \
        if (!tr_ok_) {                                    \
            printf("  FAIL %s: ", tr_secname[(sec)]);     \
            printf(__VA_ARGS__);                          \
            printf("\n");                                 \
        }                                                 \
    } while (0)

// ---------------------------------------------------------------- plumbing
static int tr_saved_out = -1, tr_saved_err = -1;

// The loss layers print a line per forward and the parser one per layer.
static void tr_mute(void)
{
    int nul;
    fflush(stdout);
    fflush(stderr);
    tr_saved_out = dup(1);
    tr_saved_err = dup(2);
    nul = open("/dev/null", O_WRONLY);
    if (nul >= 0) {
        dup2(nul, 1);
        dup2(nul, 2);
        close(nul);
    }
}

static void tr_unmute(void)
{
    fflush(stdout);
    fflush(stderr);
    if (tr_saved_out >= 0) dup2(tr_saved_out, 1);
    if (tr_saved_err >= 0) dup2(tr_saved_err, 2);
    if (tr_saved_out >= 0) close(tr_saved_out);
    if (tr_saved_err >= 0) close(tr_saved_err);
    tr_saved_out = tr_saved_err = -1;
}

static network *tr_parse(const char *cfg, int gpu)
{
    network *net;
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    tr_mute();
    net = parse_network_cfg((char *)cfg);
    tr_unmute();
    gpu_index = gpu;
    *net->seen = 0;
    return net;
}

static void tr_write(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    if (!f) {
        printf("  cannot write %s\n", path);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

// src with its height= and width= lines replaced.
static void tr_cfg_size(const char *src, const char *dst, int size)
{
    FILE *in = fopen(src, "r"), *out = fopen(dst, "w");
    char line[256];
    if (!in || !out) {
        printf("  cannot copy %s to %s\n", src, dst);
        exit(2);
    }
    while (fgets(line, sizeof line, in)) {
        if (!strncmp(line, "height=", 7)) fprintf(out, "height=%d\n", size);
        else if (!strncmp(line, "width=", 6)) fprintf(out, "width=%d\n", size);
        else fputs(line, out);
    }
    fclose(in);
    fclose(out);
}

static float tr_u(uint32_t seed, uint32_t i)
{
    return (float)(h_hash(seed + i * 0x9e3779b9U) >> 8) * (1.0f / 16777216.0f);   // [0, 1)
}

// Weights and biases of every convolution from the hash, one seed per layer.
static void tr_fill_net(network *net, uint32_t tag)
{
    int i;
    for (i = 0; i < net->n; ++i) {
        layer *l = &net->layers[i];
        if (l->type != CONVOLUTIONAL) continue;
        h_fill(l->weights, (size_t)l->nweights, h_seed("truthref.w", tag * 64 + (uint32_t)i), i == 0 ? 0.25f : 0.3f);
        h_fill(l->biases, (size_t)l->n, h_seed("truthref.b", tag * 64 + (uint32_t)i), 0.1f);
    }
}

static int tr_copy_conv(network *dst, int di, network *src, int si)
{
    layer *d = &dst->layers[di], *s = &src->layers[si];
    if (d->type != CONVOLUTIONAL || s->type != CONVOLUTIONAL || d->nweights != s->nweights || d->n != s->n) return 0;
    memcpy(d->weights, s->weights, (size_t)s->nweights * sizeof(float));
    memcpy(d->biases, s->biases, (size_t)s->n * sizeof(float));
    return 1;
}

// ---------------------------------------------------------------- rows
// What a head's sub-row holds. Sizes are those of the cfgs: [yolo] 90 boxes of 5
// floats, [region] (coords 6) 30 boxes of 7, [detection] (side 4, 2 classes, 4
// coords) 16 cells of 7, [iseg] (4 x 4) 90 slots of 17.
enum { K_SOFT, K_LOGI, K_COST, K_YOLO, K_REGION, K_DET, K_ISEG, K_REGHIT };

static void tr_row(int kind, float *p, int n, uint32_t seed)
{
    int k, t, c;
    memset(p, 0, (size_t)n * sizeof(float));
    switch (kind) {
    case K_SOFT: {
        float sum = 0;
        for (k = 0; k < n; ++k) {
            p[k] = 0.4f + tr_u(seed, (uint32_t)k);
            sum += p[k];
        }
        for (k = 0; k < n; ++k) p[k] /= sum;
        break;
    }
    case K_LOGI:
        for (k = 0; k < n; ++k) p[k] = 0.1f + 0.8f * tr_u(seed, (uint32_t)k);
        break;
    case K_COST:
        for (k = 0; k < n; ++k) p[k] = 2.0f * tr_u(seed, (uint32_t)k) - 1.0f;
        break;
    case K_YOLO:
    case K_REGION: {
        int per = kind == K_YOLO ? 5 : 7;
        for (t = 0; t < 2; ++t) {
            float *q = p + t * per;
            q[0] = 0.15f + 0.7f * tr_u(seed, (uint32_t)(10 * t + 0));
            q[1] = 0.15f + 0.7f * tr_u(seed, (uint32_t)(10 * t + 1));
            q[2] = 0.2f + 0.5f * tr_u(seed, (uint32_t)(10 * t + 2));
            q[3] = 0.2f + 0.5f * tr_u(seed, (uint32_t)(10 * t + 3));
            if (kind == K_REGION) q[5] = 0.7f;   // the mask of coords 6, read at +5
            q[per - 1] = (float)(int)(2.0f * tr_u(seed, (uint32_t)(10 * t + 4)));
        }
        break;
    }
    case K_DET:
        for (c = 0; c < 16; ++c) {
            float *q = p + 7 * c;
            if (!(tr_u(seed, (uint32_t)(100 + c)) < 0.4f || c == (int)((seed >> 4) % 16))) continue;
            q[0] = 1;
            q[1 + (int)(2.0f * tr_u(seed, (uint32_t)(200 + c)))] = 1;
            q[3] = 4.0f * tr_u(seed, (uint32_t)(300 + c));
            q[4] = 4.0f * tr_u(seed, (uint32_t)(400 + c));
            q[5] = 0.2f + 0.6f * tr_u(seed, (uint32_t)(500 + c));
            q[6] = 0.2f + 0.6f * tr_u(seed, (uint32_t)(600 + c));
        }
        break;
    case K_REGHIT:   // tr_reghit fills it: the row depends on the sample and the head
        break;
    case K_ISEG:
        p[0] = 1;
        for (k = 0; k < 16; ++k) p[1 + k] = tr_u(seed, (uint32_t)k) < 0.5f ? 1.0f : 0.0f;
        p[1 + 1] = p[1 + 6] = 1;
        p[17] = 0;
        for (k = 0; k < 16; ++k) p[18 + k] = tr_u(seed, (uint32_t)(50 + k)) < 0.5f ? 1.0f : 0.0f;
        p[18 + 2] = p[18 + 9] = p[18 + 13] = 1;
        p[34] = -1;   // no third instance
        break;
    }
}

// The [region] rows of truth_regionign.cfg (8 x 8 grid, anchor 6 x 6 cells, coords 6, 2 classes): two
// boxes per sample, centred on the cell {i, j} below, 0.75 x 0.75 of the image, class = the sample.
// With zero weights every cell predicts its own centre at that size: the matched cell is the one
// the truth is assigned to; its four neighbours have an iou of 0.714 > thresh = 0.6 with the box and
// are ignored by the no-object loop. Indexes: [head][sample][box][i, j]. The cells of one sample
// are far enough apart that no neighbour of one box is the matched cell of another.
#define TR_HIT_W 8
static const int tr_hit_cell[2][2][2][2] = {{{{1, 1}, {6, 6}}, {{2, 5}, {5, 2}}}, {{{3, 4}, {6, 1}}, {{4, 3}, {1, 6}}}};

static void tr_reghit(float *p, int b, int which)
{
    int t;
    for (t = 0; t < 2; ++t) {
        float *q = p + 7 * t;
        q[0] = ((float)tr_hit_cell[which][b][t][0] + 0.5f) / TR_HIT_W;
        q[1] = ((float)tr_hit_cell[which][b][t][1] + 0.5f) / TR_HIT_W;
        q[2] = q[3] = 0.75f;
        q[5] = 0.7f;   // the mask of coords 6, read at +5
        q[6] = (float)b;
    }
}

// ---------------------------------------------------------------- the nets
// A head of a multi-head net: where its loss layers are, where its reference net
// keeps them, and the offset and size of its sub-row. mconv is the head's
// convolution in the multi-head net; in a reference net it is always layer 2
// (trunk, [route], convolution, loss).
#define TR_RCONV 2

typedef struct {
    int kind;
    const char *ref;
    int mconv;
    int nloss, mloss[2], rloss[2];
    int off, n;
    const char *what;
} tr_head;

typedef struct {
    const char *name;
    const char *cfg;
    int truths;   // floats of one row
    int nheads;
    tr_head h[5];
} tr_net;

#define REF(x) "tests/cfg/truth_ref_" x ".cfg"

static const tr_net tr_nets[] = {
    {"host", "tests/cfg/truth_host.cfg", 2334, 5, {
        {K_SOFT,   REF("softmax"),   2,  1, {3},  {3}, 0,   32,   "[softmax]"},
        {K_YOLO,   REF("yolo"),      5,  1, {6},  {3}, 32,  450,  "[yolo]"},
        {K_REGION, REF("region"),    8,  1, {9},  {3}, 482, 210,  "[region]"},
        {K_DET,    REF("detection"), 11, 1, {12}, {3}, 692, 112,  "[detection]"},
        {K_ISEG,   REF("iseg"),      14, 1, {15}, {3}, 804, 1530, "[iseg]"}}},
    {"mixed", "tests/cfg/truth_mixed.cfg", 530, 3, {
        {K_COST, REF("cost_sse"), 2, 1, {3}, {3}, 482, 48,  "[cost] sse"},
        {K_SOFT, REF("softmax"),  5, 1, {6}, {3}, 0,   32,  "[softmax]"},
        {K_YOLO, REF("yolo"),     8, 1, {9}, {3}, 32,  450, "[yolo]"}}},
    {"flat_a", "tests/cfg/truth_flat_a.cfg", 96, 3, {
        {K_COST, REF("cost_sse"), 2, 1, {3}, {3}, 48, 48, "[cost] sse"},
        {K_SOFT, REF("softmax"),  5, 1, {6}, {3}, 0,  32, "[softmax]"},
        {K_LOGI, REF("logistic"), 8, 1, {9}, {3}, 32, 16, "[logistic]"}}},
    {"flat_b", "tests/cfg/truth_flat_b.cfg", 48, 2, {
        {K_LOGI, REF("logistic"),    2, 1, {3},    {3},    0,  16, "[logistic]"},
        {K_SOFT, REF("softcost_l1"), 5, 2, {6, 7}, {3, 4}, 16, 32, "[softmax]+[cost] L1"}}},
    {"iseg_yolo2", "tests/cfg/truth_iseg_yolo2.cfg", 1980, 3, {
        {K_ISEG, REF("iseg"), 2, 1, {3}, {3}, 0,    1530, "[iseg]"},
        {K_YOLO, REF("yolo"), 5, 1, {6}, {3}, 1530, 450,  "[yolo] 1"},
        {K_YOLO, REF("yolo"), 8, 1, {9}, {3}, 1530, 450,  "[yolo] 2"}}},
    {"regionign", "tests/cfg/truth_regionign.cfg", 420, 2, {
        {K_REGHIT, REF("regionign"), 2, 1, {3}, {3}, 0,   210, "[region] 0"},
        {K_REGHIT, REF("regionign"), 5, 1, {6}, {3}, 210, 210, "[region] 1"}}},
};
#define TR_NNETS ((int)(sizeof tr_nets / sizeof tr_nets[0]))

// The GPU-only net: a [cost] with smooth.
#ifdef GPU
static const tr_net tr_smooth = {"smooth", "tests/cfg/truth_smooth.cfg", 80, 2, {
    {K_SOFT, REF("softmax"),     2, 1, {3}, {3}, 0,  32, "[softmax]"},
    {K_COST, REF("cost_smooth"), 5, 1, {6}, {3}, 32, 48, "[cost] sse smooth 0.1"}}};
#endif

typedef struct {
    const tr_net *N;
    int gpu;
    network *mc;   // the CPU multi-head net, always
    network *m;    // the net under test: mc, or its GPU twin
    network *r[5];
} tr_state;

static void tr_path(char *buf, size_t cap, const char *name, int k)
{
    if (k < 0) snprintf(buf, cap, "obj/truthref.%s.w", name);
    else snprintf(buf, cap, "obj/truthref.%s.%d.w", name, k);
}

// Parses the multi-head net and one reference per head, with equal weights: the
// trunk and the head's convolution of the multi-head net are copied into the
// reference. For the GPU the nets are parsed at gpu 0 and read the weights back.
static int tr_open(tr_state *s, const tr_net *N, int gpu)
{
    int k, ok = 1;
    char path[96];
    memset(s, 0, sizeof *s);
    s->N = N;
    s->gpu = gpu;
    s->mc = tr_parse(N->cfg, -1);
    tr_fill_net(s->mc, h_seed(N->name, 1) >> 24);
    for (k = 0; k < N->nheads; ++k) {   // K_REGHIT: every cell predicts its centre (copied to the references below)
        layer *c = &s->mc->layers[N->h[k].mconv];
        if (N->h[k].kind != K_REGHIT) continue;
        memset(c->weights, 0, (size_t)c->nweights * sizeof(float));
        memset(c->biases, 0, (size_t)c->n * sizeof(float));
    }
    for (k = 0; k < N->nheads; ++k) {
        network *r = tr_parse(N->h[k].ref, -1);
        ok &= tr_copy_conv(r, 0, s->mc, 0);
        ok &= tr_copy_conv(r, TR_RCONV, s->mc, N->h[k].mconv);
        if (gpu) {
            tr_path(path, sizeof path, N->name, k);
            h_save(r, path);
            free_network(r);
        } else {
            s->r[k] = r;
        }
    }
    if (!gpu) {
        s->m = s->mc;
        return ok;
    }
#ifdef GPU
    tr_path(path, sizeof path, N->name, -1);
    h_save(s->mc, path);
    s->m = tr_parse(N->cfg, 0);
    h_load_weights(s->m, path);
    for (k = 0; k < N->nheads; ++k) {
        tr_path(path, sizeof path, N->name, k);
        s->r[k] = tr_parse(N->h[k].ref, 0);
        h_load_weights(s->r[k], path);
        remove(path);
    }
    tr_path(path, sizeof path, N->name, -1);
    remove(path);
#endif
    return ok;
}

static void tr_close_state(tr_state *s)
{
    int k;
    for (k = 0; k < 5; ++k) {
        if (s->r[k]) free_network(s->r[k]);
    }
    if (s->m && s->m != s->mc) free_network(s->m);
    if (s->mc) free_network(s->mc);
    memset(s, 0, sizeof *s);
}

// Input from the hash, the rows by the hand numbers: the multi-head net gets the
// whole row, each reference only its sub-row. Returns 0 when a net does not hold
// the floats the hand numbers say (the layout section reports that).
static int tr_feed(network *m, network **r, const tr_head *h, int nheads, int truths, uint32_t tag)
{
    int k, b, batch = m->batch;
    size_t nin = (size_t)m->inputs * batch;
    float *rows;
    if (m->truths != truths) return 0;
    for (k = 0; k < nheads; ++k) {
        if (r[k]->truths != h[k].n || (size_t)r[k]->inputs * r[k]->batch != nin) return 0;
    }
    rows = calloc((size_t)truths * batch, sizeof(float));
    for (b = 0; b < batch; ++b) {
        for (k = 0; k < nheads; ++k) {
            tr_row(h[k].kind, rows + (size_t)b * truths + h[k].off, h[k].n, h_seed("truthref.row", tag + 16 * (uint32_t)b + (uint32_t)k));
            if (h[k].kind == K_REGHIT) tr_reghit(rows + (size_t)b * truths + h[k].off, b, h[k].off != 0);
        }
    }
    h_fill(m->input, nin, h_seed("truthref.in", tag), 1.0f);
    memcpy(m->truth, rows, (size_t)truths * batch * sizeof(float));
    for (k = 0; k < nheads; ++k) {
        memcpy(r[k]->input, m->input, nin * sizeof(float));
        for (b = 0; b < batch; ++b) memcpy(r[k]->truth + (size_t)b * h[k].n, rows + (size_t)b * truths + h[k].off, (size_t)h[k].n * sizeof(float));
        r[k]->train = 1;
    }
    m->train = 1;
    free(rows);
    return 1;
}

static void tr_forward(network *m, network **r, int nheads)
{
    int k;
    tr_mute();
    forward_network(m);
    for (k = 0; k < nheads; ++k) forward_network(r[k]);
    tr_unmute();
}

// 0 output, 1 delta, 2 loss of a layer, from the device on a GPU net.
static float *tr_arr(const network *net, const layer *l, int which)
{
    size_t n = which == 2 ? (size_t)l->inputs * l->batch : (size_t)l->outputs * l->batch;
    float *a = malloc(n * sizeof(float) + 1);
#ifdef GPU
    if (net->gpu_index >= 0 && which != 2) {
        cuda_pull_array(which == 0 ? l->output_gpu : l->delta_gpu, a, n);
        return a;
    }
#endif
    (void)net;
    memcpy(a, which == 0 ? l->output : which == 1 ? l->delta : l->loss, n * sizeof(float));
    return a;
}

static int tr_cost_close(float a, float b, double tol)
{
    double d = fabs((double)a - (double)b), m = fabs((double)b);
    return h_finite(a) && h_finite(b) && d <= tol * (m > 1e-6 ? m : 1e-6);
}

// One head of the multi-head net against its reference: cost, delta, output (and
// the loss array of [softmax] and [logistic]); the delta must not be all zero.
static void tr_cmp_head(network *m, network *r, const tr_head *h, int sec, const char *label, double tol)
{
    int j;
    for (j = 0; j < h->nloss; ++j) {
        layer *L = &m->layers[h->mloss[j]], *R = &r->layers[h->rloss[j]];
        size_t n = (size_t)L->outputs * L->batch;
        float *ld, *rd, *lo, *ro;
        double ed, eo, el = 0;
        if (L->outputs != R->outputs || L->batch != R->batch) {
            TR_CHECK(sec, 0, "%s %s: layer %d holds %d outputs, the reference %d", label, h->what, h->mloss[j], L->outputs, R->outputs);
            continue;
        }
        ld = tr_arr(m, L, 1);
        rd = tr_arr(r, R, 1);
        lo = tr_arr(m, L, 0);
        ro = tr_arr(r, R, 0);
        ed = h_rel(ld, rd, n);
        eo = h_rel(lo, ro, n);
        TR_CHECK(sec, tr_cost_close(*L->cost, *R->cost, tol), "%s %s: cost %.9g, the reference %.9g", label, h->what, (double)*L->cost, (double)*R->cost);
        TR_CHECK(sec, ed <= tol, "%s %s: delta differs from the reference by %.3e (tolerance %.0e)", label, h->what, ed, tol);
        TR_CHECK(sec, eo <= tol, "%s %s: output differs from the reference by %.3e (tolerance %.0e)", label, h->what, eo, tol);
        TR_CHECK(sec, h_maxabs(ld, n) > 1e-6, "%s %s: the delta is zero, nothing was compared", label, h->what);
        if (L->loss && R->loss) {
            float *ll = tr_arr(m, L, 2), *rl = tr_arr(r, R, 2);
            el = h_rel(ll, rl, (size_t)L->inputs * L->batch);
            TR_CHECK(sec, el <= tol, "%s %s: loss differs from the reference by %.3e (tolerance %.0e)", label, h->what, el, tol);
            free(ll);
            free(rl);
        }
        printf("  %-8s %-22s layer %2d: cost %-12.6g max|delta| %-9.3g rel err delta %.1e output %.1e loss %.1e\n", label, h->what, h->mloss[j], (double)*L->cost,
               h_maxabs(ld, n), ed, eo, el);
        free(ld);
        free(rd);
        free(lo);
        free(ro);
    }
}

// ---------------------------------------------------------------- trunk
// Backward through the multi-head net and through each reference. The trunk (layer
// 0) of the multi-head net receives the gradients of all heads: its delta must be
// the sum of the references'. A linear trunk keeps the delta as it was summed.
// [region] adds nothing on the CPU (backward_region_layer is empty), so its
// reference is left out there.
static void tr_backward(network *net, float *zeros, size_t nin)
{
#ifdef GPU
    if (net->gpu_index >= 0) {
        net->delta_gpu = cuda_make_array(zeros, nin);
        backward_network(net);
        cuda_free(net->delta_gpu);
        net->delta_gpu = 0;
        return;
    }
#endif
    net->delta = calloc(nin, sizeof(float));
    (void)zeros;
    backward_network(net);
    free(net->delta);
    net->delta = 0;
}

static void tr_trunk(network *m, network **r, const tr_head *h, int nheads, int sec, const char *label)
{
    size_t nin = (size_t)m->inputs * m->batch, nt = (size_t)m->layers[0].outputs * m->batch, i;
    float *zeros = calloc(nin, sizeof(float)), *sum = calloc(nt, sizeof(float)), *md;
    int k, used = 0;
    double worst = 0;
    tr_mute();
    tr_backward(m, zeros, nin);
    for (k = 0; k < nheads; ++k) tr_backward(r[k], zeros, nin);
    tr_unmute();
    for (k = 0; k < nheads; ++k) {
        float *rd;
        if (h[k].kind == K_REGION && m->gpu_index < 0) {
            printf("  %-8s %-22s trunk: left out on the CPU (backward_region_layer is empty)\n", label, h[k].what);
            continue;
        }
        rd = tr_arr(r[k], &r[k]->layers[0], 1);
        for (i = 0; i < nt; ++i) sum[i] += rd[i];
        free(rd);
        ++used;
    }
    md = tr_arr(m, &m->layers[0], 1);
    for (i = 0; i < nt; ++i) {
        double d = fabs((double)md[i] - (double)sum[i]) / fmax(1.0, fabs((double)sum[i]));
        if (!h_finite(md[i]) || !h_finite(sum[i])) d = 1e30;
        if (d > worst) worst = d;
    }
    TR_CHECK(sec, worst <= 1e-5, "%s: the trunk delta differs from the sum of %d references by %.3e (tolerance 1e-5 max(1, |ref|))", label, used, worst);
    TR_CHECK(sec, h_maxabs(sum, nt) > 1e-4, "%s: the summed trunk delta is zero, nothing was compared", label);
    printf("  %-8s trunk delta of %d heads: max|sum| %.3g, worst scaled difference %.1e\n", label, used, h_maxabs(sum, nt), worst);
    free(md);
    free(zeros);
    free(sum);
}

// ---------------------------------------------------------------- one net, one flavour
static int tr_sec_of(const tr_head *h, int gpu)
{
    if (gpu) return S_GPU;
    return h->kind >= K_YOLO ? S_HOST : S_FLAT;
}

// The premise of the K_REGHIT rows, read from the reference net of one head (it holds no code of
// the change): the objectness delta is exactly 0 at the in-grid neighbours of every matched cell
// (the no-object loop ignored them) and not 0 at the matched cell itself. Without it a wrong
// read in that loop could not change anything.
static void tr_check_reghit(network *r, const tr_head *h, int sec, const char *label)
{
    layer *R = &r->layers[h->rloss[0]];
    float *d;
    int which = h->off != 0, b, t, q, ignored = 0, expect = 0, matched = 0;
    if (r->batch != 2 || R->outputs != TR_HIT_W * TR_HIT_W * 9) {
        TR_CHECK(sec, 0, "%s %s: the reference net is not the 8 x 8, batch 2 net of the hand numbers", label, h->what);
        return;
    }
    d = tr_arr(r, R, 1);
    for (b = 0; b < r->batch; ++b) {
        for (t = 0; t < 2; ++t) {
            int ci = tr_hit_cell[which][b][t][0], cj = tr_hit_cell[which][b][t][1];
            for (q = 0; q < 5; ++q) {
                int i = ci + (q == 1) - (q == 2), j = cj + (q == 3) - (q == 4);
                float v;
                if (i < 0 || i >= TR_HIT_W || j < 0 || j >= TR_HIT_W) continue;
                v = d[(size_t)b * R->outputs + 6 * TR_HIT_W * TR_HIT_W + j * TR_HIT_W + i];   // objectness entry 6 of coords 6
                if (q == 0) matched += v != 0;
                else {
                    ++expect;
                    ignored += v == 0;
                }
            }
        }
    }
    TR_CHECK(sec, ignored == expect, "%s %s: %d of %d neighbours of a matched cell have an objectness delta of 0 in the reference", label, h->what, ignored, expect);
    TR_CHECK(sec, matched == 4, "%s %s: %d of 4 matched cells have an object delta in the reference", label, h->what, matched);
    free(d);
}

static void tr_case(const tr_net *N, int gpu)
{
    tr_state s;
    char label[32];
    int k, fed;
    snprintf(label, sizeof label, "%s/%s", N->name, gpu ? "gpu" : "cpu");
    if (!tr_open(&s, N, gpu)) {
        TR_CHECK(gpu ? S_GPU : S_FLAT, 0, "%s: the reference nets do not match the multi-head net (convolution sizes)", label);
        tr_close_state(&s);
        return;
    }
    fed = tr_feed(s.m, s.r, N->h, N->nheads, N->truths, 7);
    TR_CHECK(gpu ? S_GPU : S_FLAT, fed, "%s: the nets do not hold the floats the hand numbers say (truths, inputs)", label);
    if (fed) {
        int zero_weights = 0;
        tr_forward(s.m, s.r, N->nheads);
        for (k = 0; k < N->nheads; ++k) {
            if (N->h[k].kind == K_REGHIT) {
                zero_weights = 1;
                tr_check_reghit(s.r[k], &N->h[k], gpu ? S_GPU : S_HOST, label);
            }
            tr_cmp_head(s.m, s.r[k], &N->h[k], tr_sec_of(&N->h[k], gpu), label, 1e-6);
        }
        // zero weights in the heads' convolutions: no gradient reaches the trunk, nothing to compare
        if (!zero_weights) tr_trunk(s.m, s.r, N->h, N->nheads, gpu ? S_GPU : S_TRUNK, label);
    }
    tr_close_state(&s);
}

// ---------------------------------------------------------------- layout
typedef struct {
    int layer, block, offset, stride;
} tr_lay;

typedef struct {
    const char *cfg;
    int truths, blocks, gather_n;
    int nlay;
    tr_lay lay[5];
} tr_layout;

// Every number is the sum of block sizes written out here: [softmax] 32,
// [logistic] 16, [cost] 48 (the conv in front has 3 * 16 outputs), [yolo] 450,
// [region] 30 * 7 = 210, [detection] 16 * 7 = 112, [iseg] 90 * 17 = 1530. The
// scratch holds batch (2) * inputs of the biggest flat head that has to gather.
static const tr_layout tr_layouts[] = {
    {"tests/cfg/truth_host.cfg", 2334, 5, 64, 5, {{3, 0, 0, 2334}, {6, 1, 32, 2334}, {9, 2, 482, 2334}, {12, 3, 692, 2334}, {15, 4, 804, 2334}}},
    {"tests/cfg/truth_mixed.cfg", 530, 3, 96, 3, {{3, 2, 482, 530}, {6, 0, 0, 530}, {9, 1, 32, 530}}},
    {"tests/cfg/truth_flat_a.cfg", 96, 3, 96, 3, {{3, 2, 48, 96}, {6, 0, 0, 96}, {9, 1, 32, 96}}},
    {"tests/cfg/truth_flat_b.cfg", 48, 2, 64, 3, {{3, 0, 0, 48}, {6, 5, 16, 48}, {7, 5, 16, 48}}},
    {"tests/cfg/truth_iseg_yolo2.cfg", 1980, 2, 0, 3, {{3, 0, 0, 1980}, {6, 1, 1530, 1980}, {9, 1, 1530, 1980}}},
    {"tests/cfg/truth_regionign.cfg", 420, 2, 0, 2, {{3, 0, 0, 420}, {6, 1, 210, 420}}},
    {"tests/cfg/truth_smooth.cfg", 80, 2, 96, 2, {{3, 0, 0, 80}, {6, 1, 32, 80}}},
    {"tests/cfg/truth_predict.cfg", 482, 2, 64, 2, {{3, 0, 0, 482}, {6, 1, 32, 482}}},
    {"tests/cfg/truth_resize.cfg", 546, 2, 192, 2, {{2, 0, 0, 546}, {5, 1, 96, 546}}},
    // one block: the offset is 0 and the stride the size of the layer, whatever the block number
    {"tests/cfg/truth_one_yolo.cfg", 450, 1, 0, 2, {{3, 0, 0, 450}, {6, 0, 0, 450}}},
    {"tests/cfg/truth_one_softcost.cfg", 32, 1, 0, 2, {{3, 7, 0, 32}, {4, 7, 0, 32}}},
    {"tests/cfg/truth_ref_softmax.cfg", 32, 1, 0, 1, {{3, 0, 0, 32}}},
    {"tests/cfg/truth_ref_logistic.cfg", 16, 1, 0, 1, {{3, 0, 0, 16}}},
    {"tests/cfg/truth_ref_cost_sse.cfg", 48, 1, 0, 1, {{3, 0, 0, 48}}},
    {"tests/cfg/truth_ref_cost_smooth.cfg", 48, 1, 0, 1, {{3, 0, 0, 48}}},
    {"tests/cfg/truth_ref_softcost_l1.cfg", 32, 1, 0, 2, {{3, 0, 0, 32}, {4, 0, 0, 32}}},
    {"tests/cfg/truth_ref_yolo.cfg", 450, 1, 0, 1, {{3, 0, 0, 450}}},
    {"tests/cfg/truth_ref_region.cfg", 210, 1, 0, 1, {{3, 0, 0, 210}}},
    {"tests/cfg/truth_ref_regionign.cfg", 210, 1, 0, 1, {{3, 0, 0, 210}}},
    {"tests/cfg/truth_ref_detection.cfg", 112, 1, 0, 1, {{3, 0, 0, 112}}},
    {"tests/cfg/truth_ref_iseg.cfg", 1530, 1, 0, 1, {{3, 0, 0, 1530}}},
    {"tests/cfg/truth_ref_costroute.cfg", 96, 1, 0, 1, {{2, 0, 0, 96}}},
};
#define TR_NLAYOUTS ((int)(sizeof tr_layouts / sizeof tr_layouts[0]))

// Layers that read truth; [softmax] with noloss=1 does not.
static int tr_reads_truth(const layer *l)
{
    switch (l->type) {
    case YOLO: case REGION: case DETECTION: case DETECT: case ISEG: case LOGXENT: case COST: case XENT: return 1;
    case PROTO: return 1;
    case SOFTMAX: return !l->noloss;
    default: return 0;
    }
}

// net against hand numbers; `what` names the net in messages
static void tr_layout_net(network *net, const tr_layout *L, const char *what, int sec)
{
    int i, k;
    TR_CHECK(sec, net->truths == L->truths, "%s: truths %d, expected %d", what, net->truths, L->truths);
    TR_CHECK(sec, net->truth_blocks == L->blocks, "%s: truth_blocks %d, expected %d", what, net->truth_blocks, L->blocks);
    TR_CHECK(sec, net->truth_gather_n == L->gather_n, "%s: truth_gather_n %d, expected %d", what, net->truth_gather_n, L->gather_n);
    TR_CHECK(sec, (net->truth_gather != 0) == (L->gather_n > 0), "%s: the scratch is %s with truth_gather_n %d", what, net->truth_gather ? "set" : "null", net->truth_gather_n);
#ifdef GPU
    TR_CHECK(sec, (net->truth_gather_gpu != 0) == (L->gather_n > 0 && net->gpu_index >= 0), "%s: the device scratch is %s", what, net->truth_gather_gpu ? "set" : "null");
#endif
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        const tr_lay *e = 0;
        for (k = 0; k < L->nlay; ++k) {
            if (L->lay[k].layer == i) e = &L->lay[k];
        }
        if (e) {
            TR_CHECK(sec, l->truth_block == e->block, "%s layer %d: truth_block %d, expected %d", what, i, l->truth_block, e->block);
            TR_CHECK(sec, l->truth_offset == e->offset, "%s layer %d: truth_offset %d, expected %d", what, i, l->truth_offset, e->offset);
            TR_CHECK(sec, l->truth_stride == e->stride, "%s layer %d: truth_stride %d, expected %d", what, i, l->truth_stride, e->stride);
        } else {
            TR_CHECK(sec, l->truth_offset == 0 && l->truth_stride == 0, "%s layer %d reads no truth: offset %d, stride %d, expected 0, 0", what, i, l->truth_offset, l->truth_stride);
        }
    }
}

// The layout of the fresh parse at the same size and the layout of the resized net:
// every field equal.
static void tr_layout_same(network *a, network *b, const char *what, int sec)
{
    int i, same = a->n == b->n && a->truths == b->truths && a->truth_blocks == b->truth_blocks && a->truth_gather_n == b->truth_gather_n;
    for (i = 0; same && i < a->n; ++i) {
        same = a->layers[i].truth_block == b->layers[i].truth_block && a->layers[i].truth_offset == b->layers[i].truth_offset &&
               a->layers[i].truth_stride == b->layers[i].truth_stride;
    }
    TR_CHECK(sec, same, "%s: the layout differs from the one of a fresh parse at that size", what);
}

static int tr_cfg_one_block(const char *path)
{
    network *net = tr_parse(path, -1);
    int i, consumers = 0, truth1 = 0, ok = 1, want;
    char why[160] = "";
    layer out;
    for (i = 0; i < net->n; ++i) truth1 |= net->layers[i].truth != 0;
    if (truth1) {
        free_network(net);
        return -1;
    }
    for (i = 0; i < net->n && ok; ++i) {
        const layer *l = &net->layers[i];
        int s = l->truths ? l->truths : l->inputs;
        if (tr_reads_truth(l)) {
            ++consumers;
            if (l->truth_offset != 0 || l->truth_stride != s) {
                ok = 0;
                snprintf(why, sizeof why, "layer %d: offset %d, stride %d, expected 0, %d", i, l->truth_offset, l->truth_stride, s);
            }
        } else if (l->truth_offset != 0 || l->truth_stride != 0) {
            ok = 0;
            snprintf(why, sizeof why, "layer %d reads no truth: offset %d, stride %d", i, l->truth_offset, l->truth_stride);
        }
    }
    out = get_network_output_layer(net);
    want = net->layers[net->n - 1].truths ? net->layers[net->n - 1].truths : out.outputs;
    if (ok && net->truths != want) {
        ok = 0;
        snprintf(why, sizeof why, "truths %d, as before %d", net->truths, want);
    }
    if (ok && net->truth_blocks != (consumers ? 1 : 0)) {
        ok = 0;
        snprintf(why, sizeof why, "truth_blocks %d, expected %d", net->truth_blocks, consumers ? 1 : 0);
    }
    if (ok && (net->truth_gather_n != 0 || net->truth_gather != 0)) {
        ok = 0;
        snprintf(why, sizeof why, "a scratch of %d floats in a one-block net", net->truth_gather_n);
    }
    if (!ok) printf("  FAIL layout: %s: %s\n", path, why);
    free_network(net);
    return ok;
}

// Layers built outside the parser (no layout_truth): they read their own row, as at the baseline
// (stride = truths, offset 0), so a hand-built [yolo] at batch 2 does not read b * 0.
static void tr_constructed(void)
{
    int mask[2] = {0, 1};
    layer l[4];
    static const char *name[4] = {"[yolo]", "[region]", "[detection]", "[iseg]"};
    static const int truths[4] = {450, 210, 112, 1530};   // 90 * 5, 30 * 7, 16 * 7, 90 * 17
    int k;
    l[0] = make_yolo_layer(2, 4, 4, 2, 2, mask, 2);
    l[1] = make_region_layer(2, 4, 4, 2, 2, 6);
    l[2] = make_detection_layer(2, 192, 2, 4, 2, 4, 1);
    l[3] = make_iseg_layer(2, 4, 4, 2, 3);
    printf("layout: layers built by hand read their own row\n");
    for (k = 0; k < 4; ++k) {
        TR_CHECK(S_LAYOUT, l[k].truths == truths[k], "%s built by hand: truths %d, expected %d", name[k], l[k].truths, truths[k]);
        TR_CHECK(S_LAYOUT, l[k].truth_stride == truths[k], "%s built by hand: truth_stride %d, expected %d", name[k], l[k].truth_stride, truths[k]);
        TR_CHECK(S_LAYOUT, l[k].truth_offset == 0, "%s built by hand: truth_offset %d, expected 0", name[k], l[k].truth_offset);
        free_layer(l[k]);
    }
}

static void tr_section_layout(void)
{
    int i, one = 0, skipped = 0;
    glob_t g;
    static const char *pat[2] = {"cfg/*.cfg", "tests/cfg/*.cfg"};
    int p;
    printf("layout: hand numbers\n");
    for (i = 0; i < TR_NLAYOUTS; ++i) {
        network *net = tr_parse(tr_layouts[i].cfg, -1);
        int before = tr_fails[S_LAYOUT];
        tr_layout_net(net, &tr_layouts[i], tr_layouts[i].cfg + 10, S_LAYOUT);
        printf("  %-34s truths %4d, %d blocks, scratch %3d floats, %d heads %s\n", tr_layouts[i].cfg + 10, net->truths, net->truth_blocks, net->truth_gather_n,
               tr_layouts[i].nlay, tr_fails[S_LAYOUT] == before ? "ok" : "FAIL");
        free_network(net);
    }
    printf("layout: one block, as before, for every cfg of cfg/ and tests/cfg/ (truth_*.cfg have their own numbers above)\n");
    for (p = 0; p < 2; ++p) {
        size_t q;
        if (glob(pat[p], 0, 0, &g) != 0) {
            TR_CHECK(S_LAYOUT, 0, "no %s", pat[p]);
            continue;
        }
        for (q = 0; q < g.gl_pathc; ++q) {
            const char *base = strrchr(g.gl_pathv[q], '/');
            int r;
            if (base && (!strncmp(base + 1, "truth_", 6) || !strncmp(base + 1, "ayolo-", 6))) continue;
            r = tr_cfg_one_block(g.gl_pathv[q]);
            if (r < 0) {
                ++skipped;
                continue;
            }
            tr_note(S_LAYOUT, r);
            one += r;
        }
        globfree(&g);
    }
    printf("  %d cfgs have the one-block layout of old (%d with a truth=1 layer left out)\n", one, skipped);
    tr_constructed();
}

// ---------------------------------------------------------------- flat: CPU against GPU
#ifdef GPU
static void tr_cpu_vs_gpu(const tr_net *N)
{
    tr_state s;
    int k, j, fed;
    if (!tr_open(&s, N, 1)) {
        TR_CHECK(S_GPU, 0, "%s: the reference nets do not match the multi-head net", N->name);
        tr_close_state(&s);
        return;
    }
    fed = tr_feed(s.mc, s.r, N->h, N->nheads, N->truths, 9);
    TR_CHECK(S_GPU, fed, "%s: the nets do not hold the floats the hand numbers say", N->name);
    if (fed) {
        memcpy(s.m->input, s.mc->input, (size_t)s.mc->inputs * s.mc->batch * sizeof(float));
        memcpy(s.m->truth, s.mc->truth, (size_t)N->truths * s.mc->batch * sizeof(float));
        s.m->train = 1;
        tr_mute();
        forward_network(s.mc);
        forward_network(s.m);
        tr_unmute();
        for (k = 0; k < N->nheads; ++k) {
            for (j = 0; j < N->h[k].nloss; ++j) {
                layer *c = &s.mc->layers[N->h[k].mloss[j]], *g = &s.m->layers[N->h[k].mloss[j]];
                size_t n = (size_t)c->outputs * c->batch;
                float *cd = tr_arr(s.mc, c, 1), *gd = tr_arr(s.m, g, 1), *co = tr_arr(s.mc, c, 0), *go = tr_arr(s.m, g, 0);
                double ed = h_rel(gd, cd, n), eo = h_rel(go, co, n);
                TR_CHECK(S_GPU, tr_cost_close(*g->cost, *c->cost, H_PARITY_TOL), "%s %s: cost cpu %.9g gpu %.9g", N->name, N->h[k].what, (double)*c->cost, (double)*g->cost);
                TR_CHECK(S_GPU, ed <= H_PARITY_TOL, "%s %s: delta, CPU against GPU: %.3e (tolerance %.0e)", N->name, N->h[k].what, ed, H_PARITY_TOL);
                TR_CHECK(S_GPU, eo <= H_PARITY_TOL, "%s %s: output, CPU against GPU: %.3e (tolerance %.0e)", N->name, N->h[k].what, eo, H_PARITY_TOL);
                TR_CHECK(S_GPU, h_maxabs(cd, n) > 1e-6, "%s %s: the CPU delta is zero", N->name, N->h[k].what);
                printf("  %-8s %-22s layer %2d: CPU against GPU, delta %.1e output %.1e cost %.6g\n", N->name, N->h[k].what, N->h[k].mloss[j], ed, eo, (double)*c->cost);
                free(cd);
                free(gd);
                free(co);
                free(go);
            }
        }
    }
    tr_close_state(&s);
}

// [cost] smooth scales the truth it is given, in place, over batch * inputs floats.
// The GPU net has to scale its own copy: net->truth_gpu keeps the neighbours' blocks.
// Two forwards, as the scratch is gathered afresh each time.
static void tr_smooth_case(void)
{
    const tr_net *N = &tr_smooth;
    tr_state s;
    int pass, k;
    size_t nt;
    if (!tr_open(&s, N, 1)) {
        TR_CHECK(S_GPU, 0, "smooth: the reference nets do not match the multi-head net");
        tr_close_state(&s);
        return;
    }
    nt = (size_t)N->truths * s.m->batch;
    if (!tr_feed(s.m, s.r, N->h, N->nheads, N->truths, 11)) {
        TR_CHECK(S_GPU, 0, "smooth: the nets do not hold the floats the hand numbers say");
        tr_close_state(&s);
        return;
    }
    for (pass = 0; pass < 2; ++pass) {
        float *tg = malloc(nt * sizeof(float)), *rg = malloc((size_t)s.r[1]->truths * s.r[1]->batch * sizeof(float));
        char label[32];
        snprintf(label, sizeof label, "smooth/%d", pass + 1);
        tr_forward(s.m, s.r, N->nheads);
        for (k = 0; k < N->nheads; ++k) tr_cmp_head(s.m, s.r[k], &N->h[k], S_GPU, label, 1e-6);
        cuda_pull_array(s.m->truth_gpu, tg, nt);
        TR_CHECK(S_GPU, memcmp(tg, s.m->truth, nt * sizeof(float)) == 0, "smooth forward %d: net->truth_gpu of the multi-head net was changed", pass + 1);
        // the reference smooths its own truth_gpu in place: if it did not, nothing was compared
        cuda_pull_array(s.r[1]->truth_gpu, rg, (size_t)s.r[1]->truths * s.r[1]->batch);
        TR_CHECK(S_GPU, memcmp(rg, s.r[1]->truth, (size_t)s.r[1]->truths * s.r[1]->batch * sizeof(float)) != 0, "smooth forward %d: the reference did not smooth its truth", pass + 1);
        free(tg);
        free(rg);
    }
    tr_close_state(&s);
}
#endif

// ---------------------------------------------------------------- resize
// [yolo] (block 1, 450 floats) and [cost] (block 0, 6 * w * h floats behind a
// [route]) at 4, then larger (6), then smaller (3). Hand numbers per size: the
// [cost] holds 6 * s * s floats, the [yolo] starts behind it, the scratch is two
// samples of the [cost]. After each resize the layout equals a fresh parse of the
// cfg at that size, and a forward pass equals the references' at that size.

// The reference net `base` at `size`, with the trunk (and the head convolution
// head_conv of wsrc, if >= 0) of wsrc; on the GPU a twin that reads the weights.
static network *tr_ref_at(const char *base, int size, int gpu, network *wsrc, int head_conv)
{
    char cfg[64];
    network *r;
    snprintf(cfg, sizeof cfg, "obj/truthref.ref%d.cfg", size);
    tr_cfg_size(base, cfg, size);
    r = tr_parse(cfg, -1);
    tr_copy_conv(r, 0, wsrc, 0);
    if (head_conv >= 0) tr_copy_conv(r, TR_RCONV, wsrc, head_conv);
#ifdef GPU
    if (gpu) {
        char w[64];
        snprintf(w, sizeof w, "obj/truthref.ref%d.w", size);
        h_save(r, w);
        free_network(r);
        r = tr_parse(cfg, 0);
        h_load_weights(r, w);
        remove(w);
    }
#else
    (void)gpu;
#endif
    remove(cfg);
    return r;
}

static void tr_resize_stage(network *m, int gpu, int size, network *mc, const char *label)
{
    int cn = 6 * size * size, rows = cn + 450, i;
    char rs[64], lab[48];
    network *fresh, *r[2];
    tr_layout L = {"resize", rows, 2, 2 * cn, 2, {{2, 0, 0, rows}, {5, 1, cn, rows}}};
    tr_head h[2] = {{K_COST, 0, -1, 1, {2}, {2}, 0, cn, "[cost]"}, {K_YOLO, 0, 4, 1, {5}, {3}, cn, 450, "[yolo]"}};
    int before = tr_fails[S_RESIZE];
    snprintf(lab, sizeof lab, "%s %dx%d", label, size, size);
    snprintf(rs, sizeof rs, "obj/truthref.rs%d.cfg", size);
    tr_layout_net(m, &L, lab, S_RESIZE);
    tr_cfg_size("tests/cfg/truth_resize.cfg", rs, size);
    fresh = tr_parse(rs, -1);
    tr_layout_same(m, fresh, lab, S_RESIZE);
    free_network(fresh);
    remove(rs);
    if (tr_fails[S_RESIZE] != before) {
        printf("  %-14s layout FAIL, forward skipped\n", lab);
        return;
    }
    r[0] = tr_ref_at("tests/cfg/truth_ref_costroute.cfg", size, gpu, mc, -1);
    r[1] = tr_ref_at("tests/cfg/truth_ref_yolo.cfg", size, gpu, mc, 4);
    if (tr_feed(m, r, h, 2, rows, 13 + (uint32_t)size)) {
        tr_forward(m, r, 2);
        for (i = 0; i < 2; ++i) tr_cmp_head(m, r[i], &h[i], S_RESIZE, lab, 1e-6);
    } else {
        TR_CHECK(S_RESIZE, 0, "%s: the nets do not hold the floats the hand numbers say", lab);
    }
    free_network(r[0]);
    free_network(r[1]);
}

static void tr_resize(int gpu)
{
    static const int sizes[3] = {4, 6, 3};
    network *mc = tr_parse("tests/cfg/truth_resize.cfg", -1), *m = mc;
    int i;
    const char *label = gpu ? "gpu" : "cpu";
    tr_fill_net(mc, 40);
#ifdef GPU
    if (gpu) {
        h_save(mc, "obj/truthref.rm.w");
        m = tr_parse("tests/cfg/truth_resize.cfg", 0);
        h_load_weights(m, "obj/truthref.rm.w");
        remove("obj/truthref.rm.w");
    }
#endif
    for (i = 0; i < 3; ++i) {
        if (i > 0) {
            tr_mute();
            resize_network(m, sizes[i], sizes[i]);
            tr_unmute();
            gpu_index = gpu ? 0 : -1;
        }
        tr_resize_stage(m, gpu, sizes[i], mc, label);
    }
    if (m != mc) free_network(m);
    free_network(mc);
}

// ---------------------------------------------------------------- children
// Aborts run in children forked first. Each child writes "ok ..." or "FAIL ..."
// lines for its checks, or aborts; the parent adds the text it printed.
typedef struct {
    const char *name;
    int (*fn)(void);
    int sec;
    int expect_abort;
    const char *msg;   // what a refusal must say
    int status;
    char out[32768];
    size_t len;
} tr_child;

#define TR_NETSEC "[net]\nbatch=2\nheight=4\nwidth=4\nchannels=3\n"
#define TR_TRUNK "[convolutional]\nfilters=6\nsize=3\nstride=1\npad=1\nactivation=linear\n"
#define TR_CONV(k) "[route]\nlayers=0\n[convolutional]\nfilters=" #k "\nsize=1\nstride=1\nactivation=linear\n"

#define TR_NOLOSS "obj/truthref.noloss.cfg"
#define TR_UNEQ0 "obj/truthref.unequal0.cfg"
#define TR_UNEQ1 "obj/truthref.unequal1.cfg"
#define TR_POS1 "obj/truthref.noloss_free.cfg"
#define TR_POS2 "obj/truthref.truth1.cfg"

static void tr_write_cfgs(void)
{
    tr_write(TR_NOLOSS, TR_NETSEC TR_TRUNK TR_CONV(2) "[softmax]\nnoloss=1\ntruth_block=1\n");
    tr_write(TR_UNEQ0, TR_NETSEC TR_TRUNK TR_CONV(2) "[softmax]\n" TR_CONV(1) "[logistic]\n");
    tr_write(TR_UNEQ1, TR_NETSEC TR_TRUNK TR_CONV(14) "[yolo]\nclasses=2\nnum=2\ntruth_block=1\n" TR_CONV(2) "[softmax]\ntruth_block=1\n");
    // a [softmax] with noloss=1 and no key reads no truth: its 32 floats do not count
    tr_write(TR_POS1, TR_NETSEC TR_TRUNK TR_CONV(2) "[softmax]\nnoloss=1\n" TR_CONV(1) "[logistic]\n");
    // sizes 32 and 16 in a net with a truth=1 layer: today's layout, unchecked
    tr_write(TR_POS2, TR_NETSEC TR_TRUNK TR_CONV(2) "[softmax]\n" TR_CONV(1) "truth=1\n[logistic]\n");
}

static data tr_data(network *net, int cols, int rows)
{
    data d;
    int r, c;
    memset(&d, 0, sizeof d);
    d.X = make_matrix(rows, net->inputs);
    d.y = make_matrix(rows, cols);
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < net->inputs; ++c) d.X.vals[r][c] = tr_u(5, (uint32_t)(r * 4099 + c)) - 0.5f;
        for (c = 0; c < cols; ++c) d.y.vals[r][c] = 0.25f * (float)(r + 1) + 0.001f * (float)c;
    }
    return d;
}

// The refusal is what the child prints: its parse is not muted.
static int ch_parse(const char *cfg)
{
    gpu_index = -1;
    parse_network_cfg((char *)cfg);
    return 0;
}

static int ch_noloss(void) { return ch_parse(TR_NOLOSS); }
static int ch_unequal0(void) { return ch_parse(TR_UNEQ0); }
static int ch_unequal1(void) { return ch_parse(TR_UNEQ1); }

static int ch_train_short(void)
{
    network *net = tr_parse("tests/cfg/truth_flat_a.cfg", -1);
    data d = tr_data(net, net->truths - 1, 2);
    train_network(net, d);
    return 0;
}

static int ch_train_long(void)
{
    network *net = tr_parse("tests/cfg/truth_flat_a.cfg", -1);
    data d = tr_data(net, net->truths + 1, 2);
    train_network(net, d);
    return 0;
}

static int ch_sgd(void)
{
    network *net = tr_parse("tests/cfg/truth_flat_a.cfg", -1);
    data d = tr_data(net, net->truths - 1, 2);
    train_network_sgd(net, d, 1);
    return 0;
}

// One block: a row of another width is the caller's business, as before.
static int ch_single(void)
{
    network *net = tr_parse("tests/cfg/truth_ref_yolo.cfg", -1);
    data d;
    float e;
    tr_fill_net(net, 3);
    d = tr_data(net, 10, 2);
    e = train_network(net, d);
    printf("ok one block (truths %d), d.y.cols 10: train_network ran, error %g\n", net->truths, (double)e);
    return 0;
}

// network_predict has no truth: a flat head that gathers must not read it.
static int ch_predict(void)
{
    network *net = tr_parse("tests/cfg/truth_predict.cfg", -1);
    size_t nin = (size_t)net->inputs * net->batch, ns, ny, i;
    float *in = malloc(nin * sizeof(float)), *out, *ys, *ss;
    layer *ls = &net->layers[3], *ly = &net->layers[6];
    int b, same;
    tr_fill_net(net, 50);
    h_fill(in, nin, 77, 1.0f);
    for (b = 0; b < net->batch; ++b) {
        tr_row(K_SOFT, net->truth + (size_t)b * 482, 32, 900 + (uint32_t)b);
        tr_row(K_YOLO, net->truth + (size_t)b * 482 + 32, 450, 910 + (uint32_t)b);
    }
    ns = (size_t)ls->outputs * ls->batch;
    ny = (size_t)ly->outputs * ly->batch;
    tr_mute();
    out = network_predict(net, in);
    tr_unmute();
    ys = malloc(ny * sizeof(float));
    ss = malloc(ns * sizeof(float));
    memcpy(ys, out, ny * sizeof(float));
    memcpy(ss, ls->output, ns * sizeof(float));
    // the same input through a train = 0 forward with the truth in place
    memcpy(net->input, in, nin * sizeof(float));
    net->train = 0;
    tr_mute();
    forward_network(net);
    tr_unmute();
    same = memcmp(ys, ly->output, ny * sizeof(float)) == 0;
    printf("%s network_predict: the [yolo] output of %zu floats equals a train = 0 forward\n", same ? "ok" : "FAIL", ny);
    same = memcmp(ss, ls->output, ns * sizeof(float)) == 0;
    printf("%s network_predict: the [softmax] output of %zu floats equals a train = 0 forward\n", same ? "ok" : "FAIL", ns);
    same = 0;
    for (i = 0; i < ny; ++i) same |= ys[i] != 0;
    printf("%s network_predict: the output is not all zero\n", same ? "ok" : "FAIL");
    return 0;
}

static tr_child tr_children[] = {
    {"[softmax] noloss=1 with truth_block", ch_noloss, S_REFUSED, 1, "[softmax]: reads no truth, truth_block not allowed"},
    {"two layers of block 0, sizes 32 and 16", ch_unequal0, S_REFUSED, 1, "truth_block 0: layers differ in size"},
    {"[yolo] and [softmax] of block 1", ch_unequal1, S_REFUSED, 1, "truth_block 1: layers differ in size"},
    {"train_network, d.y.cols = truths - 1", ch_train_short, S_TRAIN, 1, "d.y.cols"},
    {"train_network, d.y.cols = truths + 1", ch_train_long, S_TRAIN, 1, "d.y.cols"},
    {"train_network_sgd, d.y.cols = truths - 1", ch_sgd, S_TRAIN, 1, "d.y.cols"},
    {"one block, d.y.cols = 10 < truths", ch_single, S_TRAIN, 0, 0},
    {"network_predict, two blocks", ch_predict, S_PREDICT, 0, 0},
};
#define TR_NCHILDREN ((int)(sizeof tr_children / sizeof tr_children[0]))

static void tr_spawn(tr_child *c)
{
    int fd[2];
    pid_t pid;
    ssize_t got;
    char drain[4096];
    c->len = 0;
    c->out[0] = 0;
    c->status = -1;
    fflush(stdout);
    fflush(stderr);
    if (pipe(fd) != 0) return;
    pid = fork();
    if (pid < 0) {
        close(fd[0]);
        close(fd[1]);
        return;
    }
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        int rc;
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        dup2(fd[1], 1);
        dup2(fd[1], 2);
        close(fd[1]);
        gpu_index = -1;
        rc = c->fn();
        fflush(stdout);
        fflush(stderr);
        _exit(rc);
    }
    close(fd[1]);
    while (c->len < sizeof c->out - 1 && (got = read(fd[0], c->out + c->len, sizeof c->out - 1 - c->len)) > 0) c->len += (size_t)got;
    while (read(fd[0], drain, sizeof drain) > 0) {}
    close(fd[0]);
    c->out[c->len] = 0;
    waitpid(pid, &c->status, 0);
}

static void tr_report_child(const tr_child *c)
{
    int aborted = WIFSIGNALED(c->status) ? WTERMSIG(c->status) == SIGABRT : (WIFEXITED(c->status) && WEXITSTATUS(c->status) != 0);
    int sec = c->sec;
    const char *p;
    if (c->expect_abort) {
        if (!aborted) {
            TR_CHECK(sec, 0, "%s: not refused (%s %d)", c->name, WIFSIGNALED(c->status) ? "signal" : "exit", WIFSIGNALED(c->status) ? WTERMSIG(c->status) : WEXITSTATUS(c->status));
        } else if (!strstr(c->out, c->msg)) {
            TR_CHECK(sec, 0, "%s: refused, but the message does not contain \"%s\"", c->name, c->msg);
        } else {
            tr_note(sec, 1);
            printf("  %-42s refused: \"%s\"\n", c->name, c->msg);
        }
        return;
    }
    if (!(WIFEXITED(c->status) && WEXITSTATUS(c->status) == 0)) {
        TR_CHECK(sec, 0, "%s: the child %s %d", c->name, WIFSIGNALED(c->status) ? "died of signal" : "exited with", WIFSIGNALED(c->status) ? WTERMSIG(c->status) : WEXITSTATUS(c->status));
        return;
    }
    for (p = c->out; *p;) {
        const char *e = strchr(p, '\n');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        if (!strncmp(p, "ok ", 3)) {
            tr_note(sec, 1);
            printf("  %.*s\n", (int)n - 3, p + 3);
        } else if (!strncmp(p, "FAIL ", 5)) {
            tr_note(sec, 0);
            printf("  FAIL %s: %.*s\n", tr_secname[sec], (int)n - 5, p + 5);
        }
        p += n + (e ? 1 : 0);
    }
}

// ---------------------------------------------------------------- in-process refused / train
static void tr_positive_parses(void)
{
    tr_layout a = {TR_POS1, 16, 1, 0, 1, {{7, 0, 0, 16}}};
    tr_layout b = {TR_POS2, 16, 1, 0, 2, {{3, 0, 0, 32}, {7, 0, 0, 16}}};
    network *net = tr_parse(TR_POS1, -1);
    // layers: trunk, route, conv, softmax (noloss), route, conv, logistic
    a.lay[0].layer = 6;
    TR_CHECK(S_REFUSED, net->layers[3].type == SOFTMAX && net->layers[3].noloss, "the unkeyed noloss [softmax] is not layer 3");
    TR_CHECK(S_REFUSED, net->layers[3].truth_stride == 0 && net->layers[3].truth_offset == 0, "the noloss [softmax] reads no truth: stride %d, offset %d", net->layers[3].truth_stride, net->layers[3].truth_offset);
    tr_layout_net(net, &a, "noloss [softmax] of another size", S_REFUSED);
    printf("  an unkeyed noloss [softmax] of 32 floats next to a [logistic] of 16: parses, one block of 16\n");
    free_network(net);
    // layers: trunk, route, conv, softmax, route, conv (truth=1), logistic
    b.lay[1].layer = 6;
    net = tr_parse(TR_POS2, -1);
    TR_CHECK(S_REFUSED, net->layers[5].truth == 1, "the truth=1 layer is not layer 5");
    tr_layout_net(net, &b, "unequal consumers with a truth=1 layer", S_REFUSED);
    printf("  [softmax] of 32 and [logistic] of 16 in a net with a truth=1 layer: parses, strides 32 and 16\n");
    free_network(net);
}

// With the right width net->truth holds the rows the data gave.
static void tr_train_rows(void)
{
    network *net = tr_parse("tests/cfg/truth_flat_a.cfg", -1);
    data d;
    int r, c, same = 1, found = 1, cols, b;
    tr_fill_net(net, 60);
    cols = net->truths;
    d = tr_data(net, cols, 2);
    tr_mute();
    train_network(net, d);
    tr_unmute();
    for (r = 0; r < 2; ++r) {
        for (c = 0; c < cols; ++c) same &= net->truth[(size_t)r * cols + c] == d.y.vals[r][c];
    }
    TR_CHECK(S_TRAIN, same, "train_network: net->truth does not hold the rows of the data (width %d)", cols);
    memset(net->truth, 0, (size_t)cols * net->batch * sizeof(float));
    tr_mute();
    train_network_sgd(net, d, 1);
    tr_unmute();
    for (b = 0; b < net->batch; ++b) {
        int match = 0;
        for (r = 0; r < 2; ++r) {
            int eq = 1;
            for (c = 0; c < cols; ++c) eq &= net->truth[(size_t)b * cols + c] == d.y.vals[r][c];
            match |= eq;
        }
        found &= match;
    }
    TR_CHECK(S_TRAIN, found, "train_network_sgd: a sample of net->truth is none of the rows of the data (width %d)", cols);
    printf("  train_network and train_network_sgd, d.y.cols = truths = %d: net->truth holds the rows\n", cols);
    free_network(net);
    free_matrix(d.X);
    free_matrix(d.y);
}

#ifdef GPU
// network_predict on the GPU: the same equality as in the child.
static void tr_predict_gpu(void)
{
    network *mc = tr_parse("tests/cfg/truth_predict.cfg", -1), *m;
    size_t nin = (size_t)mc->inputs * mc->batch, ny, i;
    float *in = malloc(nin * sizeof(float)), *out, *ys;
    layer *ly;
    int b, same, nz = 0;
    tr_fill_net(mc, 50);
    h_save(mc, "obj/truthref.pr.w");
    m = tr_parse("tests/cfg/truth_predict.cfg", 0);
    h_load_weights(m, "obj/truthref.pr.w");
    remove("obj/truthref.pr.w");
    h_fill(in, nin, 77, 1.0f);
    for (b = 0; b < m->batch; ++b) {
        tr_row(K_SOFT, m->truth + (size_t)b * 482, 32, 900 + (uint32_t)b);
        tr_row(K_YOLO, m->truth + (size_t)b * 482 + 32, 450, 910 + (uint32_t)b);
    }
    ly = &m->layers[6];
    ny = (size_t)ly->outputs * ly->batch;
    tr_mute();
    out = network_predict(m, in);
    tr_unmute();
    ys = malloc(ny * sizeof(float));
    memcpy(ys, out, ny * sizeof(float));
    memcpy(m->input, in, nin * sizeof(float));
    m->train = 0;
    tr_mute();
    forward_network(m);
    tr_unmute();
    same = memcmp(ys, ly->output, ny * sizeof(float)) == 0;
    for (i = 0; i < ny; ++i) nz |= ys[i] != 0;
    TR_CHECK(S_PREDICT, same, "network_predict on the GPU differs from a train = 0 forward");
    TR_CHECK(S_PREDICT, nz, "network_predict on the GPU: the output is all zero");
    printf("  network_predict on the GPU: the [yolo] output of %zu floats equals a train = 0 forward\n", ny);
    free(ys);
    free(in);
    free_network(m);
    free_network(mc);
}
#endif

int main(void)
{
    int i, fails = 0, total = 0;
    // the aborts first, before anything touches CUDA
    tr_write_cfgs();
    for (i = 0; i < TR_NCHILDREN; ++i) tr_spawn(&tr_children[i]);

    tr_section_layout();

    printf("host and flat: each head against its single-head reference net (CPU)\n");
    for (i = 0; i < TR_NNETS; ++i) tr_case(&tr_nets[i], 0);

    printf("gpu\n");
#ifdef GPU
    for (i = 0; i < TR_NNETS; ++i) tr_case(&tr_nets[i], 1);
    tr_cpu_vs_gpu(&tr_nets[2]);
    tr_cpu_vs_gpu(&tr_nets[3]);
    tr_smooth_case();
#else
    printf("  SKIP: built without GPU\n");
#endif

    printf("resize\n");
    tr_resize(0);
#ifdef GPU
    tr_resize(1);
#endif

    printf("refused\n");
    for (i = 0; i < TR_NCHILDREN; ++i) {
        if (tr_children[i].sec == S_REFUSED) tr_report_child(&tr_children[i]);
    }
    tr_positive_parses();
    printf("train\n");
    for (i = 0; i < TR_NCHILDREN; ++i) {
        if (tr_children[i].sec == S_TRAIN) tr_report_child(&tr_children[i]);
    }
    tr_train_rows();
    printf("predict\n");
    for (i = 0; i < TR_NCHILDREN; ++i) {
        if (tr_children[i].sec == S_PREDICT) tr_report_child(&tr_children[i]);
    }
#ifdef GPU
    tr_predict_gpu();
#endif

    remove(TR_NOLOSS);
    remove(TR_UNEQ0);
    remove(TR_UNEQ1);
    remove(TR_POS1);
    remove(TR_POS2);
    for (i = 0; i < S_N; ++i) {
        fails += tr_fails[i];
        total += tr_checks[i];
    }
    if (fails) {
        printf("truthref: FAIL (%d of %d checks)\n", fails, total);
        for (i = 0; i < S_N; ++i) printf("  %-8s %4d checks, %d failed\n", tr_secname[i], tr_checks[i], tr_fails[i]);
        return 1;
    }
    printf("truthref: PASS (");
    for (i = 0; i < S_N; ++i) printf("%s%s %d", i ? ", " : "", tr_secname[i], tr_checks[i]);
    printf(" checks)\n");
    return 0;
}
