// tests/xentref.c -- [xent]: spec .planmcp/spec-m3a-sequence-core.md statements
// 18-22 (parse, value+gradient, delta-add, truth blocks, GPU) and 27 (the
// resize_network no-op over a parsed sequence net).
//
// The oracle (xent_oracle below) is brute force in double with a different
// structure from src/xent_layer.c: per (b, t) it recomputes the column max and
// the exp sum from scratch, writes the whole delta column, and scales by the one
// batch-wide normaliser 1/n_keep at the end. The layer's two-pass (softmax then
// +1/n_keep on the target) and the oracle's (onehot - softmax, then *inv) are
// different code paths to the same numbers.
//
// SIGN CONVENTION (spec D2, verified against cost_layer.c:104 and
// embedding_layer.c: weights += lr*weight_updates and weight_updates += delta, so
// delta = -dCost/dweights). For [xent] delta[b,v,t] = -dCost/dlogits[b,v,t] =
// (onehot - softmax)/n_keep. The scalar whose gradient equals delta is therefore
// -Cost = the mean log-likelihood, so the FD of statement 19 checks
// delta == -(central difference of the oracle COST) at 1e-3 max(1,|delta|).
//
// Refusals run in children forked before any CUDA call (m3a.h); the test nets run
// CPU (gpu_index = -1), the GPU row is #ifdef GPU and SKIPs otherwise.

#include "m3a.h"
#include "xent_layer.h"

#include <string.h>

// The oracle: cost and delta in double. lg is the (B, V, S) row -- element
// (b, v, t) at b*V*S + v*S + t -- and tgt the per-sample target IDs at b*S + t
// (truth_stride = S, truth_offset = 0). Fills delta (B*V*S, the lg layout) with
// (onehot - softmax)/n_keep, the descent gradient -dCost/dlg. Returns
// Cost = sum of -logp over the kept positions / n_keep (0 when n_keep == 0).
// neglogp (if not NULL) receives -logp per position (0 at an ignored one), so the
// caller can re-normalise by hand to separate the normalisers.
static double xent_oracle(int B, int V, int S, int ignore,
                          const double *lg, const float *tgt,
                          double *delta, double *neglogp)
{
    int b, t, v, i;
    double total = 0.0;
    int n_keep = 0;
    for(b = 0; b < B; ++b){
        for(t = 0; t < S; ++t){
            int tgt_id = (int)tgt[(size_t)b*S + t];
            const double *col = lg + (size_t)b*V*S + t;   // col[v*S] = lg[b, v, t]
            double m = col[0];
            for(v = 1; v < V; ++v) if(col[(size_t)v*S] > m) m = col[(size_t)v*S];
            double s = 0.0;
            for(v = 0; v < V; ++v) s += exp(col[(size_t)v*S] - m);
            if(neglogp) neglogp[(size_t)b*S + t] = 0.0;
            for(v = 0; v < V; ++v) delta[(size_t)b*V*S + (size_t)v*S + t] = 0.0;
            if(tgt_id == ignore) continue;
            double nlp = m + log(s) - col[(size_t)tgt_id*S];   // -logp
            total += nlp;
            if(neglogp) neglogp[(size_t)b*S + t] = nlp;
            ++n_keep;
            for(v = 0; v < V; ++v)
                delta[(size_t)b*V*S + (size_t)v*S + t] = -exp(col[(size_t)v*S] - m) / s;
            delta[(size_t)b*V*S + (size_t)tgt_id*S + t] += 1.0;
        }
    }
    if(n_keep == 0) return 0.0;
    double inv = 1.0 / (double)n_keep;
    for(i = 0; i < B*V*S; ++i) delta[i] *= inv;
    return total * inv;
}

// Build the layer and a minimal net for the (B, V, S) logits `lg` and the target
// IDs `tgt` (truth_stride = S, offset 0), run the forward, and return nothing --
// the caller reads l.cost and l.delta. The layer and net are owned by the caller
// (it frees l.output/delta/weights/weight_updates and the buffers).
static void xent_run(layer *l, network *net, int B, int V, int S, int ignore,
                     const float *lg, const float *tgt)
{
    *l = make_xent_layer(B, V, S, ignore);
    l->truth_stride = S;
    l->truth_offset = 0;
    memset(net, 0, sizeof *net);
    net->input = (float *)lg;
    net->truth = (float *)tgt;
    net->batch = B;
    l->forward(*l, *net);
}
// ---------------------------------------------------------------- statement 19
// One value+gradient case: fill (B, V, S) logits and per-sample target IDs (the
// positions where mask[b*S + t] is set take the value `ignore`), run the layer
// and the oracle, and check
//   cost and delta equal the oracle (1e-4 max(1,|ref|));
//   every ignored delta entry is exactly 0 (bit pattern);
//   every delta entry equals -(central difference of the oracle cost) at
//     1e-3 max(1,|delta|)   (delta = -dCost/dlogits, the descent convention).
// `amp` is the logit fill amplitude: 1.0 for the six ignore patterns, 1000 for
// the scaled-logits case (statement 19's overflow case: expf overflows above
// 88.7, so a softmax that skips the max subtraction yields inf/NaN and the
// checks below must catch it; the oracle subtracts the column max in double and
// stays exact).
static void xent_case(const char *report, int B, int V, int S, int ignore,
                      const unsigned char *mask, uint32_t seed, float amp)
{
    int b, t, v, i;
    size_t nx = (size_t)B*V*S, nt = (size_t)B*S;
    float *lg = m3a_buf(nx);
    float *tgt = m3a_buf(nt);
    h_fill(lg, nx, seed, amp);
    for(b = 0; b < B; ++b)
        for(t = 0; t < S; ++t)
            tgt[(size_t)b*S + t] = mask[(size_t)b*S + t]
                ? (float)ignore
                : (float)(h_hash(seed + 7u*(uint32_t)(b*S + t)) % (uint32_t)V);

    layer l; network net;
    xent_run(&l, &net, B, V, S, ignore, lg, tgt);

    double *lgd = (double *)malloc(nx*sizeof(double));
    double *dmd = (double *)malloc(nx*sizeof(double));
    double *nlp = (double *)malloc(nt*sizeof(double));
    for(i = 0; i < (int)nx; ++i) lgd[i] = lg[i];
    double ocost = xent_oracle(B, V, S, ignore, lgd, tgt, dmd, nlp);

    M3A_CHECK(fabs((double)l.cost[0] - ocost) <= 1e-4*fmax(1.0, fabs(ocost)), report,
              "cost %g differs from the oracle %g", (double)l.cost[0], ocost);

    {
        double worst = 0;
        int zero_ok = 1;
        for(b = 0; b < B; ++b)
            for(t = 0; t < S; ++t){
                int is_ign = ((int)tgt[(size_t)b*S + t]) == ignore;
                for(v = 0; v < V; ++v){
                    size_t idx = (size_t)b*V*S + (size_t)v*S + t;
                    if(is_ign){
                        uint32_t bits;
                        memcpy(&bits, &l.delta[idx], sizeof bits);
                        if(bits != 0) zero_ok = 0;
                    } else {
                        double err = fabs((double)l.delta[idx] - dmd[idx]) / fmax(1.0, fabs(dmd[idx]));
                        if(err > worst || err != err) worst = err;
                    }
                }
            }
        M3A_CHECK(zero_ok, report, "an ignored delta entry is not exactly 0 (bit pattern)");
        M3A_CHECK(worst <= 1e-4, report, "delta differs from the oracle (worst %g)", worst);
    }

    {
        const double eps = 1e-5;
        double *dd = (double *)malloc(nx*sizeof(double));
        double worst = 0;
        for(i = 0; i < (int)nx; ++i){
            double orig = lgd[i];
            lgd[i] = orig + eps; double cp = xent_oracle(B, V, S, ignore, lgd, tgt, dd, NULL);
            lgd[i] = orig - eps; double cm = xent_oracle(B, V, S, ignore, lgd, tgt, dd, NULL);
            lgd[i] = orig;
            double fd = (cp - cm) / (2*eps);          // dCost/dlg[i]
            double g = (double)l.delta[i];             // = -dCost/dlg[i]
            double err = fabs(g + fd) / fmax(1.0, fabs(g));
            if(err > worst || err != err) worst = err;
        }
        M3A_CHECK(worst <= 1e-3, report,
                  "a delta entry differs from the FD of the oracle cost (worst %g)", worst);
        free(dd);
    }

    free(lgd); free(dmd); free(nlp); free(lg); free(tgt);
    free(l.output); free(l.delta); free(l.weights); free(l.weight_updates);
}

// The six ignore patterns of statement 19 over V 5, S 4, B 2: none, the first
// position, the last, the middle (one per sample), an entire sample, and the
// whole batch (cost 0, delta exactly 0) -- plus the scaled-logits case
// (amplitude 100, expf overflow without the max subtraction).
static void xent_value_grad(void)
{
    const int B = 2, V = 5, S = 4, ignore = -1;
    unsigned char mask[8];
    int i;
    for(i = 0; i < B*S; ++i) mask[i] = 0;
    xent_case("no ignore",        B, V, S, ignore, mask, 201, 1.0f);
    mask[0*S + 0] = 1;
    xent_case("first position",   B, V, S, ignore, mask, 202, 1.0f);
    for(i = 0; i < B*S; ++i) mask[i] = 0;
    mask[0*S + 3] = 1;
    xent_case("last position",    B, V, S, ignore, mask, 203, 1.0f);
    for(i = 0; i < B*S; ++i) mask[i] = 0;
    mask[0*S + 1] = 1; mask[1*S + 2] = 1;
    xent_case("middle",           B, V, S, ignore, mask, 204, 1.0f);
    for(i = 0; i < B*S; ++i) mask[i] = 0;
    for(i = 0; i < S; ++i) mask[1*S + i] = 1;
    xent_case("entire sample",    B, V, S, ignore, mask, 205, 1.0f);
    for(i = 0; i < B*S; ++i) mask[i] = 1;
    xent_case("whole batch",      B, V, S, ignore, mask, 206, 1.0f);
    // The scaled-logits case of statement 19: amplitude 1000 puts the column
    // max near 871, far past expf's float overflow bound (88.7), so a softmax
    // that skips the max subtraction yields inf/NaN and the checks below must
    // catch it. (Amplitude 100 is NOT enough: seed 207's fill max is 87.1,
    // under the bound, and shift-invariance then hides the mutant.) The oracle
    // subtracts the column max in double and stays exact.
    for(i = 0; i < B*S; ++i) mask[i] = 0;
    xent_case("scaled logits",    B, V, S, ignore, mask, 207, 1000.0f);
}
// ---------------------------------------------------------------- statement 19 hand
// V 2, S 1, B 1, logits (0, 0), target 0, ignore -1. softmax (0.5, 0.5);
// cost = -log p[0] = ln2; delta = (onehot - softmax)/n_keep = (1 - 0.5, 0 - 0.5)
// = (0.5, -0.5), exact in float (1/2 and -0.5 + 1 are powers of two). The delta
// layout (b, v, t) = v*S + t = v (S = 1), so delta[0] is v = 0 and delta[1] v = 1.
static void xent_hand(void)
{
    const int B = 1, V = 2, S = 1, ignore = -1;
    float lg[2] = {0.0f, 0.0f};
    float tgt[1] = {0.0f};
    layer l; network net;
    xent_run(&l, &net, B, V, S, ignore, lg, tgt);

    M3A_CHECK(fabs((double)l.cost[0] - log(2.0)) <= 1e-6, "hand",
              "cost %g differs from ln2 %g", (double)l.cost[0], log(2.0));
    M3A_CHECK(l.delta[0] == 0.5f && l.delta[1] == -0.5f, "hand",
              "delta (%g, %g) is not exactly (0.5, -0.5)", (double)l.delta[0], (double)l.delta[1]);

    free(l.output); free(l.delta); free(l.weights); free(l.weight_updates);
}

// The one normaliser over the batch (D13): sample 1 keeps 3 positions, sample 2
// keeps 2 (one ignored), so n_keep = 5 and cost = (L1 + L2)/5, where L1, L2 are
// the per-sample sums of -logp. The logits are set by hand (not h_fill) so the
// three normalisers are separated by construction: a random fill can land near
// the point where the single normaliser and the per-sample mean coincide (they
// are equal when L2 = 2/3 L1), which would make the case vacuous.
//   sample 1 (kept t = 0,1,2): logits (1, -1), target 0 -> -logp = ln(1+e^-2)
//     each, L1 = 3 ln(1+e^-2) = 0.380787
//   sample 2 (kept t = 0,2; t = 1 ignored): logits (-2, 2), target 0 ->
//     -logp = ln(1+e^4) each, L2 = 2 ln(1+e^4) = 8.036302
// single normaliser (D13) = (L1+L2)/5 = 1.683418; the wrong batch*seq =
// (L1+L2)/6 = 1.402849; the wrong per-sample mean = (L1/3 + L2/2)/2 = 2.072541.
// The layer's cost must equal the single one and differ from the other two.
static void xent_normaliser(void)
{
    const int B = 2, V = 2, S = 3, ignore = -1;
    // (B, V, S) logits: element (b, v, t) at b*V*S + v*S + t. Sample 1 (b = 0)
    // favors target 0 by margin 1; sample 2 (b = 1) disfavors it by margin 2 at
    // the kept positions t = 0, 2; the ignored position t = 1 gets (0, 0).
    const float lg[12] = { 1, 1, 1, -1, -1, -1,   -2, 0, -2,   2, 0, 2 };
    const float tgt[6] = { 0, 0, 0,   0, ignore, 0 };   // sample 2 ignores t = 1
    int i;

    layer l; network net;
    xent_run(&l, &net, B, V, S, ignore, lg, tgt);

    double *lgd = (double *)malloc((size_t)B*V*S*sizeof(double));
    double *dmd = (double *)malloc((size_t)B*V*S*sizeof(double));
    double *nlp = (double *)malloc((size_t)B*S*sizeof(double));
    for(i = 0; i < B*V*S; ++i) lgd[i] = lg[i];
    double ocost = xent_oracle(B, V, S, ignore, lgd, tgt, dmd, nlp);

    // per-sample sums of -logp (sample 1 keeps t = 0, 1, 2; sample 2 keeps t = 0, 2)
    double L1 = nlp[0] + nlp[1] + nlp[2];
    double L2 = nlp[3] + nlp[5];
    double single    = (L1 + L2) / 5.0;          // one normaliser over the batch (D13)
    double batchseq  = (L1 + L2) / ((double)B*S); // the wrong batch*seq normaliser
    double persample = (L1/3.0 + L2/2.0) / 2.0;   // the wrong per-sample mean

    // the oracle's own cost is the single normaliser (sanity on the oracle)
    M3A_CHECK(fabs(ocost - single) <= 1e-9, "normaliser",
              "the oracle cost %g is not the single normaliser %g", ocost, single);
    // the layer's cost is the single normaliser, not batch*seq nor the per-sample mean
    M3A_CHECK(fabs((double)l.cost[0] - single) <= 1e-5*fmax(1.0, fabs(single)), "normaliser",
              "cost %g is not the one-normaliser (L1+L2)/5 = %g",
              (double)l.cost[0], single);
    M3A_CHECK(fabs(single - batchseq) > 1e-3, "normaliser",
              "the single normaliser %g is not separated from batch*seq %g (the case is vacuous)",
              single, batchseq);
    M3A_CHECK(fabs(single - persample) > 1e-3, "normaliser",
              "the single normaliser %g is not separated from the per-sample mean %g (the case is vacuous)",
              single, persample);

    free(lgd); free(dmd); free(nlp);
    free(l.output); free(l.delta); free(l.weights); free(l.weight_updates);
}
// ---------------------------------------------------------------- statement 20
// net.delta pre-filled with p: backward AXPy's l.delta into it, so net.delta
// becomes p + l.delta, and l.delta itself is left alone (it is the layer's own
// buffer, zeroed and refilled by forward_network). The GPU mirror (delta_gpu) is
// checked in the GPU section below.
static void xent_delta_add(void)
{
    const int B = 2, V = 5, S = 4, ignore = -1;
    size_t nx = (size_t)B*V*S, nt = (size_t)B*S;
    int i;
    float *lg = m3a_buf(nx), *tgt = m3a_buf(nt);
    float *p = m3a_buf(nx), *p0 = m3a_buf(nx), *ldel = m3a_buf(nx);
    h_fill(lg, nx, 401, 1.0f);
    for(i = 0; i < (int)nt; ++i) tgt[i] = (float)(h_hash(401 + 7u*(uint32_t)i) % (uint32_t)V);
    h_fill(p, nx, 402, 0.3f);
    memcpy(p0, p, nx*sizeof(float));          // the pre-fill

    layer l; network net;
    xent_run(&l, &net, B, V, S, ignore, lg, tgt);
    memcpy(ldel, l.delta, nx*sizeof(float));  // l.delta after the forward

    net.delta = p;                            // pre-fill net.delta with p
    l.backward(l, net);

    int ok = 1;
    for(i = 0; i < (int)nx; ++i){
        double want = (double)p0[i] + (double)ldel[i];
        if(fabs((double)p[i] - want) > 1e-6) ok = 0;
        uint32_t b1, b2;                      // l.delta unchanged (bit pattern)
        memcpy(&b1, &l.delta[i], sizeof b1);
        memcpy(&b2, &ldel[i], sizeof b2);
        if(b1 != b2) ok = 0;
    }
    M3A_CHECK(ok, "delta_add", "after backward net.delta != p + l.delta, or l.delta changed");

    free(lg); free(tgt); free(p); free(p0); free(ldel);
    free(l.output); free(l.delta); free(l.weights); free(l.weight_updates);
}

// ---------------------------------------------------------------- statement 21
// A net with two [xent] layers (truth_block 0 and 1, both S = 4, V = 5): the
// parser lays the truth row out as block 0 at offset 0 and block 1 at offset 4,
// stride 8, net->truths = 8. Feeding distinguishable IDs, each cost equals the
// oracle fed its own block; swapping the two blocks' data swaps the two costs.
// Both xent see the same logits (an xent's output is its input), so each layer is
// run on net->input directly with the parser's offsets.
static void xent_blocks(void)
{
    const char *body =
        "[net]\nbatch=2\nheight=1\nwidth=4\nchannels=5\ninputs=20\n\n"
        "[xent]\ntruth_block=0\n\n"
        "[xent]\ntruth_block=1\n";
    const char *tmp = "obj/xentref.blocks.cfg";
    const int B = 2, V = 5, S = 4, ignore = -1;
    size_t nx = (size_t)B*V*S;
    int b, t;
    FILE *f = fopen(tmp, "w");
    if(!f) error("xent_blocks: cannot write cfg");
    fputs(body, f);
    fclose(f);

    gpu_index = -1;
    network *net = parse_network_cfg((char *)tmp);
    remove(tmp);

    M3A_CHECK(net->layers[0].truth_offset == 0 && net->layers[0].truth_stride == 8, "blocks",
              "xent0 offset %d stride %d, expected 0 and 8",
              net->layers[0].truth_offset, net->layers[0].truth_stride);
    M3A_CHECK(net->layers[1].truth_offset == 4 && net->layers[1].truth_stride == 8, "blocks",
              "xent1 offset %d stride %d, expected 4 and 8",
              net->layers[1].truth_offset, net->layers[1].truth_stride);
    M3A_CHECK(net->truths == 8, "blocks", "net->truths %d, expected 8", net->truths);

    h_fill(net->input, nx, 501, 1.0f);        // the shared logits (B, V, S)
    for(b = 0; b < B; ++b)
        for(t = 0; t < S; ++t){
            net->truth[(size_t)b*8 + t]     = (float)((b*7 + t*3 + 1) % V);   // block 0
            net->truth[(size_t)b*8 + 4 + t] = (float)((b*5 + t*2 + V) % V);   // block 1
        }

    layer l0 = net->layers[0], l1 = net->layers[1];
    l0.forward(l0, *net);
    l1.forward(l1, *net);

    double *lgd = (double *)malloc(nx*sizeof(double));
    double *dd = (double *)malloc(nx*sizeof(double));
    float tgt0[8], tgt1[8];
    size_t i;
    for(i = 0; i < nx; ++i) lgd[i] = net->input[i];
    for(b = 0; b < B; ++b)
        for(t = 0; t < S; ++t){
            tgt0[b*S + t] = net->truth[(size_t)b*8 + t];
            tgt1[b*S + t] = net->truth[(size_t)b*8 + 4 + t];
        }
    double c0 = xent_oracle(B, V, S, ignore, lgd, tgt0, dd, NULL);
    double c1 = xent_oracle(B, V, S, ignore, lgd, tgt1, dd, NULL);
    M3A_CHECK(fabs(c0 - c1) > 1e-3, "blocks",
              "the two blocks give the same cost %g (the swap check would be vacuous)", c0);
    M3A_CHECK(fabs((double)l0.cost[0] - c0) <= 1e-4*fmax(1.0, fabs(c0)), "blocks",
              "xent0 cost %g != the oracle on block 0 %g", (double)l0.cost[0], c0);
    M3A_CHECK(fabs((double)l1.cost[0] - c1) <= 1e-4*fmax(1.0, fabs(c1)), "blocks",
              "xent1 cost %g != the oracle on block 1 %g", (double)l1.cost[0], c1);

    // swap the two blocks' data: each cost now equals the other's
    for(b = 0; b < B; ++b)
        for(t = 0; t < S; ++t){
            float v = net->truth[(size_t)b*8 + t];
            net->truth[(size_t)b*8 + t] = net->truth[(size_t)b*8 + 4 + t];
            net->truth[(size_t)b*8 + 4 + t] = v;
        }
    l0.forward(l0, *net);
    l1.forward(l1, *net);
    M3A_CHECK(fabs((double)l0.cost[0] - c1) <= 1e-4*fmax(1.0, fabs(c1)), "blocks",
              "after the swap xent0 cost %g != the old block-1 cost %g", (double)l0.cost[0], c1);
    M3A_CHECK(fabs((double)l1.cost[0] - c0) <= 1e-4*fmax(1.0, fabs(c0)), "blocks",
              "after the swap xent1 cost %g != the old block-0 cost %g", (double)l1.cost[0], c0);

    free(lgd); free(dd);
    free_network(net);
}
// ---------------------------------------------------------------- statement 18
static void xent_parse(void)
{
    const char *tmp = "obj/xentref.parse.cfg";
    const char *body = "[net]\nbatch=1\nheight=1\nwidth=4\nchannels=5\ninputs=20\n\n[xent]\n";
    int t, i;
    FILE *f = fopen(tmp, "w");
    if(!f) error("xent_parse: cannot write cfg");
    fputs(body, f);
    fclose(f);

    // the positive net: one [xent] on a (1, S, V) input row
    gpu_index = -1;
    network *net = parse_network_cfg((char *)tmp);
    remove(tmp);
    layer l = net->layers[0];
    M3A_CHECK(l.type == XENT, "parse", "layer 0 is not XENT");
    M3A_CHECK(l.inputs == 20 && l.outputs == 20, "parse",
              "inputs %d outputs %d, expected 20 and 20 (V*S)", l.inputs, l.outputs);
    M3A_CHECK(l.out_h == 1 && l.out_w == 4 && l.out_c == 5, "parse",
              "out (%d, %d, %d), expected (1, 4, 5) = (1, S, V)", l.out_h, l.out_w, l.out_c);
    M3A_CHECK(l.truths == 4, "parse", "truths %d, expected 4 (seq)", l.truths);
    M3A_CHECK(l.ignore == -1, "parse", "ignore %d, expected -1", l.ignore);
    M3A_CHECK(strcmp(get_layer_string(XENT), "xent") == 0, "parse",
              "get_layer_string(XENT) is not \"xent\"");
    // one block: offset 0, stride S, and net->truths = the last layer's truths = S
    M3A_CHECK(l.truth_offset == 0 && l.truth_stride == 4 && net->truths == 4, "parse",
              "one block: offset %d stride %d net->truths %d, expected 0 4 4",
              l.truth_offset, l.truth_stride, net->truths);
    // the output buffer holds the logits: forward copies the input, so the output
    // is bit-identical to it and the argmax is unchanged
    h_fill(net->input, 20, 601, 1.0f);
    for(t = 0; t < 4; ++t) net->truth[t] = (float)(t % 5);
    l.forward(l, *net);
    M3A_CHECK(memcmp(l.output, net->input, 20*sizeof(float)) == 0, "parse",
              "the output buffer does not hold the input logits");
    int nonzero = 0;
    for(i = 0; i < 20; ++i) if(net->input[i] != 0.0f) nonzero = 1;
    M3A_CHECK(nonzero, "parse", "the input is all zero (the identity check is vacuous)");
    free_network(net);

    // params.h != 1 is refused
    const char *body_h2 = "[net]\nbatch=1\nheight=2\nwidth=4\nchannels=5\ninputs=40\n\n[xent]\n";
    M3A_CHECK(m3a_refused(tmp, body_h2,
              "[xent]: the input must be a sequence row (h = 1)", m3a_child_parse),
              "parse", "params.h != 1 was not refused");

    // [xent] with truth_block parses (it reads truth)
    const char *body_tb = "[net]\nbatch=1\nheight=1\nwidth=4\nchannels=5\ninputs=20\n\n[xent]\ntruth_block=1\n";
    M3A_CHECK(m3a_accepted(tmp, body_tb, m3a_child_parse),
              "parse", "[xent] truth_block=1 was not accepted");

    // the same key on [embedding] refuses (it reads no truth). The two-block
    // offset (xent block 1 sits at the size of block 0) is checked in xent_blocks.
    const char *body_emb = "[net]\nbatch=1\ninputs=8\n\n[embedding]\nembed=4\nvocab=8\nseq=8\ntruth_block=1\n";
    M3A_CHECK(m3a_refused(tmp, body_emb,
              "reads no truth, truth_block not allowed", m3a_child_parse),
              "parse", "[embedding] truth_block=1 was not refused");
}

// ---------------------------------------------------------------- statement 22
#ifdef GPU
// [embedding] -> [xent]: bit-equal to the CPU run (D10 -- both layers compute on
// the host even on a GPU net, pull/push only). attention -> [xent]: the attention
// is on device (TF32), so the xent cost and delta are within 2e-2 of the CPU run.
static void xent_gpu_run(const char *cfgbody, const float *ids, const float *tgts,
                         int xent_index, size_t nx, int exact)
{
    const char *cfgtmp = "obj/xentref.gpu.cfg";
    const char *wtmp = "obj/xentref.gpu.weights";
    FILE *f = fopen(cfgtmp, "w");
    if(!f) error("xent_gpu: cannot write cfg");
    fputs(cfgbody, f);
    fclose(f);

    gpu_index = -1; srand(1234);
    network *cpu = parse_network_cfg((char *)cfgtmp);
    memcpy(cpu->input, ids, (size_t)cpu->inputs*cpu->batch*sizeof(float));
    memcpy(cpu->truth, tgts, (size_t)cpu->truths*cpu->batch*sizeof(float));
    forward_network(cpu);
    backward_network(cpu);
    float *cpu_out = m3a_buf(nx), *cpu_delta = m3a_buf(nx);
    memcpy(cpu_out, cpu->layers[xent_index].output, nx*sizeof(float));
    memcpy(cpu_delta, cpu->layers[xent_index].delta, nx*sizeof(float));
    double cpu_cost = cpu->layers[xent_index].cost[0];
    save_weights(cpu, (char *)wtmp);

    cuda_set_device(0);
    gpu_index = 0; srand(1234);
    network *gpu = parse_network_cfg((char *)cfgtmp);
    load_weights(gpu, (char *)wtmp);
    memcpy(gpu->input, ids, (size_t)gpu->inputs*gpu->batch*sizeof(float));
    memcpy(gpu->truth, tgts, (size_t)gpu->truths*gpu->batch*sizeof(float));
    forward_network(gpu);
    backward_network(gpu);
    float *gpu_out = m3a_buf(nx), *gpu_delta = m3a_buf(nx);
    cuda_pull_array(gpu->layers[xent_index].output_gpu, gpu_out, nx);
    cuda_pull_array(gpu->layers[xent_index].delta_gpu, gpu_delta, nx);
    double gpu_cost = gpu->layers[xent_index].cost[0];

    if(exact){
        M3A_CHECK(memcmp(cpu_out, gpu_out, nx*sizeof(float)) == 0, "gpu",
                  "the [embedding]->[xent] output is not bit-equal to the CPU run");
        M3A_CHECK(memcmp(cpu_delta, gpu_delta, nx*sizeof(float)) == 0, "gpu",
                  "the [embedding]->[xent] delta is not bit-equal to the CPU run");
        M3A_CHECK(cpu_cost == gpu_cost, "gpu",
                  "the [embedding]->[xent] cost %g != the GPU %g (not bit-equal)", cpu_cost, gpu_cost);
    } else {
        M3A_CHECK(h_rel(gpu_out, cpu_out, nx) <= 2e-2, "gpu",
                  "the attention->[xent] output differs from the CPU run (rel %g)",
                  h_rel(gpu_out, cpu_out, nx));
        M3A_CHECK(h_rel(gpu_delta, cpu_delta, nx) <= 2e-2, "gpu",
                  "the attention->[xent] delta differs from the CPU run (rel %g)",
                  h_rel(gpu_delta, cpu_delta, nx));
        double cd = fabs(cpu_cost - gpu_cost) / fmax(1.0, fabs(cpu_cost));
        M3A_CHECK(cd <= 2e-2, "gpu",
                  "the attention->[xent] cost %g differs from the CPU %g (rel %g)",
                  gpu_cost, cpu_cost, cd);
    }

    remove(cfgtmp); remove(wtmp);
    free(cpu_out); free(cpu_delta); free(gpu_out); free(gpu_delta);
    free_network(cpu); free_network(gpu);
    gpu_index = -1;
}

static void xent_gpu(void)
{
    const int B = 2, S = 5, E = 4;
    size_t nx = (size_t)B*E*S;
    float ids[10]  = {1, 2, 3, 4, 5,   6, 7, 0, 2, 3};   // token IDs < vocab 8
    float tgts[10] = {0, 1, 2, 3, 0,   1, 2, 3, 0, 1};   // targets < xent vocab = E = 4

    // [embedding](0) -> [xent](1): the xent vocab is the embedding's out_c = E
    const char *body_emb =
        "[net]\nbatch=2\ninputs=5\n\n"
        "[embedding]\nembed=4\nvocab=8\nseq=5\n\n"
        "[xent]\n";
    xent_gpu_run(body_emb, ids, tgts, 1, nx, 1);

    // [embedding](0) -> [attention](1) -> [xent](2): the xent vocab is the
    // attention's out_c = embed = E; the attention is on device, so 2e-2
    const char *body_att =
        "[net]\nbatch=2\ninputs=5\n\n"
        "[embedding]\nembed=4\nvocab=8\nseq=5\n\n"
        "[attention]\nhead=2\ncausal=1\nrope=1\n\n"
        "[xent]\n";
    xent_gpu_run(body_att, ids, tgts, 2, nx, 0);
}
#endif

// ---------------------------------------------------------------- statement 27
// resize_network over a parsed sequence net. Every layer here is one of the
// three sequence types, whose resize branch (network.c) is a no-op -- their
// shapes do not depend on the net size -- so resize_network(net, 64, 64) must
// change no shape and no buffer, keep net->inputs at 8 (the embedding's seq),
// leave the forward output bit-identical, and re-run layout_truth (the resize
// calls it) to the same offsets and strides as before: statement 18's mechanism
// on this net -- one [xent], truths = S = 8, offset 0, stride 8.
//
// The cfg needs no height/width/channels in [net]: the parse loop propagates
// params from each layer's output (the embedding's out (1, 8, 8) gives the
// attention embed 8 -- head 2 divides it and the rope head dim 4 is even --
// then params h 1, w 8, c 8, so [xent] reads V 8 and S 8), and the chain
// emb -> attn -> xent (xent inputs = V*S = 64 = the attention's outputs) is
// shape-consistent without a conv head, so every layer is a no-op type.
static void xent_resize(void)
{
    const char *tmp = "obj/xentref.resize.cfg";
    const char *body =
        "[net]\nbatch=1\ninputs=8\n\n"
        "[embedding]\nembed=8\nvocab=8\nseq=8\n\n"
        "[attention]\nhead=2\ncausal=1\nrope=1\n\n"
        "[xent]\n";
    enum { RS_L = 3, RS_F = 10 };   // the three layers; the snapshotted fields
    static const char *fn[RS_F] = {
        "inputs", "outputs", "nweights", "nbiases", "out_h",
        "out_w", "out_c", "truths", "truth_offset", "truth_stride"
    };
    int before[RS_L][RS_F];
    int i, t, k, rv, nin, ntr, nout;
    double cost0, cost1;
    float *out0;
    FILE *f = fopen(tmp, "w");
    if(!f) error("xent_resize: cannot write cfg");
    fputs(body, f);
    fclose(f);

    srand(1234);            // the weights are random but fixed within the run
    gpu_index = -1;
    network *net = parse_network_cfg((char *)tmp);
    remove(tmp);

    M3A_CHECK(net->n == 3 &&
              net->layers[0].type == EMBED &&
              net->layers[1].type == ATTENTION &&
              net->layers[2].type == XENT,
              "resize", "the net is not embedding -> attention -> xent (n %d)", net->n);

    for(i = 0; i < RS_L; ++i){
        layer *l = net->layers + i;
        before[i][0] = l->inputs;       before[i][1] = l->outputs;
        before[i][2] = l->nweights;     before[i][3] = l->nbiases;
        before[i][4] = l->out_h;        before[i][5] = l->out_w;
        before[i][6] = l->out_c;        before[i][7] = l->truths;
        before[i][8] = l->truth_offset; before[i][9] = l->truth_stride;
    }
    nin = net->inputs; ntr = net->truths; nout = net->outputs;

    // statement 18's mechanism on this net, before the resize
    M3A_CHECK(nin == 8 && ntr == 8 && net->layers[2].truths == 8 &&
              net->layers[2].truth_offset == 0 && net->layers[2].truth_stride == 8,
              "resize", "pre-resize layout: inputs %d truths %d, xent truths %d offset %d stride %d, expected 8 8 8 0 8",
              nin, ntr, net->layers[2].truths, net->layers[2].truth_offset, net->layers[2].truth_stride);

    // the input row (token ids, all < vocab 8) and the truth row, then forward
    for(t = 0; t < 8; ++t){
        net->input[t] = (float)(t % 8);
        net->truth[t] = (float)((t + 1) % 8);
    }
    forward_network(net);
    cost0 = *net->cost;
    out0 = m3a_buf(net->layers[2].outputs);
    memcpy(out0, net->layers[2].output, net->layers[2].outputs * sizeof(float));

    // the resize: an unknown type would call error() and exit the process; the
    // return must be 0
    rv = resize_network(net, 64, 64);
    M3A_CHECK(rv == 0, "resize", "resize_network returned %d, expected 0", rv);

    // every shape and buffer size of every layer unchanged
    for(i = 0; i < RS_L; ++i){
        layer *l = net->layers + i;
        int after[RS_F] = {
            l->inputs, l->outputs, l->nweights, l->nbiases, l->out_h,
            l->out_w, l->out_c, l->truths, l->truth_offset, l->truth_stride
        };
        for(k = 0; k < RS_F && after[k] == before[i][k]; ++k);
        M3A_CHECK(k == RS_F, "resize",
                  "layer %d: %s changed under the resize (%d -> %d)",
                  i, k < RS_F ? fn[k] : "-",
                  k < RS_F ? before[i][k] : -1, k < RS_F ? after[k] : -1);
    }
    M3A_CHECK(net->inputs == nin && net->outputs == nout && net->truths == ntr,
              "resize", "net sizes changed: inputs %d -> %d, outputs %d -> %d, truths %d -> %d",
              nin, net->inputs, nout, net->outputs, ntr, net->truths);
    M3A_CHECK(net->inputs == 8, "resize",
              "net->inputs %d after the resize, expected 8 (the embedding's seq)", net->inputs);

    // layout_truth re-ran inside the resize: the same offsets and strides
    M3A_CHECK(net->layers[2].truth_offset == 0 && net->layers[2].truth_stride == 8 &&
              net->truths == 8 && net->truth_blocks == 1,
              "resize", "truth layout after the resize: offset %d stride %d truths %d blocks %d, expected 0 8 8 1",
              net->layers[2].truth_offset, net->layers[2].truth_stride, net->truths, net->truth_blocks);

    // the resize re-calloc'd net->input and net->truth: refill the same rows
    // and forward again; the output must be bit-identical (same weights, same
    // input, same code path -- the sequence layers never read net->w or net->h)
    for(t = 0; t < 8; ++t){
        net->input[t] = (float)(t % 8);
        net->truth[t] = (float)((t + 1) % 8);
    }
    forward_network(net);
    cost1 = *net->cost;
    {
        float mx = 0;
        int j, same;
        for(j = 0; j < net->layers[2].outputs; ++j){
            float d = fabsf(out0[j] - net->layers[2].output[j]);
            if(d > mx) mx = d;
        }
        same = memcmp(out0, net->layers[2].output,
                      net->layers[2].outputs * sizeof(float)) == 0;
        M3A_CHECK(same, "resize",
                  "the forward output changed under the resize (max |diff| %g)", mx);
    }
    M3A_CHECK(cost1 == cost0, "resize",
              "the cost changed under the resize (%g -> %g)", cost0, cost1);

    free(out0);
    free_network(net);
}

// ---------------------------------------------------------------- main
int main(void)
{
    gpu_index = -1;   // the test nets run CPU; no CUDA call before the forks

    printf("parse (statement 18)\n");
    xent_parse();

    printf("value and gradient (statement 19)\n");
    xent_value_grad();
    xent_hand();
    xent_normaliser();

    printf("delta add (statement 20)\n");
    xent_delta_add();

    printf("truth blocks (statement 21)\n");
    xent_blocks();

#ifdef GPU
    printf("gpu (statement 22)\n");
    xent_gpu();
#else
    printf("gpu rows: SKIP (CPU build)\n");
#endif

    printf("resize (statement 27)\n");
    xent_resize();

    return m3a_end("xentref");
}
