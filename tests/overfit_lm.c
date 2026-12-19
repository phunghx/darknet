// tests/overfit_lm.c -- spec .planmcp/spec-m3a-sequence-core.md statements
// 23-25: the end-to-end overfit (23), the greedy KV-cache generation from the
// trained weights (24) and the GPU mirror (25). The cfg is written to obj/ at
// run time and the net is parsed from it (F13: no cfg is committed), so the
// whole wiring is exercised: [embedding] -> two transformer blocks ([attention],
// [shortcut] residual, [layernorm], two 1x1 [convolutional] FFN layers, D1) ->
// [convolutional] head -> [xent].
//
// Statement 23: batch=1 inputs=8 adamw=1 learning_rate=0.01 decay=0
// subdivisions=1; embed 8, vocab 16, seq 8, head 2, causal 1, rope 1. The data
// is 9 tokens from the fixed LCG below; X = tokens[0..7], y = tokens[1..8]
// (position t predicts tokens[t+1], causal). srand(1234); within 500
// train_network steps the mean of the last 10 losses must be <= 0.2 x the
// first loss (D15: if a bound cannot be met the test reports it -- it is not
// relaxed silently).
//
// Statement 24: save the trained net, parse a second cfg of the same shape with
// inputs=1, [embedding] seq=1 and [attention] cache=1, load the weights by
// tensor order (every tensor is seq-independent -- the M3b generation path),
// reset_attention_cache, then the test's own greedy loop: feed a token, argmax
// over the xent output (16 floats), feed the argmax. The 8 generated tokens
// must equal tokens[1..8] exactly.
//
// Statement 25: 23 and 24 on a GPU build, same bounds (these are same-run
// bounds -- 2e-2 does not apply; report, do not relax). The GPU line is
// #ifdef GPU and SKIPs on a CPU build; the CPU line always runs.
//
// The nets run on the CPU by default (gpu_index = -1). No refusals arise here
// (every input is well formed), so no forked children.

#include "m3a.h"

#define LM_E     8     // embed
#define LM_V     16    // vocab
#define LM_S     8     // the training sequence length
#define LM_H     2     // heads
#define LM_F     32    // the FFN hidden width (the first conv's filters)
#define LM_NL    15    // layers: 0 emb, 1-6 block 1, 7-12 block 2, 13 head, 14 xent
#define LM_STEPS 500   // training steps (statement 23)
#define LM_KEEP  10    // the last-10 loss window of the bound

// The fixed LCG of statement 23: s_{n+1} = (5*s_n + 3) mod 16, s_0 = 7. The
// 9 tokens, by hand: 7, 6, 1, 8, 11, 10, 5, 12, 15 --
//   s1 = (5*7+3)%16 = 6,   s2 = (5*6+3)%16 = 1,   s3 = (5*1+3)%16 = 8,
//   s4 = (5*8+3)%16 = 11,  s5 = (5*11+3)%16 = 10, s6 = (5*10+3)%16 = 5,
//   s7 = (5*5+3)%16 = 12,  s8 = (5*12+3)%16 = 15.
// X = tokens[0..7] is the net's input row, y = tokens[1..8] the truth row:
// position t (which sees tokens[0..t], causal) must predict tokens[t+1].
static void lm_tokens(int *tok)
{
    int s = 7, i;
    for(i = 0; i < 9; ++i){
        tok[i] = s;
        s = (5*s + 3) % 16;
    }
}

// The cfg of statements 23/24. S and cache parameterise the two nets:
//   train: S = 8, cache = 0  ([net] inputs=8, [embedding] seq=8)
//   gen:   S = 1, cache = 1  ([net] inputs=1, [embedding] seq=1,
//                             [attention] cache=1)
// Everything else is identical, so the gen net loads the train net's weights by
// tensor order (statement 24).
//
// Layer map (index: section):
//   0  [embedding]     embed 8, vocab 16, seq S
//   1  [attention]     head 2 causal 1 rope 1 cache=cache   (block 1)
//   2  [shortcut]      from=0   the residual over the attention's input layer
//   3  [layernorm]
//   4  [convolutional] filters 32 size 1 pad 0 gelu    the FFN (D1), batch_norm 0
//   5  [convolutional] filters 8  size 1 pad 0 linear
//   6  [shortcut]      from=2   over the block's first shortcut
//   7  [attention]     (block 2)
//   8  [shortcut]      from=6   the residual over the attention's input layer
//   9  [layernorm]
//   10 [convolutional] filters 32 size 1 pad 0 gelu
//   11 [convolutional] filters 8  size 1 pad 0 linear
//   12 [shortcut]      from=8   over the block's first shortcut
//   13 [convolutional] filters 16 size 1 pad 0 linear  the head -> the vocab
//   14 [xent]          ignore -1 (default), truth = net->truth[t]
static void lm_write_cfg(const char *path, int S, int cache)
{
    char body[2048];
    int n = snprintf(body, sizeof body,
        "[net]\n"
        "batch=1\n"
        "inputs=%d\n"
        "adamw=1\n"
        "learning_rate=0.01\n"
        "decay=0\n"
        "subdivisions=1\n"
        "\n"
        "[embedding]\n"
        "embed=%d\n"
        "vocab=%d\n"
        "seq=%d\n"
        "\n"
        "[attention]\n"
        "head=%d\n"
        "causal=1\n"
        "rope=1\n"
        "cache=%d\n"
        "\n"
        "[shortcut]\n"
        "from=0\n"
        "\n"
        "[layernorm]\n"
        "\n"
        "[convolutional]\n"
        "filters=%d\n"
        "size=1\n"
        "pad=0\n"
        "activation=gelu\n"
        "batch_normalize=0\n"
        "\n"
        "[convolutional]\n"
        "filters=%d\n"
        "size=1\n"
        "pad=0\n"
        "activation=linear\n"
        "batch_normalize=0\n"
        "\n"
        "[shortcut]\n"
        "from=2\n"
        "\n"
        "[attention]\n"
        "head=%d\n"
        "causal=1\n"
        "rope=1\n"
        "cache=%d\n"
        "\n"
        "[shortcut]\n"
        "from=6\n"
        "\n"
        "[layernorm]\n"
        "\n"
        "[convolutional]\n"
        "filters=%d\n"
        "size=1\n"
        "pad=0\n"
        "activation=gelu\n"
        "batch_normalize=0\n"
        "\n"
        "[convolutional]\n"
        "filters=%d\n"
        "size=1\n"
        "pad=0\n"
        "activation=linear\n"
        "batch_normalize=0\n"
        "\n"
        "[shortcut]\n"
        "from=8\n"
        "\n"
        "[convolutional]\n"
        "filters=%d\n"
        "size=1\n"
        "pad=0\n"
        "activation=linear\n"
        "batch_normalize=0\n"
        "\n"
        "[xent]\n",
        S, LM_E, LM_V, S, LM_H, cache,
        LM_F, LM_E,
        LM_H, cache,
        LM_F, LM_E,
        LM_V);
    if(n < 0 || (size_t)n >= sizeof body) error("overfit_lm: cfg body truncated");
    FILE *f = fopen(path, "w");
    if(!f) error("overfit_lm: cannot write the cfg");
    fputs(body, f);
    fclose(f);
}

// One full run: train (statement 23), save, generate (statement 24). gpu = 0
// is the CPU run; gpu = 1 is the statement-25 GPU run (only called on a GPU
// build), which uses the same bounds. `tag` names the obj/ files of this run.
static void lm_run(int gpu, const char *tag)
{
    int tok[9];
    lm_tokens(tok);
    int t, i, v;

    char path[128], wpath[128];
    snprintf(path, sizeof path, "obj/overfit_lm.%s.cfg", tag);
    snprintf(wpath, sizeof wpath, "obj/overfit_lm.%s.weights", tag);

    // ---- statement 23: the overfit
    lm_write_cfg(path, LM_S, 0);
    gpu_index = gpu ? 0 : -1;
#ifdef GPU
    if(gpu) cuda_set_device(0);
#endif
    srand(1234);
    network *net = parse_network_cfg(path);
    remove(path);

    for(t = 0; t < LM_S; ++t){
        net->input[t] = (float)tok[t];       // X = tokens[0..7]
        net->truth[t] = (float)tok[t+1];     // y = tokens[1..8]
    }

    float loss[LM_STEPS];
    for(i = 0; i < LM_STEPS; ++i) loss[i] = train_network_datum(net);

    double first = loss[0], last10 = 0;
    for(i = LM_STEPS - LM_KEEP; i < LM_STEPS; ++i) last10 += loss[i];
    last10 /= LM_KEEP;
    // the margin is evidence, not a relaxation (D15): report it either way
    printf("overfit%s: loss[0] = %.6f, mean of the last %d = %.6f, bound = %.6f\n",
           gpu ? " (gpu)" : "", loss[0], LM_KEEP, last10, 0.2*first);
    M3A_CHECK(last10 <= 0.2*first, gpu ? "gpu" : "overfit",
              "the mean of the last %d losses (%g) is not <= 0.2 x the first loss (%g)",
              LM_KEEP, last10, first);

    // ---- statement 24: generate one token at a time through the KV cache
    save_weights(net, (char *)wpath);

    lm_write_cfg(path, 1, 1);
    gpu_index = gpu ? 0 : -1;
#ifdef GPU
    if(gpu) cuda_set_device(0);
#endif
    srand(1234);                     // load_weights overwrites every weight
    network *gen = parse_network_cfg(path);
    remove(path);
    load_weights(gen, (char *)wpath);
    reset_attention_cache(gen);

    int gen_toks[LM_S];
    int cur = tok[0];
    for(t = 0; t < LM_S; ++t){
        gen->input[0] = (float)cur;
        forward_network(gen);
        // the xent layer passes the logits through to its output (D3): (1, V, 1)
        const float *lg = gen->layers[LM_NL-1].output;
        int best = 0;
        for(v = 1; v < LM_V; ++v) if(lg[v] > lg[best]) best = v;
        gen_toks[t] = best;
        cur = best;
    }
    int gok = 1;
    for(t = 0; t < LM_S; ++t) if(gen_toks[t] != tok[t+1]) gok = 0;
    if(!gok){
        printf("generate%s: generated", gpu ? " (gpu)" : "");
        for(t = 0; t < LM_S; ++t) printf(" %d", gen_toks[t]);
        printf(", expected");
        for(t = 0; t < LM_S; ++t) printf(" %d", tok[t+1]);
        printf("\n");
    }
    M3A_CHECK(gok, gpu ? "gpu" : "generate",
              "the greedy generation does not equal tokens[1..8] (the sequences are above)");

    remove(wpath);
    free_network(net);
    free_network(gen);
    gpu_index = -1;
}

int main(void)
{
    printf("overfit (statement 23) and generate (statement 24)\n");
    lm_run(0, "cpu");

#ifdef GPU
    printf("gpu (statement 25)\n");
    lm_run(1, "gpu");
#else
    printf("gpu rows: SKIP (CPU build)\n");
#endif

    return m3a_end("overfit_lm");
}