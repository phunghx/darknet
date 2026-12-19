// tests/kvcache.c -- [attention] cache=1: spec .planmcp/spec-m3a-sequence-core.md
// statements 14-17 (equiv, reset, growth, gpu).
//
// The cache turns the batched attention (net A, cache=0, all S positions at once)
// into an incremental one (net B, cache=1, seq=1, one token per step) that keeps a
// KV cache. Statements 14-16 check that the incremental path reproduces the
// batched one position by position, that reset_attention_cache rewinds it, and that
// the capacity doubling (D12) is realloc-clean over 17 tokens. Statement 17 is the
// GPU mirror (same-build, 1e-4).
//
// Shape (spec 14): embed 8, head 2, causal 1, rope 1, batch 2, vocab 16. Each net
// is [embedding] -> [attention]; the comparison is on the attention's output
// (B, E, S), element (b, e, t) at b*E*S + e*S + t. Net B loads net A's weights by
// tensor order (the embedding's one "weights" tensor and the attention's "qkv"/
// "out" are all seq-independent, so the file of an S=8 net loads into an S=1 net --
// this is the M3b generation path). The weights are filled from the hash at
// amplitude 1.0 (not the 0.02 default init) so the scores are O(1) and a wrong
// cache moves the output well past 1e-5; a guard checks the batched output really
// varies across positions, so the equality is not vacuous.
//
// Refusals do not arise here (no bad input); the nets run CPU (gpu_index = -1),
// the GPU row is #ifdef GPU and SKIPs otherwise.

#include "m3a.h"
#include "attention_layer.h"

#include <string.h>

#define KV_B     2     // batch (spec 14)
#define KV_E     8     // embed
#define KV_H     2     // heads
#define KV_VOCAB 16    // embedding vocab
#define KV_WAMP  1.0f  // weight fill amplitude (scores O(1), see header)

static const char *KV_WTMP = "obj/kvcache.weights";

// A deterministic token ID in [0, vocab): varied across positions and samples so
// the attention is not degenerate. Never equal to the ignore index (-1).
static int kv_token(int b, int t)
{
    return (int)(h_hash(0x4b56caelu + (uint32_t)(b*131 + t*17)) % (uint32_t)KV_VOCAB);
}

// Write a sequence cfg: [net] inputs=S, [embedding] seq=S, [attention] cache=cache.
// S = 1 and cache = 1 give the incremental net B; S > 1 and cache = 0 the batched
// net A. The attention's embed and seq are inferred from the embedding's output
// (parse_attention reads params.c / params.w), so no attention seq is written.
static void kv_write(const char *path, int S, int cache)
{
    char body[512];
    snprintf(body, sizeof body,
             "[net]\nbatch=%d\ninputs=%d\n\n"
             "[embedding]\nembed=%d\nvocab=%d\nseq=%d\n\n"
             "[attention]\nhead=%d\ncausal=1\nrope=1\ncache=%d\n",
             KV_B, S, KV_E, KV_VOCAB, S, KV_H, cache);
    FILE *f = fopen(path, "w");
    if(!f) error("kvcache: cannot write cfg");
    fputs(body, f);
    fclose(f);
}

// Parse net A (S tokens, cache=0), fill its embedding (vocab*embed) and attention
// (4*embed*embed) weights from the hash, forward it on `tokens` (sample-major,
// tokens[b*S + t]), and save the weights to KV_WTMP. *ref_out receives the
// attention's batched output (B, E, S). The caller frees the net, *ref_out and
// KV_WTMP.
static network *kv_build_a(int S, const int *tokens, float **ref_out)
{
    const char *path = "obj/kvcache.a.cfg";
    int b, t;
    kv_write(path, S, 0);
    gpu_index = -1;
    srand(1234);
    network *net = parse_network_cfg((char *)path);
    remove(path);
    h_fill(net->layers[0].weights, (size_t)KV_VOCAB*KV_E, 0xE4B0Du, KV_WAMP);
    h_fill(net->layers[1].weights, (size_t)4*KV_E*KV_E, 0xA77E0Du, KV_WAMP);
    for(b = 0; b < KV_B; ++b)
        for(t = 0; t < S; ++t)
            net->input[(size_t)b*S + t] = (float)tokens[b*S + t];
    forward_network(net);
    size_t n = (size_t)KV_B*KV_E*S;
    *ref_out = m3a_buf(n);
    memcpy(*ref_out, net->layers[1].output, n*sizeof(float));
    save_weights(net, (char *)KV_WTMP);
    return net;
}

// Parse net B (seq=1, cache=1), load net A's saved weights by tensor order, and
// reset the cache. The caller feeds tokens one step at a time with kv_step.
static network *kv_build_b(void)
{
    const char *path = "obj/kvcache.b.cfg";
    kv_write(path, 1, 1);
    gpu_index = -1;
    srand(999);                       // overwritten by load_weights
    network *net = parse_network_cfg((char *)path);
    remove(path);
    load_weights(net, (char *)KV_WTMP);
    reset_attention_cache(net);
    return net;
}

// Feed one token per sample to net B (net B's input is KV_B floats, input[b] = the
// token of sample b at this step), forward, and copy the attention's output
// (B, E, 1) into out.
static void kv_step(network *net, const int *token, float *out)
{
    int b;
    for(b = 0; b < KV_B; ++b) net->input[b] = (float)token[b];
    forward_network(net);
    memcpy(out, net->layers[1].output, (size_t)KV_B*KV_E*sizeof(float));
}

// ---------------------------------------------------------------- statement 14
static void kv_equiv(void)
{
    enum { S = 8 };                 // enum, not const int: a compile-time constant so
    int tokens[KV_B*S];             // the array is fixed-size (no VLA warning)
    int b, t, e;
    for(b = 0; b < KV_B; ++b)
        for(t = 0; t < S; ++t)
            tokens[b*S + t] = kv_token(b, t);

    float *ref = 0;
    network *A = kv_build_a(S, tokens, &ref);
    network *B = kv_build_b();

    // B's weights are A's, bit-equal: the save/load transferred every tensor
    int wok = memcmp(A->layers[0].weights, B->layers[0].weights,
                     (size_t)KV_VOCAB*KV_E*sizeof(float)) == 0
           && memcmp(A->layers[1].weights, B->layers[1].weights,
                     (size_t)4*KV_E*KV_E*sizeof(float)) == 0;
    M3A_CHECK(wok, "equiv", "B's weights are not bit-equal to A's after the load");

    // the batched output really varies across positions (causal attention: position
    // t attends to [0, t]), so the per-step equality below is not vacuous
    {
        double spread = 0;
        for(b = 0; b < KV_B; ++b)
            for(e = 0; e < KV_E; ++e)
                for(t = 1; t < S; ++t){
                    double d = fabs((double)ref[(size_t)b*KV_E*S + (size_t)e*S + t]
                                  -  (double)ref[(size_t)b*KV_E*S + (size_t)e*S]);
                    if(d > spread) spread = d;
                }
        M3A_CHECK(spread > 1e-3, "equiv",
                  "the batched output does not vary across positions (spread %g): the case is vacuous",
                  spread);
    }

    // feed one token per step; every step equals A at that position (1e-5)
    float bout[KV_B*KV_E];
    double worst = 0;
    int worst_t = -1;
    for(t = 0; t < S; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b) tk[b] = tokens[b*S + t];
        kv_step(B, tk, bout);
        for(b = 0; b < KV_B; ++b)
            for(e = 0; e < KV_E; ++e){
                double r = ref[(size_t)b*KV_E*S + (size_t)e*S + t];
                double err = fabs((double)bout[b*KV_E + e] - r) / fmax(1.0, fabs(r));
                if(err > worst){ worst = err; worst_t = t; }
            }
    }
    M3A_CHECK(worst <= 1e-5, "equiv",
              "the cached output differs from the batched one (worst %g at step %d)", worst, worst_t);

    free(ref);
    free_network(A);
    free_network(B);
    remove(KV_WTMP);
}// ---------------------------------------------------------------- statement 15
// Feed sequence 1 (8 tokens) through B, reset_attention_cache, feed sequence 2
// (5 tokens): every output equals the same on a fresh B that was never fed (1e-6).
// The un-reset run (sequence 2 right after sequence 1, cache_count left at 8)
// DIFFERS at the first step of sequence 2 -- the test asserts the difference, so
// the equality above is not vacuous. B1 (reset), B2 (fresh) and B3 (un-reset) all
// load the same weights from net A (S = 8).
static void kv_reset(void)
{
    enum { S1 = 8, S2 = 5 };
    int tok1[KV_B*S1], tok2[KV_B*S2];
    int b, t, e;
    for(b = 0; b < KV_B; ++b){
        for(t = 0; t < S1; ++t) tok1[b*S1 + t] = kv_token(b, t);
        for(t = 0; t < S2; ++t) tok2[b*S2 + t] = kv_token(b, t + S1);   // a different sequence
    }

    float *ref = 0;
    network *A = kv_build_a(S1, tok1, &ref);     // provides the weights file
    network *B1 = kv_build_b();
    network *B2 = kv_build_b();
    network *B3 = kv_build_b();

    // B1 and B3 take sequence 1 first; B2 stays fresh
    float o[KV_B*KV_E];
    for(t = 0; t < S1; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b) tk[b] = tok1[b*S1 + t];
        kv_step(B1, tk, o);
        kv_step(B3, tk, o);
    }
    reset_attention_cache(B1);                   // B2 and B3 are not reset

    // feed sequence 2 to all three in lockstep; B1 (reset) must equal B2 (fresh)
    double worst_reset = 0, d0 = 0;
    for(t = 0; t < S2; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b) tk[b] = tok2[b*S2 + t];
        float o1[KV_B*KV_E], o2[KV_B*KV_E], o3[KV_B*KV_E];
        kv_step(B1, tk, o1);
        kv_step(B2, tk, o2);
        kv_step(B3, tk, o3);
        for(b = 0; b < KV_B; ++b)
            for(e = 0; e < KV_E; ++e){
                size_t ix = (size_t)b*KV_E + e;
                double r = fabs((double)o2[e + b*KV_E]);
                double er = fabs((double)o1[ix] - (double)o2[ix]) / fmax(1.0, r);
                if(er > worst_reset) worst_reset = er;
                double ed = fabs((double)o3[ix] - (double)o2[ix]) / fmax(1.0, r);
                if(t == 0 && ed > d0) d0 = ed;   // the first step of sequence 2
            }
    }
    M3A_CHECK(worst_reset <= 1e-6, "reset",
              "after reset the outputs differ from a fresh B (worst %g)", worst_reset);
    M3A_CHECK(d0 > 1e-3, "reset",
              "the un-reset run does NOT differ at the first step of sequence 2 (diff %g): "
              "the reset equality above would be vacuous", d0);

    free(ref);
    free_network(A);
    free_network(B1);
    free_network(B2);
    free_network(B3);
    remove(KV_WTMP);
}

// ---------------------------------------------------------------- statement 16
// 17 tokens through B: the capacity doubles 1, 2, 4, 8, 16, 32 (D12, attn_cap_after
// grows only when the cache is full), every step equals the batched A (S = 17), and
// the ASan run is clean (free_layer frees the realloc'd cache, so no leak; the
// growth never writes past cache_cap, so no overflow). After 17 steps the count is
// 17 and the capacity 32.
static void kv_growth(void)
{
    enum { S = 17 };
    int tokens[KV_B*S];
    int b, t, e;
    for(b = 0; b < KV_B; ++b)
        for(t = 0; t < S; ++t)
            tokens[b*S + t] = kv_token(b, t);

    float *ref = 0;
    network *A = kv_build_a(S, tokens, &ref);
    network *B = kv_build_b();

    float bout[KV_B*KV_E];
    double worst = 0;
    int worst_t = -1;
    int count_ok = 1;
    for(t = 0; t < S; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b) tk[b] = tokens[b*S + t];
        kv_step(B, tk, bout);
        if(B->layers[1].cache_count != t + 1) count_ok = 0;   // the count advances by one
        for(b = 0; b < KV_B; ++b)
            for(e = 0; e < KV_E; ++e){
                double r = ref[(size_t)b*KV_E*S + (size_t)e*S + t];
                double err = fabs((double)bout[b*KV_E + e] - r) / fmax(1.0, fabs(r));
                if(err > worst){ worst = err; worst_t = t; }
            }
    }
    M3A_CHECK(count_ok, "growth", "the cache count did not advance by one per step");
    M3A_CHECK(worst <= 1e-5, "growth",
              "a step differs from the batched A over the growth (worst %g at step %d)", worst, worst_t);
    M3A_CHECK(B->layers[1].cache_cap == 32, "growth",
              "the capacity after 17 tokens is %d, expected 32 (1,2,4,8,16,32)", B->layers[1].cache_cap);

    free(ref);
    free_network(A);
    free_network(B);
    remove(KV_WTMP);
}// ---------------------------------------------------------------- statement 17
#ifdef GPU
// 14 and 15 on a GPU build, same-build comparison (both sides use the same device
// path), 1e-4. Net A (batched) and net B (cached) both run on device 0 and load
// the weights the CPU build filled and saved; the attention is on device (TF32),
// but A and B take the same device path, so the only difference is batched vs
// incremental. The input is pushed by forward_network_gpu (network.c:865) and the
// attention output is pulled from output_gpu.
static void kv_gpu(void)
{
    enum { S = 8, S2 = 5 };
    int tokens[KV_B*S], tok2[KV_B*S2];
    int b, t, e;
    for(b = 0; b < KV_B; ++b){
        for(t = 0; t < S; ++t)  tokens[b*S + t] = kv_token(b, t);
        for(t = 0; t < S2; ++t) tok2[b*S2 + t] = kv_token(b, t + S);
    }

    // the CPU build provides the filled weights file (kv_build_a saves KV_WTMP)
    float *ref_cpu = 0;
    network *Acpu = kv_build_a(S, tokens, &ref_cpu);
    free(ref_cpu);
    free_network(Acpu);

    const char *apath = "obj/kvcache.ga.cfg";
    const char *bpath = "obj/kvcache.gb.cfg";
    size_t n = (size_t)KV_B*KV_E*S;
    float *ag = m3a_buf(n);

    // ---- statement 14 on GPU: batched A vs cached B, every step, 1e-4
    kv_write(apath, S, 0);
    cuda_set_device(0);
    gpu_index = 0;
    srand(1234);
    network *Ag = parse_network_cfg((char *)apath);
    remove(apath);
    load_weights(Ag, (char *)KV_WTMP);
    for(b = 0; b < KV_B; ++b)
        for(t = 0; t < S; ++t)
            Ag->input[(size_t)b*S + t] = (float)tokens[b*S + t];
    forward_network(Ag);
    cuda_pull_array(Ag->layers[1].output_gpu, ag, n);

    kv_write(bpath, 1, 1);
    gpu_index = 0;
    srand(999);
    network *Bg = parse_network_cfg((char *)bpath);
    remove(bpath);
    load_weights(Bg, (char *)KV_WTMP);
    reset_attention_cache(Bg);

    float *bg = m3a_buf((size_t)KV_B*KV_E);
    double worst = 0;
    for(t = 0; t < S; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b){ tk[b] = tokens[b*S + t]; Bg->input[b] = (float)tk[b]; }
        forward_network(Bg);
        cuda_pull_array(Bg->layers[1].output_gpu, bg, (size_t)KV_B*KV_E);
        for(b = 0; b < KV_B; ++b)
            for(e = 0; e < KV_E; ++e){
                double r = ag[(size_t)b*KV_E*S + (size_t)e*S + t];
                double err = fabs((double)bg[b*KV_E + e] - r) / fmax(1.0, fabs(r));
                if(err > worst || err != err) worst = err;
            }
    }
    M3A_CHECK(worst <= 1e-4, "gpu",
              "the GPU cached output differs from the GPU batched one (worst %g)", worst);

    // ---- statement 15 on GPU: reset vs fresh (1e-4), and the un-reset run differs
    // B1: sequence S, reset, sequence S2.  B2: fresh, sequence S2.  B3: sequence S
    // then sequence S2 with no reset. B1 == B2; B3 differs from B2 at the first
    // step of sequence S2.
    // One cfg write feeds all three parses and the file is removed only after
    // the last one: parse_network_cfg ends in file_error, which prints
    // "Couldn't open file" and exit(0)s -- parsing a removed cfg would end the
    // test silently with rc 0 and skip every check below without a word.
    network *B1 = 0, *B2 = 0, *B3 = 0;
    kv_write(bpath, 1, 1);
    gpu_index = 0;
    B1 = parse_network_cfg((char *)bpath);
    gpu_index = 0;
    B2 = parse_network_cfg((char *)bpath);
    gpu_index = 0;
    B3 = parse_network_cfg((char *)bpath);
    remove(bpath);
    load_weights(B1, (char *)KV_WTMP); reset_attention_cache(B1);
    load_weights(B2, (char *)KV_WTMP); reset_attention_cache(B2);
    load_weights(B3, (char *)KV_WTMP); reset_attention_cache(B3);

    float o1[KV_B*KV_E], o2[KV_B*KV_E], o3[KV_B*KV_E];
    for(t = 0; t < S; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b) tk[b] = tokens[b*S + t];
        for(b = 0; b < KV_B; ++b){ B1->input[b] = (float)tk[b]; B3->input[b] = (float)tk[b]; }
        forward_network(B1); forward_network(B3);   // B2 stays fresh
    }
    reset_attention_cache(B1);

    double worst_reset = 0, d0 = 0;
    for(t = 0; t < S2; ++t){
        int tk[KV_B];
        for(b = 0; b < KV_B; ++b){ tk[b] = tok2[b*S2 + t]; B1->input[b] = (float)tk[b];
                                   B2->input[b] = (float)tk[b]; B3->input[b] = (float)tk[b]; }
        forward_network(B1); forward_network(B2); forward_network(B3);
        cuda_pull_array(B1->layers[1].output_gpu, o1, (size_t)KV_B*KV_E);
        cuda_pull_array(B2->layers[1].output_gpu, o2, (size_t)KV_B*KV_E);
        cuda_pull_array(B3->layers[1].output_gpu, o3, (size_t)KV_B*KV_E);
        for(b = 0; b < KV_B; ++b)
            for(e = 0; e < KV_E; ++e){
                size_t ix = (size_t)b*KV_E + e;
                double r = fmax(1.0, fabs((double)o2[ix]));
                double er = fabs((double)o1[ix] - (double)o2[ix]) / r;
                if(er > worst_reset) worst_reset = er;
                if(t == 0){
                    double ed = fabs((double)o3[ix] - (double)o2[ix]) / r;
                    if(ed > d0) d0 = ed;
                }
            }
    }
    M3A_CHECK(worst_reset <= 1e-4, "gpu",
              "after reset the GPU outputs differ from a fresh B (worst %g)", worst_reset);
    M3A_CHECK(d0 > 1e-3, "gpu",
              "the un-reset GPU run does not differ at the first step (diff %g): vacuous", d0);

    free(ag); free(bg);
    free_network(Bg); free_network(B1); free_network(B2); free_network(B3);
    remove(KV_WTMP);
    gpu_index = -1;
}
#endif

// ---------------------------------------------------------------- main
int main(void)
{
    gpu_index = -1;   // the CPU nets; no CUDA call before any fork (none here)

    printf("equiv (statement 14)\n");
    kv_equiv();

    printf("reset (statement 15)\n");
    kv_reset();

    printf("growth (statement 16)\n");
    kv_growth();

#ifdef GPU
    printf("gpu (statement 17)\n");
    kv_gpu();
#else
    printf("gpu rows: SKIP (CPU build)\n");
#endif

    return m3a_end("kvcache");
}