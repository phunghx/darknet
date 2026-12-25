// tests/tokload.c -- spec .planmcp/spec-m3b-tokenizer-lm.md statements 13-20: the flat id reader, the
// batch packer (by hand and on a parsed two-[xent] net), the LM layer walk and the greedy KV-cache
// generation core (against the test's own greedy loop on a full-sequence net, its state, ties, refusals).
//
// The oracles share no code with src/tokenizer.c: the pack values are written out by hand below; the
// cross-entropy of statement 15 is computed in double from the [embedding] weight rows the test looks up
// itself; the generation oracle runs a cache=0 net over the growing sequence padded with 0 and reads the
// logits at v*S + (len-1). Every cfg and input is written to obj/ at run time; the nets run on the CPU.
// A failed check prints "FAIL <name>:"; the last line is "tokload: PASS (N checks)" only without failure,
// and an atexit guard turns an early exit (file_error exits 0) into FAIL plus _exit(1).
#include "m3a.h"
#include "tokenizer.h"

#include <math.h>
#include <string.h>

static const char *cur = "start";
static int finished;

static void bail(void)
{
    if(!finished){
        printf("FAIL %s: the program exited before the end\n", cur);
        fflush(stdout);
        _exit(1);
    }
}

#define CHECK(cond, ...) M3A_CHECK(cond, cur, __VA_ARGS__)
#define D "obj/tokload."

static void wstr(const char *path, const char *s)
{
    FILE *f = fopen(path, "wb");
    if(!f){
        printf("FAIL %s: cannot write %s\n", cur, path);
        exit(2);
    }
    fwrite(s, 1, strlen(s), f);
    fclose(f);
}

static void wbytes(const char *path, const char *s, size_t n)
{
    FILE *f = fopen(path, "wb");
    if(!f){
        printf("FAIL %s: cannot write %s\n", cur, path);
        exit(2);
    }
    fwrite(s, 1, n, f);
    fclose(f);
}

static network *parse_body(const char *body)
{
    network *net;
    wstr(D "net.cfg", body);
    net = parse_network_cfg(D "net.cfg");
    remove(D "net.cfg");
    return net;
}

// ------------------------------------------------------------------ statement 13: read_ids

static void read_is(const char *body, size_t len, int bound, const int *want, size_t nw, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    int *ids = 0;
    size_t n = 99, i;
    int ok;
    wbytes(D "ids.txt", body, len);
    ok = !tok_read_ids(D "ids.txt", bound, &ids, &n, err);
    CHECK(ok, "%s: refused: %s", what, err);
    if(ok){
        int same = n == nw;
        for(i = 0; same && i < n; ++i) if(ids[i] != want[i]) same = 0;
        CHECK(same, "%s: %zu ids read, want %zu (or the values differ)", what, n, nw);
        CHECK(nw > 0 || ids == 0, "%s: no ids but a non-NULL array", what);
    }
    free(ids);
}

static void read_refused(const char *body, int bound, const char *want, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    int *ids = (int *)err;
    size_t n = 99;
    int rc;
    wstr(D "ids.txt", body);
    rc = tok_read_ids(D "ids.txt", bound, &ids, &n, err);
    CHECK(rc == -1, "%s: returned %d", what, rc);
    CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    CHECK(ids == 0 && n == 0, "%s: an output came back on a refusal", what);
}

static void stmt13_read_ids(void)
{
    static const char mixed[] = "  1\n2\t3\r\n\n 4 \x0b\x0c" "5";
    static const int w1[] = {1, 2, 3, 4, 5}, w2[] = {7, 0}, w3[] = {0, 15};
    char err[TOK_ERR_LEN] = "", want[600];
    int *ids = 0;
    size_t n = 0;
    cur = "read_ids";
    read_is(mixed, sizeof mixed - 1, 16, w1, 5, "mixed whitespace");
    read_is("007 -0", 6, 16, w2, 2, "007 -0");
    read_refused("1,2", 16, "tokens: byte 0: not an integer", "1,2");
    read_refused("3 +1", 16, "tokens: byte 2: not an integer", "3 +1");
    read_refused("3 1.5", 16, "tokens: byte 2: not an integer", "3 1.5");
    read_refused("3 1234567890", 16, "tokens: byte 2: not an integer", "3 1234567890");
    read_refused("3 -", 16, "tokens: byte 2: not an integer", "3 -");
    read_refused("3 -1", 16, "tokens: bad token id -1 at position 1: outside [0, 16)", "3 -1");
    read_refused("16", 16, "tokens: bad token id 16 at position 0: outside [0, 16)", "16");
    read_is("0 15", 4, 16, w3, 2, "0 15");
    read_is("", 0, 16, 0, 0, "empty");
    read_is(" \n\t", 3, 16, 0, 0, "blank");
    remove(D "missing.txt");
    ids = (int *)err;
    CHECK(tok_read_ids(D "missing.txt", 16, &ids, &n, err) == -1, "a missing path was not refused");
    snprintf(want, sizeof want, "cannot open %s", D "missing.txt");
    CHECK(strcmp(err, want) == 0, "missing: \"%s\", want \"%s\"", err, want);
    remove(D "ids.txt");
}

// ------------------------------------------------------------------ statement 14: pack_hand

static void stmt14_pack_hand(void)
{
    static const int ids[] = {10, 11, 12, 13, 14};
    float input[6], truth[14];
    size_t c = 0;
    int i, ok;
    char err[TOK_ERR_LEN] = "";
    cur = "pack_hand";
    // B 2, S 3, stride 7, offset 2, sentinel -7.
    // Call 1, c = 0: row 0 input ids[0..2] = 10 11 12, truth[2..4] = ids[1..3] = 11 12 13; c = 3:
    //   row 1 input ids[3], ids[4], ids[5%5=0] = 13 14 10, truth[7+2..7+4] = ids[4], ids[0], ids[1] = 14 10 11;
    //   c = 6 % 5 = 1.
    static const float in1[] = {10, 11, 12, 13, 14, 10};
    static const float in2[] = {11, 12, 13, 14, 10, 11};   // call 2 from c = 1: 11 12 13 | 14 10 11
    for(i = 0; i < 14; ++i) truth[i] = -7;
    ok = !tok_pack(ids, 5, &c, 2, 3, input, truth, 7, 2, err);
    CHECK(ok, "call 1 refused: %s", err);
    for(i = 0; i < 6; ++i) CHECK(input[i] == in1[i], "call 1: input[%d] = %g, want %g", i, input[i], in1[i]);
    {
        static const float t1[14] = {-7, -7, 11, 12, 13, -7, -7, -7, -7, 14, 10, 11, -7, -7};
        for(i = 0; i < 14; ++i) CHECK(truth[i] == t1[i], "call 1: truth[%d] = %g, want %g", i, truth[i], t1[i]);
    }
    CHECK(c == 1, "call 1: cursor %zu, want 1", c);
    ok = !tok_pack(ids, 5, &c, 2, 3, input, truth, 7, 2, err);
    CHECK(ok, "call 2 refused: %s", err);
    for(i = 0; i < 6; ++i) CHECK(input[i] == in2[i], "call 2: input[%d] = %g, want %g", i, input[i], in2[i]);
    {
        // call 2: truth[2..4] = ids[2..4] = 12 13 14; truth[9..11] = ids[0..2] = 10 11 12; cursor (4+3)%5 = 2
        static const float t2[14] = {-7, -7, 12, 13, 14, -7, -7, -7, -7, 10, 11, 12, -7, -7};
        for(i = 0; i < 14; ++i) CHECK(truth[i] == t2[i], "call 2: truth[%d] = %g, want %g", i, truth[i], t2[i]);
    }
    CHECK(c == 2, "call 2: cursor %zu, want 2", c);
    // cursor 7 acts as 7 % 5 = 2: the call-2 values again (from c = 2: 12 13 14 | 10 11 12)
    {
        static const float in3[] = {12, 13, 14, 10, 11, 12};
        c = 7;
        for(i = 0; i < 14; ++i) truth[i] = -7;
        ok = !tok_pack(ids, 5, &c, 2, 3, input, truth, 7, 2, err);
        for(i = 0; i < 6; ++i) CHECK(ok && input[i] == in3[i], "cursor 7: input[%d] = %g, want %g", i, input[i], in3[i]);
        CHECK(truth[2] == 13 && truth[3] == 14 && truth[4] == 10 && truth[9] == 11 && truth[10] == 12 && truth[11] == 13,
              "cursor 7: the truth is not the cursor-2 truth");
        CHECK(c == (2 + 6) % 5, "cursor 7: cursor %zu, want 3", c);
    }
    // n = 1: every entry is that id
    {
        static const int one[] = {4};
        float in[3], tr[3];
        c = 0;
        ok = !tok_pack(one, 1, &c, 1, 3, in, tr, 3, 0, err);
        CHECK(ok && in[0] == 4 && in[1] == 4 && in[2] == 4 && tr[0] == 4 && tr[1] == 4 && tr[2] == 4, "n = 1: not all 4");
    }
    // n = 0
    err[0] = 0;
    CHECK(tok_pack(ids, 0, &c, 2, 3, input, truth, 7, 2, err) == -1, "n = 0 was not refused");
    CHECK(strcmp(err, "tokens: the stream is empty") == 0, "n = 0: \"%s\"", err);
}

// ------------------------------------------------------------------ statement 15: pack_net

static void stmt15_pack_net(void)
{
    // ids over vocab 5; B 2, S 4: row 0 inputs ids[0..3], targets ids[1..4]; row 1 inputs ids[4..7],
    // targets ids[5..8]
    static const int ids[] = {0, 3, 1, 4, 2, 2, 0, 1, 3};
    network *net;
    size_t c = 0;
    int b, t, v, ok = 1;
    char err[TOK_ERR_LEN] = "";
    cur = "pack_net";
    srand(15);
    net = parse_body("[net]\nbatch=2\ninputs=4\n\n[embedding]\nembed=5\nvocab=5\nseq=4\n\n[xent]\ntruth_block=0\n\n[xent]\ntruth_block=1\n");
    CHECK(net->layers[2].truth_stride == 8 && net->layers[2].truth_offset == 4,
          "layer 2: stride %d offset %d, want 8 and 4", net->layers[2].truth_stride, net->layers[2].truth_offset);
    for(b = 0; b < 16; ++b) net->truth[b] = -1;    // block 0 sentinels: the ignore id
    ok = !tok_pack(ids, 9, &c, 2, 4, net->input, net->truth, 8, 4, err);
    CHECK(ok, "refused: %s", err);
    for(b = 0; b < 2; ++b){
        for(t = 0; t < 4; ++t){
            CHECK(net->input[b*4 + t] == ids[b*4 + t], "input[%d] = %g, want %d", b*4 + t, net->input[b*4 + t], ids[b*4 + t]);
            CHECK(net->truth[b*8 + t] == -1, "block 0 truth[%d] = %g was written", b*8 + t, net->truth[b*8 + t]);
            CHECK(net->truth[b*8 + 4 + t] == ids[b*4 + t + 1], "block 1 truth[%d] = %g, want %d", b*8 + 4 + t, net->truth[b*8 + 4 + t], ids[b*4 + t + 1]);
        }
    }
    gpu_index = -1;
    forward_network(net);
    // the oracle: layer 2's logits are the embedding rows of the inputs (layer 1 passes them through);
    // logit(b, v, t) = W[in(b,t)*5 + v]
    {
        const float *W = net->layers[0].weights;
        double sum = 0;
        for(b = 0; b < 2; ++b){
            for(t = 0; t < 4; ++t){
                int in = ids[b*4 + t], tg = ids[b*4 + t + 1];
                double m = W[in*5], s = 0;
                for(v = 1; v < 5; ++v) if(W[in*5 + v] > m) m = W[in*5 + v];
                for(v = 0; v < 5; ++v) s += exp(W[in*5 + v] - m);
                sum += m + log(s) - W[in*5 + tg];
            }
        }
        sum /= 8;
        double got = net->layers[2].cost[0];
        printf("pack_net: layer 2 cost %.8f, oracle %.8f\n", got, sum);
        CHECK(fabs(got - sum) <= 1e-4*fabs(sum), "layer 2 cost %.8f, oracle %.8f (1e-4 relative)", got, sum);
    }
    free_network(net);
}

// ------------------------------------------------------------------ the statement-22 net shape

// The overfit_lm shape (M3a statement 23): 0 [embedding] embed 8 vocab 16 seq S; block 1 = 1 [attention]
// 2 [shortcut] 3 [layernorm] 4-5 [convolutional] 6 [shortcut]; block 2 = 7-12 the same; 13 the head
// [convolutional] filters 16; 14 [xent].
static void lm_cfg(char *out, size_t cap, int batch, int S, int cache1, int cache2)
{
    snprintf(out, cap,
        "[net]\nbatch=%d\ninputs=%d\nadamw=1\nlearning_rate=0.01\ndecay=0\nsubdivisions=1\n\n"
        "[embedding]\nembed=8\nvocab=16\nseq=%d\n\n"
        "[attention]\nhead=2\ncausal=1\nrope=1\ncache=%d\n\n"
        "[shortcut]\nfrom=0\n\n[layernorm]\n\n"
        "[convolutional]\nfilters=32\nsize=1\npad=0\nactivation=gelu\nbatch_normalize=0\n\n"
        "[convolutional]\nfilters=8\nsize=1\npad=0\nactivation=linear\nbatch_normalize=0\n\n"
        "[shortcut]\nfrom=2\n\n"
        "[attention]\nhead=2\ncausal=1\nrope=1\ncache=%d\n\n"
        "[shortcut]\nfrom=6\n\n[layernorm]\n\n"
        "[convolutional]\nfilters=32\nsize=1\npad=0\nactivation=gelu\nbatch_normalize=0\n\n"
        "[convolutional]\nfilters=8\nsize=1\npad=0\nactivation=linear\nbatch_normalize=0\n\n"
        "[shortcut]\nfrom=8\n\n"
        "[convolutional]\nfilters=16\nsize=1\npad=0\nactivation=linear\nbatch_normalize=0\n\n"
        "[xent]\n",
        batch, S, S, cache1, cache2);
}

static network *lm_net(int batch, int S, int cache1, int cache2)
{
    char body[4096];
    lm_cfg(body, sizeof body, batch, S, cache1, cache2);
    return parse_body(body);
}

// ------------------------------------------------------------------ statement 16: lm_layers

static void walk_refused(const char *body, const char *want, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    int e = -9, x = -9, rc;
    network *net = parse_body(body);
    rc = tok_lm_layers(net, &e, &x, err);
    CHECK(rc == -1, "%s: returned %d", what, rc);
    CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    free_network(net);
}

static void stmt16_lm_layers(void)
{
    char err[TOK_ERR_LEN] = "";
    int e = -9, x = -9;
    network *net;
    cur = "lm_layers";
    net = lm_net(1, 8, 0, 0);
    CHECK(tok_lm_layers(net, &e, &x, err) == 0, "the statement-22 net was refused: %s", err);
    CHECK(e == 0 && x == 14, "emb %d xent %d, want 0 and 14", e, x);
    free_network(net);
    walk_refused("[net]\nbatch=1\nheight=1\nwidth=4\nchannels=5\ninputs=20\n\n[xent]\n",
                 "the net has 0 [embedding] layers, needs 1", "xent only");
    walk_refused("[net]\nbatch=1\ninputs=4\n\n[embedding]\nembed=1\nvocab=5\nseq=4\n\n[embedding]\nembed=5\nvocab=5\nseq=4\n\n[xent]\n",
                 "the net has 2 [embedding] layers, needs 1", "two embeddings");
    walk_refused("[net]\nbatch=1\ninputs=4\n\n[connected]\noutput=4\nactivation=linear\n\n[embedding]\nembed=5\nvocab=5\nseq=4\n\n[xent]\n",
                 "layer 0 is not [embedding]", "layer 0 connected");
    walk_refused("[net]\nbatch=1\ninputs=4\n\n[embedding]\nembed=5\nvocab=5\nseq=4\n",
                 "the net has 0 [xent] layers, needs 1", "embedding only");
    walk_refused("[net]\nbatch=1\ninputs=4\n\n[embedding]\nembed=5\nvocab=5\nseq=4\n\n[xent]\ntruth_block=0\n\n[xent]\ntruth_block=1\n",
                 "the net has 2 [xent] layers, needs 1", "two xents");
    walk_refused("[net]\nbatch=1\ninputs=4\n\n[embedding]\nembed=6\nvocab=5\nseq=4\n\n[xent]\n",
                 "[xent] has 6 classes, [embedding] vocab is 5", "embed 6 vocab 5");
    // a 1x1 stride-2 convolution halves the width: (4 - 1)/2 + 1 = 2 targets per row
    walk_refused("[net]\nbatch=1\ninputs=4\n\n[embedding]\nembed=5\nvocab=5\nseq=4\n\n"
                 "[convolutional]\nfilters=5\nsize=1\nstride=2\npad=0\nactivation=linear\nbatch_normalize=0\n\n[xent]\n",
                 "[xent] reads 2 targets per row, [embedding] seq is 4", "stride 2");
}

// ------------------------------------------------------------------ statements 17-20: generation

#define G_S 12
#define G_M 3
#define G_NEW 9

static int attn_counts_all(const network *net, int want)
{
    int i, ok = 1;
    for(i = 0; i < net->n; ++i) if(net->layers[i].type == ATTENTION && net->layers[i].cache_count != want) ok = 0;
    return ok;
}

// The oracle: the cache=0 net over the growing sequence padded with 0; the logits at v*S + (len-1); the
// first maximum wins. Returns the smallest top-two margin; with verbose set, prints each step's margin and
// fails with `tie` below 1e-4.
static double oracle_generate(network *snet, const int *prompt, int m, int max_new, int *out, int verbose)
{
    double minmargin = 1e30;
    int seq[G_S], len = m, k, t, v;
    for(t = 0; t < m; ++t) seq[t] = prompt[t];
    snet->train = 0;
    for(k = 0; k < max_new; ++k){
        for(t = 0; t < G_S; ++t){
            snet->input[t] = (float)(t < len ? seq[t] : 0);
            snet->truth[t] = -1;
        }
        forward_network(snet);
        const float *lg = snet->layers[14].output;
        int best = 0, second = -1;
        for(v = 1; v < 16; ++v) if(lg[v*G_S + len - 1] > lg[best*G_S + len - 1]) best = v;
        for(v = 0; v < 16; ++v){
            if(v == best) continue;
            if(second < 0 || lg[v*G_S + len - 1] > lg[second*G_S + len - 1]) second = v;
        }
        double margin = (double)lg[best*G_S + len - 1] - lg[second*G_S + len - 1];
        if(margin < minmargin) minmargin = margin;
        if(verbose){
            printf("generate_oracle: step %d argmax %d margin %.6g\n", k, best, margin);
            CHECK(margin >= 1e-4, "tie: step %d top-two margin %.3g below 1e-4", k, margin);
        }
        out[k] = best;
        if(len < G_S) seq[len++] = best;
    }
    return minmargin;
}

static int distinct_ids(const int *a, int n)
{
    int i, j, d = 0;
    for(i = 0; i < n; ++i){
        for(j = 0; j < i && a[j] != a[i]; ++j);
        if(j == i) ++d;
    }
    return d;
}

static void stmt17_20_generate(void)
{
    static const int prompt[G_M] = {3, 9, 4};
    int want[G_NEW], got[G_NEW], again[G_NEW], i, k, ok;
    char err[TOK_ERR_LEN] = "";
    network *snet, *gen;

    // ---- 17 generate_oracle
    cur = "generate_oracle";
    // A random-init net can argmax the same id at every step (srand 1234 gives 0 nine times), and then the
    // comparison cannot see what the feed loop feeds. Take the first seed from 1234 whose oracle gives at least
    // 4 distinct ids, starts with a non-zero id, and has every top-two margin >= 1e-4 (review finding, amended 17).
    {
        int seed;
        snet = 0;
        for(seed = 1234; seed < 1234 + 256; ++seed){
            srand(seed);
            snet = lm_net(1, G_S, 0, 0);
            // GPT-2's init (0.02) makes Q.K ~ 0: the attention is uniform, so the last position averages its prefix
            // and the prompt order cannot be seen. Scale the [attention] weights to std 0.5 so it can.
            for(i = 0; i < snet->n; ++i){
                layer *a = &snet->layers[i];
                int w;
                if(a->type == ATTENTION) for(w = 0; w < a->nweights; ++w) a->weights[w] *= 25;
            }
            if(oracle_generate(snet, prompt, G_M, G_NEW, want, 0) >= 1e-4 && distinct_ids(want, G_NEW) >= 4 && want[0] != 0) break;
            free_network(snet);
            snet = 0;
        }
        CHECK(snet != 0, "no seed in [1234, 1490) gives a varied, tie-free oracle");
        if(!snet) return;
        printf("generate_oracle: seed %d, %d distinct ids\n", seed, distinct_ids(want, G_NEW));
    }
    save_weights(snet, D "gen.weights");
    oracle_generate(snet, prompt, G_M, G_NEW, want, 1);
    gen = lm_net(1, 1, 1, 1);
    load_weights(gen, D "gen.weights");
    ok = !tok_generate(gen, prompt, G_M, G_NEW, got, err);
    CHECK(ok, "tok_generate refused: %s", err);
    {
        int same = ok;
        for(i = 0; same && i < G_NEW; ++i) if(got[i] != want[i]) same = 0;
        if(!same){
            printf("  module:");
            for(i = 0; i < G_NEW; ++i) printf(" %d", got[i]);
            printf("\n  oracle:");
            for(i = 0; i < G_NEW; ++i) printf(" %d", want[i]);
            printf("\n");
        }
        CHECK(same, "tok_generate differs from the oracle's greedy loop (above)");
        // At random init the next id depends almost only on the last id, so equal ids cannot show a feed loop that
        // gets the earlier context wrong (the first two prompt ids swapped). The last step's logits can: the
        // module's [xent] output after its last feed (position m + max_new - 2 = 10) against the oracle's last
        // forward read at len - 1 = 10.
        {
            double worst = 0, d;
            for(i = 0; i < 16; ++i){
                d = fabs((double)gen->layers[14].output[i] - snet->layers[14].output[i*G_S + G_M + G_NEW - 2]);
                if(d > worst) worst = d;
            }
            printf("generate_oracle: last-step logits, max |module - oracle| %.3g, bound 1e-4\n", worst);
            CHECK(ok && worst <= 1e-4, "last-step logits differ from the oracle's by %.3g (bound 1e-4)", worst);
        }
    }

    // ---- 18 generate_state: m + max_new - 1 = 3 + 9 - 1 = 11 cached positions
    cur = "generate_state";
    CHECK(attn_counts_all(gen, G_M + G_NEW - 1), "cache_count is not %d on every [attention] (layer 1: %d)", G_M + G_NEW - 1, gen->layers[1].cache_count);
    ok = !tok_generate(gen, prompt, G_M, G_NEW, again, err);
    for(i = 0; i < G_NEW; ++i) CHECK(ok && again[i] == got[i], "second call: id %d = %d, the first call %d", i, again[i], got[i]);
    CHECK(attn_counts_all(gen, G_M + G_NEW - 1), "second call: cache_count is not %d", G_M + G_NEW - 1);
    for(k = 0; k < 5; ++k){
        gen->input[0] = (float)((7*k + 2) % 16);
        forward_network(gen);
    }
    CHECK(attn_counts_all(gen, G_M + G_NEW - 1 + 5), "the polluting forwards did not grow the cache");
    ok = !tok_generate(gen, prompt, G_M, G_NEW, again, err);
    for(i = 0; i < G_NEW; ++i) CHECK(ok && again[i] == got[i], "after pollution: id %d = %d, fresh %d", i, again[i], got[i]);
    CHECK(attn_counts_all(gen, G_M + G_NEW - 1), "after pollution: cache_count is not %d", G_M + G_NEW - 1);

    // ---- 19 generate_ties: the head (layer 13) zeroed: every logit is 0, the lowest id wins
    cur = "generate_ties";
    {
        layer *h = &gen->layers[13];
        memset(h->weights, 0, (size_t)h->nweights*sizeof(float));
        memset(h->biases, 0, (size_t)h->n*sizeof(float));
        ok = !tok_generate(gen, prompt, G_M, G_NEW, again, err);
        CHECK(ok, "refused: %s", err);
        for(i = 0; i < G_NEW; ++i) CHECK(ok && again[i] == 0, "id %d = %d, want 0", i, again[i]);
    }
    free_network(gen);
    free_network(snet);
    remove(D "gen.weights");

    // ---- 20 generate_refused
    cur = "generate_refused";
    {
        struct { network *net; const int *p; size_t m; int max_new; const char *want; } tab[5];
        tab[0].net = lm_net(1, 8, 1, 1);  tab[0].p = prompt; tab[0].m = 3; tab[0].max_new = 2; tab[0].want = "generate: the cfg needs inputs=1, has 8";
        tab[1].net = lm_net(2, 1, 1, 1);  tab[1].p = prompt; tab[1].m = 3; tab[1].max_new = 2; tab[1].want = "generate: the cfg needs batch=1, has 2";
        tab[2].net = lm_net(1, 1, 1, 0);  tab[2].p = prompt; tab[2].m = 3; tab[2].max_new = 2; tab[2].want = "generate: layer 7 [attention] needs cache=1";
        tab[3].net = lm_net(1, 1, 1, 1);  tab[3].p = prompt; tab[3].m = 0; tab[3].max_new = 2; tab[3].want = "generate: the prompt is empty";
        tab[4].net = lm_net(1, 1, 1, 1);  tab[4].p = prompt; tab[4].m = 3; tab[4].max_new = 0; tab[4].want = "generate: max_new must be at least 1";
        for(i = 0; i < 5; ++i){
            err[0] = 0;
            int rc = tok_generate(tab[i].net, tab[i].p, tab[i].m, tab[i].max_new, got, err);
            CHECK(rc == -1, "case %d: returned %d", i, rc);
            CHECK(strcmp(err, tab[i].want) == 0, "case %d: message \"%s\", want \"%s\"", i, err, tab[i].want);
            CHECK(attn_counts_all(tab[i].net, 0), "case %d: a cache_count moved", i);
            free_network(tab[i].net);
        }
    }
}

int main(void)
{
    atexit(bail);
    gpu_index = -1;
    stmt13_read_ids();
    stmt14_pack_hand();
    stmt15_pack_net();
    stmt16_lm_layers();
    stmt17_20_generate();
    finished = 1;
    return m3a_end("tokload");
}
