// darknet lm encode|decode|train|valid|generate (M3b, .planmcp/spec-m3b-tokenizer-lm.md section 2).
//
// Exit status (D2): 0 on success; 1 after "lm: <message>" on stderr; 2 after a usage line. Nothing goes to
// stdout except valid's three lines and generate's ids, and no output file is created on a refusal.
// Order of checks (section 2): positionals; generate's max_new; the cfg probe, then the weights probe
// (valid/generate; train only probes for existence); parse/load; tok_lm_layers; the stream read with the
// [embedding]'s vocab as bound; the empty check; the subcommand's own checks.
#include "darknet.h"
#include "tokenizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void lm_fail(const char *msg)
{
    fprintf(stderr, "lm: %s\n", msg);
    exit(1);
}

static void lm_usage(const char *bin, const char *rest)
{
    fprintf(stderr, "usage: %s lm %s\n", bin, rest);
    exit(2);
}

// The positional arguments from argv[first] on: the non-NULL ones (find_arg deletes arguments and leaves
// NULLs without lowering argc, spec F1). At most max are stored; the count is returned.
static int lm_positionals(int argc, char **argv, int first, char **pos, int max)
{
    int i, n = 0;
    for(i = first; i < argc; ++i){
        if(!argv[i]) continue;
        if(n < max) pos[n] = argv[i];
        ++n;
    }
    return n;
}

static void lm_probe(const char *path, const char *mode)
{
    char err[TOK_ERR_LEN];
    FILE *f = fopen(path, mode);
    if(!f){
        snprintf(err, sizeof err, "cannot open %s", path);
        lm_fail(err);
    }
    fclose(f);
}

static int lm_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if(!f) return 0;
    fclose(f);
    return 1;
}

// The whole file (any size); exits with "lm: cannot open <path>".
static unsigned char *lm_slurp(const char *path, size_t *len)
{
    char err[TOK_ERR_LEN];
    FILE *f = fopen(path, "rb");
    unsigned char *buf = 0;
    size_t cap = 0, n = 0, got;
    if(!f){
        snprintf(err, sizeof err, "cannot open %s", path);
        lm_fail(err);
    }
    for(;;){
        if(n == cap){
            cap = cap ? 2*cap : 65536;
            buf = realloc(buf, cap);
            if(!buf) lm_fail("out of memory");
        }
        got = fread(buf + n, 1, cap - n, f);
        n += got;
        if(got == 0) break;
    }
    fclose(f);
    *len = n;
    return buf;
}

static void lm_cannot_write(const char *path)
{
    char err[TOK_ERR_LEN];
    snprintf(err, sizeof err, "cannot write %s", path);
    lm_fail(err);
}

static tokenizer *lm_tokenizer(const char *vocab, const char *merges)
{
    char err[TOK_ERR_LEN];
    tokenizer *t = tok_load(vocab, merges, err);
    if(!t) lm_fail(err);
    return t;
}

// lm encode <vocab.json> <merges.txt> <input.txt> <out.tokens>: the ids joined by single spaces plus one LF (D8)
static void lm_encode(char **pos)
{
    char err[TOK_ERR_LEN];
    tokenizer *t = lm_tokenizer(pos[0], pos[1]);
    size_t len = 0, n = 0, i;
    unsigned char *text = lm_slurp(pos[2], &len);
    int *ids = 0;
    FILE *f;
    if(tok_encode(t, text, len, &ids, &n, err)) lm_fail(err);
    f = fopen(pos[3], "wb");
    if(!f) lm_cannot_write(pos[3]);
    for(i = 0; i < n; ++i){
        if(fprintf(f, i ? " %d" : "%d", ids[i]) < 0) lm_cannot_write(pos[3]);
    }
    if(fputc('\n', f) == EOF) lm_cannot_write(pos[3]);
    if(fclose(f) != 0) lm_cannot_write(pos[3]);
    free(ids);
    free(text);
    tok_free(t);
}

// lm decode <vocab.json> <merges.txt> <in.tokens> <out.text>: the raw bytes
static void lm_decode(char **pos)
{
    char err[TOK_ERR_LEN];
    tokenizer *t = lm_tokenizer(pos[0], pos[1]);
    int *ids = 0;
    size_t n = 0, len = 0;
    unsigned char *text = 0;
    FILE *f;
    if(tok_read_ids(pos[2], tok_vocab_size(t), &ids, &n, err)) lm_fail(err);
    if(tok_decode(t, ids, n, &text, &len, err)) lm_fail(err);
    f = fopen(pos[3], "wb");
    if(!f) lm_cannot_write(pos[3]);
    if(len && fwrite(text, 1, len, f) != len) lm_cannot_write(pos[3]);
    if(fclose(f) != 0) lm_cannot_write(pos[3]);
    free(text);
    free(ids);
    tok_free(t);
}

// The steps shared by train, valid and generate after the probes and the load: the layer walk, the
// stream read with the [embedding]'s vocab as bound, and the empty check.
static int *lm_stream(network *net, const char *path, size_t *n, int *emb, int *xent)
{
    char err[TOK_ERR_LEN];
    int *ids = 0;
    if(tok_lm_layers(net, emb, xent, err)) lm_fail(err);
    if(tok_read_ids(path, net->layers[*emb].vocab, &ids, n, err)) lm_fail(err);
    if(*n == 0){
        snprintf(err, sizeof err, "%s holds no ids", path);
        lm_fail(err);
    }
    return ids;
}

// lm train <cfg> <weights> <tokens> [-clear] (D9, D12, Dv2)
static void lm_train(char **pos, int clear)
{
    char err[TOK_ERR_LEN];
    char *cfg = pos[0], *weights = pos[1];
    network *net;
    int emb, xent, first = 1;
    size_t n = 0, cursor = 0;
    int *ids;
    float avg = 0;
    lm_probe(cfg, "r");
    int have = lm_exists(weights);
    // save_weights reports an unwritable path through file_error, which exits 0 after the whole run:
    // check before training that the weights path can be written ("ab" leaves an existing file unchanged)
    {
        FILE *w = fopen(weights, "ab");
        if(!w){
            snprintf(err, sizeof err, "cannot write %s", weights);
            lm_fail(err);
        }
        fclose(w);
        if(!have) remove(weights);
    }
    srand(0);
    net = have ? load_network(cfg, weights, clear) : parse_network_cfg(cfg);
    ids = lm_stream(net, pos[2], &n, &emb, &xent);
    layer xl = net->layers[xent];
    int S = net->layers[emb].seq;
    while(get_current_batch(net) < (size_t)net->max_batches){
        if(tok_pack(ids, n, &cursor, net->batch, S, net->input, net->truth, xl.truth_stride, xl.truth_offset, err)) lm_fail(err);
        clock_t t0 = clock();
        float loss = train_network_datum(net);
        double sec = (double)(clock() - t0)/CLOCKS_PER_SEC;
        if(first){
            avg = loss;
            first = 0;
        } else {
            avg = avg*.9f + loss*.1f;
        }
        fprintf(stderr, "%zu: %f, %f avg, %f rate, %f seconds\n", get_current_batch(net), loss, avg, get_current_rate(net), sec);
    }
    save_weights(net, weights);
    free(ids);
    free_network(net);
}

// lm valid <cfg> <weights> <tokens>: W = floor((n-1)/S) windows, K = floor(W/B) forwards from c = 0 (D9)
static void lm_valid(char **pos)
{
    char err[TOK_ERR_LEN];
    network *net;
    int emb, xent, k;
    size_t n = 0, cursor = 0;
    int *ids;
    double sum = 0;
    lm_probe(pos[0], "r");
    lm_probe(pos[1], "rb");
    net = load_network(pos[0], pos[1], 0);
    ids = lm_stream(net, pos[2], &n, &emb, &xent);
    layer xl = net->layers[xent];
    int S = net->layers[emb].seq, B = net->batch;
    size_t W = (n - 1)/(size_t)S;
    int K = (int)(W/(size_t)B);
    if(K == 0){
        snprintf(err, sizeof err, "valid: %s holds %zu ids, needs at least %d", pos[2], n, B*S + 1);
        lm_fail(err);
    }
    net->train = 0;
    for(k = 0; k < K; ++k){
        if(tok_pack(ids, n, &cursor, B, S, net->input, net->truth, xl.truth_stride, xl.truth_offset, err)) lm_fail(err);
        forward_network(net);
        sum += *net->layers[xent].cost;
    }
    double loss = sum/K;
    printf("valid batches: %d (batch %d, seq %d)\n", K, B, S);
    printf("valid loss: %.6f\n", loss);
    printf("valid perplexity: %.6f\n", exp(loss));
    fflush(stdout);
    free(ids);
    free_network(net);
}

// max_new: an integer in [1, 1000000], digits only
static int lm_max_new(const char *s)
{
    char err[TOK_ERR_LEN];
    long v = 0;
    size_t i, len = strlen(s);
    int ok = len >= 1 && len <= 7;
    for(i = 0; ok && i < len; ++i){
        if(s[i] < '0' || s[i] > '9') ok = 0;
        else v = 10*v + (s[i] - '0');
    }
    if(!ok || v < 1 || v > 1000000){
        snprintf(err, sizeof err, "generate: max_new must be an integer in [1, 1000000], got '%s'", s);
        lm_fail(err);
    }
    return (int)v;
}

// lm generate <cfg> <weights> <prompt.tokens> <max_new>: the generated ids, space separated, one LF (D11)
static void lm_generate(char **pos)
{
    char err[TOK_ERR_LEN];
    network *net;
    int emb, xent, i;
    size_t m = 0;
    int *prompt, *out;
    int max_new = lm_max_new(pos[3]);
    lm_probe(pos[0], "r");
    lm_probe(pos[1], "rb");
    net = load_network(pos[0], pos[1], 0);
    prompt = lm_stream(net, pos[2], &m, &emb, &xent);
    out = malloc((size_t)max_new*sizeof(int));
    if(!out) lm_fail("out of memory");
    if(tok_generate(net, prompt, m, max_new, out, err)) lm_fail(err);
    for(i = 0; i < max_new; ++i) printf(i ? " %d" : "%d", out[i]);
    printf("\n");
    fflush(stdout);
    free(out);
    free(prompt);
    free_network(net);
}

void run_lm(int argc, char **argv)
{
    char *pos[8];
    const char *bin = argv[0];
    const char *sub;
    int np;
    if(lm_positionals(argc, argv, 2, pos, 1) < 1) lm_usage(bin, "encode|decode|train|valid|generate ...");
    sub = pos[0];
    if(0 == strcmp(sub, "encode")){
        np = lm_positionals(argc, argv, 3, pos, 8);
        if(np != 4) lm_usage(bin, "encode <vocab.json> <merges.txt> <input.txt> <out.tokens>");
        lm_encode(pos);
    } else if(0 == strcmp(sub, "decode")){
        np = lm_positionals(argc, argv, 3, pos, 8);
        if(np != 4) lm_usage(bin, "decode <vocab.json> <merges.txt> <in.tokens> <out.text>");
        lm_decode(pos);
    } else if(0 == strcmp(sub, "train")){
        int clear = find_arg(argc, argv, "-clear");
        np = lm_positionals(argc, argv, 3, pos, 8);
        if(np != 3) lm_usage(bin, "train <cfg> <weights> <tokens> [-clear]");
        lm_train(pos, clear);
    } else if(0 == strcmp(sub, "valid")){
        np = lm_positionals(argc, argv, 3, pos, 8);
        if(np != 3) lm_usage(bin, "valid <cfg> <weights> <tokens>");
        lm_valid(pos);
    } else if(0 == strcmp(sub, "generate")){
        np = lm_positionals(argc, argv, 3, pos, 8);
        if(np != 4) lm_usage(bin, "generate <cfg> <weights> <prompt.tokens> <max_new>");
        lm_generate(pos);
    } else {
        lm_usage(bin, "encode|decode|train|valid|generate ...");
    }
}
