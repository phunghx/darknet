// tests/lmcli.c -- spec .planmcp/spec-m3b-tokenizer-lm.md statements 21-27: `darknet lm` through the
// command line. Run from the repository root through system() with -nogpu; the program is ./darknet
// (AY_DARKNET names another one: the mutant runs use it); every file is under obj/lmcli/.
//
//   21 roundtrip_cli  encode then decode under vocab/merges H
//   22 train_cli      500 steps of the overfit_lm shape on the 9-id cycle: lines, loss, header, resume, -clear
//   23 valid_cli      the three lines; row (a) on init weights (max_batches=0) and row (b) on trained weights against an
//                     in-process oracle (its own windows, double cross-entropy)
//   24 generate_cli   the taught continuation of 7 6 1
//   25 refusals_cli   every refusal: its line on stderr, its status, nothing on stdout, no output file
//   26 unknown        `darknet frob`
//   27 gpu_cli        22's first run, 23 (batch 1) and 24 with -i 0 (GPU build; SKIP otherwise)
//
// The oracles share no code with src/tokenizer.c or examples/lm.c: the formats and messages are written
// here from the spec; the valid oracle parses the cfg in-process, forwards its own windows and computes
// the cross-entropy in double from the [xent] logits. A failed check prints "FAIL <name>:"; the last line
// is "lmcli: PASS (N checks)" only without failure, and an atexit guard turns an early exit into FAIL plus
// _exit(1).
#include "m3a.h"

#include <math.h>
#include <stdarg.h>
#include <string.h>
#include <sys/stat.h>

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
#define D "obj/lmcli/"

static const char *bin(void)
{
    const char *e = getenv("AY_DARKNET");
    return e && e[0] ? e : "./darknet";
}

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
    if(len) *len = 0;
    if(!f) return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    b = malloc((size_t)n + 1);
    if(fread(b, 1, (size_t)n, f) != (size_t)n){
        free(b);
        fclose(f);
        return 0;
    }
    b[n] = 0;
    fclose(f);
    if(len) *len = (size_t)n;
    return b;
}

static char *text_of(const char *path)
{
    char *s = slurp(path, 0);
    return s ? s : strdup("");
}

static int exists(const char *path)
{
    struct stat sb;
    return stat(path, &sb) == 0;
}

static void putb(const char *path, const void *s, size_t n)
{
    FILE *f = fopen(path, "wb");
    if(!f){
        printf("FAIL %s: cannot write %s\n", cur, path);
        exit(2);
    }
    if(n) fwrite(s, 1, n, f);
    fclose(f);
}

static void puts_file(const char *path, const char *s) { putb(path, s, strlen(s)); }

static int same_file(const char *a, const char *b)
{
    size_t na, nb;
    char *x = slurp(a, &na), *y = slurp(b, &nb);
    int r = x && y && na == nb && memcmp(x, y, na) == 0;
    free(x);
    free(y);
    return r;
}

static int sh(const char *fmt, ...)
{
    char cmd[8192];
    va_list ap;
    int st;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    fflush(stdout);
    st = system(cmd);
    if(st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

// `<bin> lm <args> <dev>` (dev: -nogpu or -i 0), stdout in D<tag>.out, stderr in D<tag>.err; the status
static int lmrun(const char *tag, const char *dev, const char *fmt, ...)
{
    char args[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(args, sizeof args, fmt, ap);
    va_end(ap);
    return sh("%s lm %s %s > " D "%s.out 2> " D "%s.err < /dev/null", bin(), args, dev, tag, tag);
}

static char *out_of(const char *tag)
{
    char p[256];
    snprintf(p, sizeof p, D "%s.out", tag);
    return text_of(p);
}

static char *err_of(const char *tag)
{
    char p[256];
    snprintf(p, sizeof p, D "%s.err", tag);
    return text_of(p);
}

static const char *tail(const char *s, size_t n) { return strlen(s) > n ? s + strlen(s) - n : s; }

// a line equal to `want` (without its LF) somewhere in s
static int has_line(const char *s, const char *want)
{
    size_t n = strlen(want);
    const char *p = s;
    while(p && *p){
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if(len == n && !memcmp(p, want, n)) return 1;
        p = e ? e + 1 : 0;
    }
    return 0;
}

// ------------------------------------------------------------------ fixtures

// The GPT-2 byte map by its bs-list construction (the test's own copy)
static int b2c[256];
static void byte_map(void)
{
    int bs[256], cs[256], nb = 0, b, i, n = 0;
    for(b = '!'; b <= '~'; ++b) bs[nb++] = b;
    for(b = 0xA1; b <= 0xAC; ++b) bs[nb++] = b;
    for(b = 0xAE; b <= 0xFF; ++b) bs[nb++] = b;
    for(i = 0; i < nb; ++i) cs[i] = bs[i];
    for(b = 0; b < 256; ++b){
        int in = 0;
        for(i = 0; i < nb; ++i) if(bs[i] == b) in = 1;
        if(!in){ bs[nb] = b; cs[nb] = 256 + n; ++nb; ++n; }
    }
    for(i = 0; i < 256; ++i) b2c[bs[i]] = cs[i];
}

// The singles as JSON members ("<spelling>":<byte>), comma separated, into buf (cap bytes, large enough)
static size_t json_singles(char *buf, size_t cap)
{
    size_t k = 0;
    int b;
    for(b = 0; b < 256; ++b){
        int cp = b2c[b];
        if(b) buf[k++] = ',';
        buf[k++] = '"';
        if(cp == '"' || cp == '\\'){ buf[k++] = '\\'; buf[k++] = (char)cp; }
        else if(cp < 0x80) buf[k++] = (char)cp;
        else { buf[k++] = (char)(0xC0 | (cp >> 6)); buf[k++] = (char)(0x80 | (cp & 0x3F)); }
        k += (size_t)snprintf(buf + k, cap - k, "\":%d", b);
    }
    return k;
}

// Vocab H (spec section 3): the singles plus "ll"=256, "he"=257, "hell"=258; merges H
static void fixtures(void)
{
    char buf[8192];
    size_t k;
    sh("mkdir -p " D);
    byte_map();
    buf[0] = '{';
    k = 1 + json_singles(buf + 1, sizeof buf - 1);
    k += (size_t)snprintf(buf + k, sizeof buf - k, ",\"ll\":256,\"he\":257,\"hell\":258}");
    putb(D "H.json", buf, k);
    puts_file(D "H.merges", "#version: 0.2\nl l\nh e\nhe ll\n");
    // statement 10's vocab: the singles plus "\u0400"=256, "\u0144"=257, " "=258
    buf[0] = '{';
    k = 1 + json_singles(buf + 1, sizeof buf - 1);
    k += (size_t)snprintf(buf + k, sizeof buf - k, ",\"\\u0400\":256,\"\\u0144\":257,\" \":258}");
    putb(D "dec.json", buf, k);
    puts_file(D "empty.merges", "");
}

// The overfit_lm shape (M3a statement 23) with max_batches
static void lm_cfg(const char *path, int batch, int S, int cache, int max_batches)
{
    char body[4096];
    snprintf(body, sizeof body,
        "[net]\nbatch=%d\ninputs=%d\nadamw=1\nlearning_rate=0.01\ndecay=0\nsubdivisions=1\nmax_batches=%d\n\n"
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
        batch, S, max_batches, S, cache, cache);
    puts_file(path, body);
}

// The 9-id cycle (M3a statement 23's LCG: s' = (5 s + 3) mod 16 from 7)
static const int cycle[9] = {7, 6, 1, 8, 11, 10, 5, 12, 15};

// ------------------------------------------------------------------ 21 roundtrip_cli

static void stmt21_roundtrip(void)
{
    char text[2048];
    size_t n = 0;
    int b, rc;
    char *o, *tok;
    cur = "roundtrip_cli";
    for(b = 0; b < 128; ++b) text[n++] = (char)b;
    const char *words = " hello hello world it's don't we'll I'd they're hell hello\n\nhello  hello   ";
    memcpy(text + n, words, strlen(words));
    n += strlen(words);
    putb(D "rt.txt", text, n);
    rc = lmrun("rt_enc", "-nogpu", "encode " D "H.json " D "H.merges " D "rt.txt " D "rt.tokens");
    o = out_of("rt_enc");
    CHECK(rc == 0 && o[0] == 0, "encode: status %d, stdout \"%.100s\", stderr %s", rc, o, tail(err_of("rt_enc"), 200));
    free(o);
    rc = lmrun("rt_dec", "-nogpu", "decode " D "H.json " D "H.merges " D "rt.tokens " D "rt.back");
    o = out_of("rt_dec");
    CHECK(rc == 0 && o[0] == 0, "decode: status %d, stdout \"%.100s\", stderr %s", rc, o, tail(err_of("rt_dec"), 200));
    free(o);
    CHECK(sh("cmp -s " D "rt.txt " D "rt.back") == 0, "the decoded file is not cmp-identical to the input");

    // "hello hello" -> "258 111 32 258 111\n" (statement 4)
    puts_file(D "hh.txt", "hello hello");
    rc = lmrun("hh", "-nogpu", "encode " D "H.json " D "H.merges " D "hh.txt " D "hh.tokens");
    tok = text_of(D "hh.tokens");
    o = out_of("hh");
    CHECK(rc == 0 && strcmp(tok, "258 111 32 258 111\n") == 0 && o[0] == 0, "hello hello: status %d, tokens \"%s\"", rc, tok);
    free(tok);
    free(o);

    // an empty input gives "\n", which decodes to an empty file
    puts_file(D "e.txt", "");
    rc = lmrun("e_enc", "-nogpu", "encode " D "H.json " D "H.merges " D "e.txt " D "e.tokens");
    tok = text_of(D "e.tokens");
    o = out_of("e_enc");
    CHECK(rc == 0 && strcmp(tok, "\n") == 0 && o[0] == 0, "empty input: status %d, tokens \"%s\"", rc, tok);
    free(tok);
    free(o);
    remove(D "e.back");
    rc = lmrun("e_dec", "-nogpu", "decode " D "H.json " D "H.merges " D "e.tokens " D "e.back");
    {
        size_t len = 99;
        char *back = slurp(D "e.back", &len);
        o = out_of("e_dec");
        CHECK(rc == 0 && back && len == 0 && o[0] == 0, "empty tokens: status %d, the decoded file %s, %zu bytes", rc, back ? "exists" : "missing", len);
        free(back);
        free(o);
    }
}

// ------------------------------------------------------------------ progress lines (D12)

typedef struct { int n; size_t batch[1100]; double loss[1100], avg[1100], rate[1100], sec[1100]; } progress;

// Every stderr line of the exact form "%zu: %f, %f avg, %f rate, %f seconds" (re-printed, it is the same text)
static void parse_progress(const char *s, progress *p)
{
    const char *q = s;
    p->n = 0;
    while(q && *q){
        const char *e = strchr(q, '\n');
        size_t len = e ? (size_t)(e - q) : strlen(q);
        char line[512], again[512];
        size_t bt;
        double l, a, r, c;
        int used = -1;
        if(len < sizeof line){
            memcpy(line, q, len);
            line[len] = 0;
            if(sscanf(line, "%zu: %lf, %lf avg, %lf rate, %lf seconds%n", &bt, &l, &a, &r, &c, &used) == 5 && used == (int)len){
                snprintf(again, sizeof again, "%zu: %f, %f avg, %f rate, %f seconds", bt, l, a, r, c);
                if(strcmp(again, line) == 0 && p->n < 1100){
                    p->batch[p->n] = bt;
                    p->loss[p->n] = l;
                    p->avg[p->n] = a;
                    p->rate[p->n] = r;
                    p->sec[p->n] = c;
                    ++p->n;
                }
            }
        }
        q = e ? e + 1 : 0;
    }
}

// Lines numbered 1..n in order, avg = the first loss, then 0.9 avg + 0.1 loss, rate 0.01, seconds >= 0
static void check_progress(const progress *p, int want, const char *what)
{
    int i, num = 1, avg_ok = 1, rate_ok = 1, sec_ok = 1;
    CHECK(p->n == want, "%s: %d progress lines, want %d", what, p->n, want);
    for(i = 0; i < p->n; ++i){
        if(p->batch[i] != (size_t)(i + 1)) num = 0;
        double a = i ? 0.9*p->avg[i - 1] + 0.1*p->loss[i] : p->loss[i];
        if(fabs(p->avg[i] - a) > 3e-6 + 1e-6*fabs(a)) avg_ok = 0;
        if(fabs(p->rate[i] - 0.01) > 1e-9) rate_ok = 0;
        if(!(p->sec[i] >= 0)) sec_ok = 0;
    }
    CHECK(num, "%s: the lines are not numbered 1..%d", what, p->n);
    CHECK(avg_ok, "%s: avg does not follow the first loss, then 0.9 avg + 0.1 loss", what);
    CHECK(rate_ok, "%s: the rate is not 0.010000", what);
    CHECK(sec_ok, "%s: negative seconds", what);
}

static int header_seen(const char *path, size_t *seen)
{
    FILE *f = fopen(path, "rb");
    int major = 0, minor = 0, rev = 0, ok;
    if(!f) return 0;
    ok = fread(&major, sizeof(int), 1, f) == 1 && fread(&minor, sizeof(int), 1, f) == 1 && fread(&rev, sizeof(int), 1, f) == 1 &&
         (major*10 + minor) >= 2 && fread(seen, sizeof(size_t), 1, f) == 1;
    fclose(f);
    return ok;
}

// ------------------------------------------------------------------ 22 train_cli

static double first_loss = -1;

// One fresh 500-step run into weights (removed first); returns 1 and the progress when it exited 0
static int train_fresh(const char *tag, const char *dev, const char *weights, progress *p)
{
    int rc;
    char *e;
    remove(weights);
    rc = lmrun(tag, dev, "train " D "train.cfg %s " D "cycle.tokens", weights);
    e = err_of(tag);
    parse_progress(e, p);
    CHECK(rc == 0, "%s: status %d, stderr %s", tag, rc, tail(e, 300));
    free(e);
    return rc == 0;
}

static void loss_bound(const progress *p, const char *what)
{
    int i;
    double last = 0;
    if(p->n < 10) return;
    for(i = p->n - 10; i < p->n; ++i) last += p->loss[i];
    last /= 10;
    printf("%s: loss[0] = %.6f, mean of the last 10 = %.6f, bound 0.2 x first = %.6f\n", what, p->loss[0], last, 0.2*p->loss[0]);
    CHECK(last <= 0.2*p->loss[0], "%s: the mean of the last 10 losses (%g) is not <= 0.2 x the first (%g)", what, last, p->loss[0]);
}

static void stmt22_train(void)
{
    static progress p, q;
    size_t seen = 0;
    char *o;
    int rc;
    cur = "train_cli";
    lm_cfg(D "train.cfg", 1, 8, 0, 500);
    puts_file(D "cycle.tokens", "7 6 1 8 11 10 5 12 15\n");
    if(train_fresh("train1", "-nogpu", D "train.weights", &p)){
        check_progress(&p, 500, "first run");
        if(p.n > 0) first_loss = p.loss[0];
        loss_bound(&p, "train_cli");
        CHECK(header_seen(D "train.weights", &seen) && seen == 500, "the weights header has seen = %zu, want 500", seen);
        o = out_of("train1");
        CHECK(o[0] == 0, "stdout is not empty: \"%.100s\"", o);
        free(o);
    }
    // a rerun without -clear: 0 lines, the weights cmp-identical
    sh("cp " D "train.weights " D "train.before");
    rc = lmrun("train2", "-nogpu", "train " D "train.cfg " D "train.weights " D "cycle.tokens");
    o = err_of("train2");
    parse_progress(o, &q);
    CHECK(rc == 0 && q.n == 0, "rerun: status %d, %d progress lines, want 0", rc, q.n);
    free(o);
    CHECK(same_file(D "train.weights", D "train.before"), "rerun: the weights changed");
    // -clear on a copy with max_batches=20: 20 lines, the first loss <= 0.5 x the first run's
    lm_cfg(D "train20.cfg", 1, 8, 0, 20);
    sh("cp " D "train.weights " D "clear.weights");
    rc = lmrun("train3", "-nogpu", "train " D "train20.cfg " D "clear.weights " D "cycle.tokens -clear");
    o = err_of("train3");
    parse_progress(o, &q);
    CHECK(rc == 0, "-clear: status %d, stderr %s", rc, tail(o, 300));
    free(o);
    check_progress(&q, 20, "-clear");
    if(q.n > 0 && first_loss > 0){
        printf("train_cli: -clear first loss %.6f, bound 0.5 x %.6f = %.6f\n", q.loss[0], first_loss, 0.5*first_loss);
        CHECK(q.loss[0] <= 0.5*first_loss, "-clear: first loss %g is not <= 0.5 x %g", q.loss[0], first_loss);
    }
    // two fresh runs write cmp-identical weights
    if(train_fresh("train4", "-nogpu", D "train.again", &q))
        CHECK(same_file(D "train.weights", D "train.again"), "two fresh runs wrote different weights");
}

// ------------------------------------------------------------------ 23 valid_cli

// The oracle: parse the batch-1 cfg in-process, load the weights, forward windows w = 0..nwin-1 (input
// ids[8w .. 8w+7], targets ids[8w+1 .. 8w+8]) and average the double cross-entropy from the logits
static double valid_oracle(const char *weights, const int *ids, int nwin)
{
    network *net;
    int w, t, v;
    double sum = 0;
    int saved = gpu_index;
    gpu_index = -1;
    lm_cfg(D "oracle.cfg", 1, 8, 0, 500);
    net = parse_network_cfg(D "oracle.cfg");
    load_weights(net, (char *)weights);
    net->train = 0;
    for(w = 0; w < nwin; ++w){
        for(t = 0; t < 8; ++t){
            net->input[t] = (float)ids[8*w + t];
            net->truth[t] = (float)ids[8*w + t + 1];
        }
        forward_network(net);
        const float *lg = net->layers[14].output;
        for(t = 0; t < 8; ++t){
            int tg = ids[8*w + t + 1];
            double m = lg[t], s = 0;
            for(v = 1; v < 16; ++v) if(lg[v*8 + t] > m) m = lg[v*8 + t];
            for(v = 0; v < 16; ++v) s += exp((double)lg[v*8 + t] - m);
            sum += m + log(s) - lg[tg*8 + t];
        }
    }
    free_network(net);
    gpu_index = saved;
    return sum/(8.0*nwin);
}

// valid's stdout: exactly the three lines; returns the loss (or -1)
static double valid_lines(const char *tag, int batches, int batch, double *ppl, const char *what)
{
    char *o = out_of(tag), want[128];
    double loss = -1, p = -1;
    char l1[128], l2[128], l3[128], rest[8];
    int ok;
    snprintf(want, sizeof want, "valid batches: %d (batch %d, seq 8)", batches, batch);
    ok = sscanf(o, "%127[^\n]\n%127[^\n]\n%127[^\n]\n%7s", l1, l2, l3, rest) == 3;
    ok = ok && strcmp(l1, want) == 0 && sscanf(l2, "valid loss: %lf", &loss) == 1 && sscanf(l3, "valid perplexity: %lf", &p) == 1;
    if(ok){
        char a[128], b[128];
        snprintf(a, sizeof a, "valid loss: %.6f", loss);
        snprintf(b, sizeof b, "valid perplexity: %.6f", p);
        size_t len = strlen(o);
        ok = strcmp(a, l2) == 0 && strcmp(b, l3) == 0 && len > 0 && o[len - 1] == '\n' &&
             (size_t)snprintf(0, 0, "%s\n%s\n%s\n", l1, l2, l3) == len;
    }
    CHECK(ok, "%s (%s): stdout is not the three lines (\"%s\" first): \"%.300s\"", what, tag, want, o);
    free(o);
    *ppl = p;
    return ok ? loss : -1;
}

// One valid run: `<bin> lm valid <cfg> <weights> valid.tokens <dev>`; checks the status and the three lines,
// returns the printed loss and perplexity and the oracle over nwin windows
static void valid_run(const char *tag, const char *dev, const char *cfg, int batch, int batches, const char *weights,
                      const int *ids, int nwin, double *loss, double *ppl, double *orc, const char *what)
{
    int rc = lmrun(tag, dev, "valid %s %s " D "valid.tokens", cfg, weights);
    CHECK(rc == 0, "%s: status %d, stderr %s", what, rc, tail(err_of(tag), 300));
    *loss = valid_lines(tag, batches, batch, ppl, what);
    *orc = valid_oracle(weights, ids, nwin);
}

// The perplexity bound of both rows: within 1e-4 relative of exp(loss), the margin printed (D14)
static void ppl_bound(double loss, double ppl, const char *what)
{
    double e = exp(loss);
    printf("%s: perplexity %.6f, exp(loss) %.6f, |difference| %.3g, bound 1e-4 x exp(loss) = %.3g\n", what, ppl, e, fabs(ppl - e), 1e-4*e);
    CHECK(fabs(ppl - e) <= 1e-4*e, "%s: perplexity %.6f is not within 1e-4 relative of exp(loss) %.6f", what, ppl, e);
}

// The loss against the oracle within rel relative, the margin printed (D14)
static void rel_bound(double loss, double orc, double rel, const char *what)
{
    printf("%s: loss %.6f, oracle %.9g, |difference| %.3g, bound %g x oracle = %.3g\n", what, loss, orc, fabs(loss - orc), rel, rel*fabs(orc));
    CHECK(fabs(loss - orc) <= rel*fabs(orc), "%s: loss %.6f is not within %g relative of the oracle %.9g", what, loss, rel, orc);
}

// Statement 23 (amended), and its batch-1 rows under statement 27 when gpu = 1 (dev "-i 0", every oracle
// comparison 2e-2 relative):
//   (a) untrained weights: statement 22's cfg with max_batches=0 through `lm train`, which saves the init
//       weights (loss ~4.2). Batch 1 (3 windows) and, on the CPU, the batch=2 cfg (1 forward of windows 0 and 1):
//       the loss within 1e-4 relative of the oracle, the perplexity within 1e-4 relative of exp(loss). This row
//       rejects the sum-vs-mean, exp2 and ceil-batches mutants.
//   (b) trained weights (statement 22's output, or the GPU run's for statement 27), batch 1: |loss - oracle|
//       <= 2e-6 absolute, the loss <= 0.2 x that train's first loss, the perplexity as in (a).
static void stmt23_valid(const char *dev, const char *trained, double train_first, int gpu, const char *who)
{
    int ids[27], i, rc;
    double loss, ppl, orc;
    char buf[256], what[128];
    const char *untrained = gpu ? D "gpu_untrained.weights" : D "untrained.weights";
    double rel_a = gpu ? 2e-2 : 1e-4;
    size_t k = 0, seen = 99;
    static progress p;
    char *e;
    for(i = 0; i < 27; ++i){
        ids[i] = cycle[i % 9];
        k += (size_t)snprintf(buf + k, sizeof buf - k, i ? " %d" : "%d", ids[i]);
    }
    buf[k++] = '\n';
    putb(D "valid.tokens", buf, k);
    lm_cfg(D "valid1.cfg", 1, 8, 0, 500);
    lm_cfg(D "valid2.cfg", 2, 8, 0, 500);

    // ---- (a) the init weights, saved by `lm train` with max_batches=0 (0 steps, seen 0)
    lm_cfg(D "train0.cfg", 1, 8, 0, 0);
    remove(untrained);
    rc = lmrun(gpu ? "gtrain0" : "train0", dev, "train " D "train0.cfg %s " D "cycle.tokens", untrained);
    e = err_of(gpu ? "gtrain0" : "train0");
    parse_progress(e, &p);
    CHECK(rc == 0 && p.n == 0 && header_seen(untrained, &seen) && seen == 0,
          "%s row (a): max_batches=0 train: status %d, %d progress lines, seen %zu (want 0, 0, 0), stderr %s", who, rc, p.n, seen, tail(e, 200));
    free(e);
    snprintf(what, sizeof what, "%s row (a) batch 1", who);
    valid_run(gpu ? "gvalid_a1" : "valid_a1", dev, D "valid1.cfg", 1, 3, untrained, ids, 3, &loss, &ppl, &orc, what);
    rel_bound(loss, orc, rel_a, what);
    ppl_bound(loss, ppl, what);
    if(!gpu){
        // the batch=2 cfg: W = floor(26/8) = 3, K = floor(3/2) = 1 forward of the windows 0 and 1
        snprintf(what, sizeof what, "%s row (a) batch 2", who);
        valid_run("valid_a2", dev, D "valid2.cfg", 2, 1, untrained, ids, 2, &loss, &ppl, &orc, what);
        rel_bound(loss, orc, rel_a, what);
        ppl_bound(loss, ppl, what);
    }

    // ---- (b) the trained weights, batch 1
    snprintf(what, sizeof what, "%s row (b) batch 1", who);
    valid_run(gpu ? "gvalid_b1" : "valid_b1", dev, D "valid1.cfg", 1, 3, trained, ids, 3, &loss, &ppl, &orc, what);
    if(gpu){
        rel_bound(loss, orc, 2e-2, what);
    } else {
        printf("%s: loss %.6f, oracle %.9g, |difference| %.3g, bound 2e-6 absolute\n", what, loss, orc, fabs(loss - orc));
        CHECK(fabs(loss - orc) <= 2e-6, "%s: |loss - oracle| = %.3g is not <= 2e-6 (loss %.6f, oracle %.9g)", what, fabs(loss - orc), loss, orc);
    }
    printf("%s: loss %.6f, bound 0.2 x train's first loss %.6f = %.6f\n", what, loss, train_first, 0.2*train_first);
    CHECK(train_first > 0 && loss >= 0 && loss <= 0.2*train_first, "%s: loss %g is not <= 0.2 x train's first loss %g", what, loss, train_first);
    ppl_bound(loss, ppl, what);
}

// ------------------------------------------------------------------ 24 generate_cli

static void stmt24_generate(const char *dev, const char *weights, const char *what)
{
    int rc;
    char *o;
    lm_cfg(D "gen.cfg", 1, 1, 1, 500);
    puts_file(D "prompt.tokens", "7 6 1\n");
    rc = lmrun("gen", dev, "generate " D "gen.cfg %s " D "prompt.tokens 5", weights);
    o = out_of("gen");
    CHECK(rc == 0 && strcmp(o, "8 11 10 5 12\n") == 0, "%s: status %d, stdout \"%s\", stderr %s", what, rc, o, tail(err_of("gen"), 200));
    free(o);
}

// ------------------------------------------------------------------ 25 refusals_cli

// The run must exit with `status`, print `want` as a whole line on stderr and nothing on stdout, and leave
// `outfile` (if any) absent.
static void refused(const char *tag, int status, const char *want, const char *outfile, const char *fmt, ...)
{
    char args[4096];
    va_list ap;
    int rc;
    char *o, *e;
    va_start(ap, fmt);
    vsnprintf(args, sizeof args, fmt, ap);
    va_end(ap);
    if(outfile) remove(outfile);
    rc = sh("%s lm %s -nogpu > " D "%s.out 2> " D "%s.err < /dev/null", bin(), args, tag, tag);
    o = out_of(tag);
    e = err_of(tag);
    CHECK(rc == status, "%s: status %d, want %d (stderr %s)", tag, rc, status, tail(e, 200));
    CHECK(has_line(e, want), "%s: stderr has no line \"%s\": %s", tag, want, tail(e, 300));
    CHECK(o[0] == 0, "%s: stdout is not empty: \"%.100s\"", tag, o);
    if(outfile) CHECK(!exists(outfile), "%s: %s was created", tag, outfile);
    free(o);
    free(e);
}

static void stmt25_refusals(void)
{
    char want[1024], w2[1024];
    const char *b = bin();
    cur = "refusals_cli";
    // usage, exit 2
    snprintf(want, sizeof want, "usage: %s lm encode|decode|train|valid|generate ...", b);
    refused("u_none", 2, want, 0, "");
    refused("u_frob", 2, want, 0, "frob");
    snprintf(want, sizeof want, "usage: %s lm encode <vocab.json> <merges.txt> <input.txt> <out.tokens>", b);
    refused("u_enc3", 2, want, D "u.out", "encode " D "H.json " D "H.merges " D "hh.txt");
    refused("u_enc5", 2, want, D "u.out", "encode " D "H.json " D "H.merges " D "hh.txt " D "u.out x");
    snprintf(want, sizeof want, "usage: %s lm decode <vocab.json> <merges.txt> <in.tokens> <out.text>", b);
    refused("u_dec", 2, want, 0, "decode " D "H.json " D "H.merges " D "hh.tokens");
    snprintf(want, sizeof want, "usage: %s lm train <cfg> <weights> <tokens> [-clear]", b);
    refused("u_train", 2, want, D "u.weights", "train " D "train.cfg " D "u.weights");
    snprintf(want, sizeof want, "usage: %s lm valid <cfg> <weights> <tokens>", b);
    refused("u_valid", 2, want, 0, "valid " D "valid1.cfg " D "train.weights");
    snprintf(want, sizeof want, "usage: %s lm generate <cfg> <weights> <prompt.tokens> <max_new>", b);
    refused("u_gen", 2, want, 0, "generate " D "gen.cfg " D "train.weights " D "prompt.tokens");

    // exit 1
    remove(D "missing");
    snprintf(want, sizeof want, "lm: cannot open %s", D "missing");
    refused("m_vocab", 1, want, D "x.tokens", "encode " D "missing " D "H.merges " D "hh.txt " D "x.tokens");
    refused("m_merges", 1, want, D "x.tokens", "encode " D "H.json " D "missing " D "hh.txt " D "x.tokens");
    refused("m_input", 1, want, D "x.tokens", "encode " D "H.json " D "H.merges " D "missing " D "x.tokens");
    refused("m_cfg", 1, want, D "x.weights", "train " D "missing " D "x.weights " D "cycle.tokens");
    refused("m_tokens", 1, want, D "x.weights", "train " D "train.cfg " D "x.weights " D "missing");
    refused("m_vweights", 1, want, 0, "valid " D "valid1.cfg " D "missing " D "valid.tokens");

    puts_file(D "dup.json", "{\"a\":0,\"a\":1}");
    refused("dup", 1, "lm: vocab: byte 7: duplicate key", D "x.tokens", "encode " D "dup.json " D "H.merges " D "hh.txt " D "x.tokens");
    puts_file(D "f3.merges", "a b c\n");
    refused("f3", 1, "lm: merges: line 1: expected 2 fields, got 3", D "x.tokens", "encode " D "H.json " D "f3.merges " D "hh.txt " D "x.tokens");
    puts_file(D "na.txt", "ab\xc3\xa9");
    refused("nonascii", 1, "lm: encode: byte 2 is 0xC3, not ASCII", D "x.tokens", "encode " D "H.json " D "H.merges " D "na.txt " D "x.tokens");
    snprintf(want, sizeof want, "lm: cannot write %s", D "nodir/x.tokens");
    refused("nowrite", 1, want, D "nodir/x.tokens", "encode " D "H.json " D "H.merges " D "hh.txt " D "nodir/x.tokens");
    // train checks the weights path before the first step (review finding): save_weights' file_error exits 0
    snprintf(want, sizeof want, "lm: cannot write %s", D "nodir/x.weights");
    refused("nowrite_train", 1, want, D "nodir/x.weights", "train " D "train.cfg " D "nodir/x.weights " D "cycle.tokens");
    puts_file(D "259.tokens", "259\n");
    refused("dec259", 1, "lm: tokens: bad token id 259 at position 0: outside [0, 259)", D "x.text",
            "decode " D "H.json " D "H.merges " D "259.tokens " D "x.text");
    puts_file(D "256.tokens", "256\n");
    refused("dec256", 1, "lm: decode: id 256 at position 0: codepoint U+0400 is not in the byte map", D "x.text",
            "decode " D "dec.json " D "empty.merges " D "256.tokens " D "x.text");
    puts_file(D "none.tokens", " \n");
    snprintf(want, sizeof want, "lm: %s holds no ids", D "none.tokens");
    refused("empty_train", 1, want, D "x.weights", "train " D "train.cfg " D "x.weights " D "none.tokens");
    refused("empty_gen", 1, want, 0, "generate " D "gen.cfg " D "train.weights " D "none.tokens 5");
    puts_file(D "16.tokens", "7 6 1 16\n");
    refused("train16", 1, "lm: tokens: bad token id 16 at position 3: outside [0, 16)", D "x.weights",
            "train " D "train.cfg " D "x.weights " D "16.tokens");
    puts_file(D "noxent.cfg", "[net]\nbatch=1\ninputs=8\nmax_batches=5\n\n[embedding]\nembed=8\nvocab=16\nseq=8\n");
    refused("noxent", 1, "lm: the net has 0 [xent] layers, needs 1", D "x.weights", "train " D "noxent.cfg " D "x.weights " D "cycle.tokens");
    // [xent] not last: the truth row is sized by the last layer (1 value) and cannot hold 8 targets
    puts_file(D "xentmid.cfg", "[net]\nbatch=2\ninputs=8\nmax_batches=5\n\n[embedding]\nembed=8\nvocab=16\nseq=8\n\n"
              "[convolutional]\nfilters=16\nsize=1\npad=0\nactivation=linear\nbatch_normalize=0\n\n[xent]\n\n"
              "[convolutional]\nfilters=1\nsize=1\npad=0\nactivation=linear\nbatch_normalize=0\n\n[avgpool]\n");
    refused("xentmid", 1, "lm: [xent] targets (offset 0, 8 per row, stride 8) do not fit the truth row of 1", D "x.weights",
            "train " D "xentmid.cfg " D "x.weights " D "cycle.tokens");
    snprintf(want, sizeof want, "lm: valid: %s holds 9 ids, needs at least 17", D "cycle.tokens");
    refused("valid9", 1, want, 0, "valid " D "valid2.cfg " D "train.weights " D "cycle.tokens");
    lm_cfg(D "gen0.cfg", 1, 1, 0, 500);
    refused("gen_cache0", 1, "lm: generate: layer 1 [attention] needs cache=1", 0, "generate " D "gen0.cfg " D "train.weights " D "prompt.tokens 5");
    refused("gen_train", 1, "lm: generate: the cfg needs inputs=1, has 8", 0, "generate " D "train.cfg " D "train.weights " D "prompt.tokens 5");
    {
        static const char *bad[] = {"0", "x", "5x", "1000001"};
        int i;
        for(i = 0; i < 4; ++i){
            char tag[32];
            snprintf(tag, sizeof tag, "maxnew%d", i);
            snprintf(w2, sizeof w2, "lm: generate: max_new must be an integer in [1, 1000000], got '%s'", bad[i]);
            refused(tag, 1, w2, 0, "generate " D "gen.cfg " D "train.weights " D "prompt.tokens %s", bad[i]);
        }
    }
}

// ------------------------------------------------------------------ 26 unknown

static void stmt26_unknown(void)
{
    int rc;
    char *e, *o;
    cur = "unknown";
    rc = sh("%s frob -nogpu > " D "frob.out 2> " D "frob.err < /dev/null", bin());
    e = text_of(D "frob.err");
    o = text_of(D "frob.out");
    CHECK(rc == 0 && has_line(e, "Not an option: frob") && o[0] == 0, "status %d, stderr \"%s\"", rc, e);
    free(e);
    free(o);
}

// ------------------------------------------------------------------ 27 gpu_cli

static void stmt27_gpu(void)
{
    cur = "gpu_cli";
#ifdef GPU
    static progress p;
    double gfirst = -1;
    if(train_fresh("gtrain", "-i 0", D "gpu.weights", &p)){
        check_progress(&p, 500, "gpu run");
        loss_bound(&p, "gpu_cli");
        if(p.n > 0) gfirst = p.loss[0];
    }
    stmt23_valid("-i 0", D "gpu.weights", gfirst, 1, "gpu_cli valid");
    stmt24_generate("-i 0", D "gpu.weights", "gpu_cli generate");
#else
    printf("gpu_cli: SKIP (a build without GPU)\n");
#endif
}

int main(void)
{
    atexit(bail);
    gpu_index = -1;
    fixtures();
    stmt21_roundtrip();
    stmt22_train();
    cur = "valid_cli";
    stmt23_valid("-nogpu", D "train.weights", first_loss, 0, "valid_cli");
    cur = "generate_cli";
    stmt24_generate("-nogpu", D "train.weights", "generate_cli");
    stmt25_refusals();
    stmt26_unknown();
    stmt27_gpu();
    finished = 1;
    return m3a_end("lmcli");
}
