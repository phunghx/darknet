// tests/tokenizerref.c -- spec .planmcp/spec-m3b-tokenizer-lm.md statements 1-12: the byte map, the
// pre-tokeniser, BPE, the vocab.json and merges.txt readers, encode/decode refusals and the scale run.
//
// The references here share no code with src/tokenizer.c and have another structure:
//   - the byte map is GPT-2's bs-list construction (a list of printable bytes, then the others appended
//     in ascending order at 256+n), not range formulas;
//   - the pre-tokeniser is a table-driven matcher with regex semantics: one matcher per alternative of
//     GPT-2's pattern, tried in order, and `\s+(?!\S)` is a backtracking loop over the run lengths;
//   - BPE works on the RAW bytes (no byte map: the map is a bijection, so the merge decisions are the
//     same), finds the best pair by scanning the merges list in rank order for the first pair present,
//     and looks the pieces up linearly in the test's own arrays.
// Hand values carry their derivation in the comments, written from the spec. Every input file is written
// to obj/ at run time. A failed check prints "FAIL <name>:"; the last line is "tokenizerref: PASS (N
// checks)" only without failure, and an atexit guard turns an early exit into FAIL plus _exit(1).
#include "m3a.h"
#include "tokenizer.h"

#include <stdint.h>
#include <string.h>
#include <time.h>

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
#define S_(x) x, (sizeof(x) - 1)

#define D "obj/tokref."

// ------------------------------------------------------------------ small helpers

static uint32_t rng_state = 12345u;
static uint32_t rnd(void)
{
    rng_state = rng_state*1664525u + 1013904223u;
    return rng_state >> 8;
}

static void wfile(const char *path, const void *data, size_t len)
{
    FILE *f = fopen(path, "wb");
    if(!f){
        printf("FAIL %s: cannot write %s\n", cur, path);
        exit(2);
    }
    if(len) fwrite(data, 1, len, f);
    fclose(f);
}

static void wstr(const char *path, const char *s) { wfile(path, s, strlen(s)); }

// A growing byte buffer
typedef struct { char *p; size_t n, cap; } buf_t;
static void bput(buf_t *b, const void *s, size_t n)
{
    if(b->n + n + 1 > b->cap){
        b->cap = (b->n + n + 1)*2;
        b->p = realloc(b->p, b->cap);
        if(!b->p) error("tokenizerref: out of memory");
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void bstr(buf_t *b, const char *s) { bput(b, s, strlen(s)); }
static void bfree(buf_t *b) { free(b->p); b->p = 0; b->n = b->cap = 0; }

// ------------------------------------------------------------------ the reference byte map (statement 1)

// GPT-2 bytes_to_unicode: bs = [33..126] + [161..172] + [174..255]; cs = bs[:]; n = 0; for b in 0..255:
// if b not in bs: bs.append(b), cs.append(256 + n), n += 1.
static int ref_b2c[256];
static void ref_byte_map(void)
{
    int bs[256], cs[256], nb = 0, b, i, n = 0;
    for(b = '!'; b <= '~'; ++b) bs[nb++] = b;
    for(b = 0xA1; b <= 0xAC; ++b) bs[nb++] = b;
    for(b = 0xAE; b <= 0xFF; ++b) bs[nb++] = b;
    for(i = 0; i < nb; ++i) cs[i] = bs[i];
    for(b = 0; b < 256; ++b){
        int in = 0;
        for(i = 0; i < nb; ++i) if(bs[i] == b) in = 1;
        if(!in){
            bs[nb] = b;
            cs[nb] = 256 + n;
            ++nb;
            ++n;
        }
    }
    for(i = 0; i < 256; ++i) ref_b2c[bs[i]] = cs[i];
}

static size_t put_utf8(int cp, char *out)
{
    if(cp < 0x80){ out[0] = (char)cp; return 1; }
    if(cp < 0x800){ out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

// The vocab spelling of raw bytes (each byte's codepoint in UTF-8), into out; returns the length
static size_t spell(const char *raw, size_t n, char *out)
{
    size_t i, k = 0;
    for(i = 0; i < n; ++i) k += put_utf8(ref_b2c[(unsigned char)raw[i]], out + k);
    return k;
}

// ------------------------------------------------------------------ vocab / merges writers

// A vocab held as RAW keys (spelled when written); key i has id ids[i]
typedef struct { int n, cap; char **raw; size_t *len; int *id; } rvocab;

static void rv_add(rvocab *v, const char *raw, size_t len, int id)
{
    if(v->n == v->cap){
        v->cap = v->cap ? 2*v->cap : 512;
        v->raw = realloc(v->raw, v->cap*sizeof(char *));
        v->len = realloc(v->len, v->cap*sizeof(size_t));
        v->id = realloc(v->id, v->cap*sizeof(int));
    }
    v->raw[v->n] = malloc(len + 1);
    memcpy(v->raw[v->n], raw, len);
    v->raw[v->n][len] = 0;
    v->len[v->n] = len;
    v->id[v->n] = id;
    ++v->n;
}

static void rv_free(rvocab *v)
{
    int i;
    for(i = 0; i < v->n; ++i) free(v->raw[i]);
    free(v->raw);
    free(v->len);
    free(v->id);
    memset(v, 0, sizeof *v);
}

// the 256 singles, byte b at id b
static void rv_singles(rvocab *v)
{
    int b;
    for(b = 0; b < 256; ++b){
        char c = (char)b;
        rv_add(v, &c, 1, b);
    }
}

// JSON string body of UTF-8 bytes: " and \ escaped, control bytes as \u00XX, the rest raw
static void json_key(buf_t *b, const char *s, size_t n)
{
    size_t i;
    char tmp[8];
    bstr(b, "\"");
    for(i = 0; i < n; ++i){
        unsigned char c = (unsigned char)s[i];
        if(c == '"') bstr(b, "\\\"");
        else if(c == '\\') bstr(b, "\\\\");
        else if(c < 0x20){ snprintf(tmp, sizeof tmp, "\\u%04x", c); bstr(b, tmp); }
        else bput(b, &s[i], 1);
    }
    bstr(b, "\"");
}

static void rv_write(const rvocab *v, const char *path)
{
    buf_t b = {0};
    char *sp = 0;
    size_t cap = 0;
    int i;
    char tmp[32];
    bstr(&b, "{");
    for(i = 0; i < v->n; ++i){
        if(4*v->len[i] + 4 > cap){ cap = 4*v->len[i] + 4; sp = realloc(sp, cap); }
        size_t k = spell(v->raw[i], v->len[i], sp);
        if(i) bstr(&b, ", ");
        json_key(&b, sp, k);
        snprintf(tmp, sizeof tmp, ": %d", v->id[i]);
        bstr(&b, tmp);
    }
    bstr(&b, "}\n");
    wfile(path, b.p, b.n);
    free(sp);
    bfree(&b);
}

// merges as RAW pairs, written spelled, one "A B" per line after "#version: 0.2"
typedef struct { const char *a, *b; } rpair;

static void merges_write(const rpair *m, int n, const char *path)
{
    buf_t b = {0};
    char sp[256];
    int i;
    bstr(&b, "#version: 0.2\n");
    for(i = 0; i < n; ++i){
        bput(&b, sp, spell(m[i].a, strlen(m[i].a), sp));
        bstr(&b, " ");
        bput(&b, sp, spell(m[i].b, strlen(m[i].b), sp));
        bstr(&b, "\n");
    }
    wfile(path, b.p, b.n);
    bfree(&b);
}

static tokenizer *load_ok(const char *vocab, const char *merges)
{
    char err[TOK_ERR_LEN] = "";
    tokenizer *t = tok_load(vocab, merges, err);
    CHECK(t != 0, "tok_load(%s, %s) refused: %s", vocab, merges, err);
    return t;
}

// encode text and compare with want[nw]; returns 1 when equal
static int enc_is(const tokenizer *t, const char *text, size_t len, const int *want, size_t nw, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    int *ids = 0;
    size_t n = 0, i;
    int ok;
    if(!t) return 0;
    if(tok_encode(t, (const unsigned char *)text, len, &ids, &n, err)){
        CHECK(0, "%s: encode refused: %s", what, err);
        return 0;
    }
    ok = n == nw;
    for(i = 0; ok && i < n; ++i) if(ids[i] != want[i]) ok = 0;
    if(!ok){
        printf("  %s: got", what);
        for(i = 0; i < n; ++i) printf(" %d", ids[i]);
        printf(", want");
        for(i = 0; i < nw; ++i) printf(" %d", want[i]);
        printf("\n");
    }
    CHECK(ok, "%s: the ids differ (above)", what);
    free(ids);
    return ok;
}

// ------------------------------------------------------------------ statement 1: byte_map

static void stmt1_byte_map(void)
{
    // spot values from the D5 ranges: 0-32 -> 256-288, 127-160 -> 289-322, 173 -> 323, the rest themselves
    //   10 -> 256+10 = 266; 127 -> 256+33 = 289 (33 bytes 0..32 come first); 160 -> 289+33 = 322
    static const int spot[][2] = {
        {0, 256}, {10, 266}, {32, 288}, {33, 33}, {126, 126}, {127, 289}, {160, 322},
        {161, 161}, {172, 172}, {173, 323}, {174, 174}, {255, 255}};
    static const int not_image[] = {0, 32, 127, 160, 173, 324, 0x400, -1, 0x10FFFF};
    size_t i;
    int b;
    cur = "byte_map";
    for(i = 0; i < sizeof spot/sizeof spot[0]; ++i)
        CHECK(tok_byte_to_cp(spot[i][0]) == spot[i][1], "tok_byte_to_cp(%d) = %d, want %d", spot[i][0], tok_byte_to_cp(spot[i][0]), spot[i][1]);
    for(b = 0; b < 256; ++b){
        CHECK(tok_byte_to_cp(b) == ref_b2c[b], "tok_byte_to_cp(%d) = %d, the reference %d", b, tok_byte_to_cp(b), ref_b2c[b]);
        CHECK(tok_cp_to_byte(ref_b2c[b]) == b, "tok_cp_to_byte(%d) = %d, want %d", ref_b2c[b], tok_cp_to_byte(ref_b2c[b]), b);
    }
    for(i = 0; i < sizeof not_image/sizeof not_image[0]; ++i)
        CHECK(tok_cp_to_byte(not_image[i]) == -1, "tok_cp_to_byte(%d) = %d, want -1", not_image[i], tok_cp_to_byte(not_image[i]));
    CHECK(tok_byte_to_cp(-1) == -1, "tok_byte_to_cp(-1) = %d", tok_byte_to_cp(-1));
    CHECK(tok_byte_to_cp(256) == -1, "tok_byte_to_cp(256) = %d", tok_byte_to_cp(256));
}

// ------------------------------------------------------------------ the reference pre-tokeniser

enum { C_WS, C_LET, C_DIG, C_OTH, C_HIGH };
static unsigned char ref_cls[256];

static void ref_classes(void)
{
    int c;
    const char *ws = " \t\n\v\f\r";
    for(c = 0; c < 256; ++c) ref_cls[c] = c < 0x80 ? C_OTH : C_HIGH;
    for(c = 'a'; c <= 'z'; ++c) ref_cls[c] = C_LET;
    for(c = 'A'; c <= 'Z'; ++c) ref_cls[c] = C_LET;
    for(c = '0'; c <= '9'; ++c) ref_cls[c] = C_DIG;
    for(; *ws; ++ws) ref_cls[(unsigned char)*ws] = C_WS;
}

// 's|'t|'re|'ve|'m|'ll|'d
static size_t m_contraction(const unsigned char *s, size_t len, size_t i)
{
    static const char *alt[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    size_t k;
    for(k = 0; k < sizeof alt/sizeof alt[0]; ++k){
        size_t l = strlen(alt[k]);
        if(i + l <= len && memcmp(s + i, alt[k], l) == 0) return l;
    }
    return 0;
}

// ` ?X+` for the class X: the optional space is tried first (greedy), then without it
static size_t m_space_run(const unsigned char *s, size_t len, size_t i, int x)
{
    size_t j;
    if(s[i] == ' ' && i + 1 < len && ref_cls[s[i + 1]] == x){
        for(j = i + 1; j < len && ref_cls[s[j]] == x; ++j);
        return j - i;
    }
    if(ref_cls[s[i]] == x){
        for(j = i; j < len && ref_cls[s[j]] == x; ++j);
        return j - i;
    }
    return 0;
}

// `\s+(?!\S)`: greedy, then backtrack one length at a time until the lookahead holds
static size_t m_ws_lookahead(const unsigned char *s, size_t len, size_t i)
{
    size_t run = 0, k;
    while(i + run < len && ref_cls[s[i + run]] == C_WS) ++run;
    for(k = run; k >= 1; --k){
        if(i + k == len || ref_cls[s[i + k]] == C_WS) return k;
    }
    return 0;
}

// `\s+`
static size_t m_ws(const unsigned char *s, size_t len, size_t i)
{
    size_t run = 0;
    while(i + run < len && ref_cls[s[i + run]] == C_WS) ++run;
    return run;
}

static size_t ref_pretoken(const unsigned char *s, size_t len, size_t i)
{
    size_t m;
    if((m = m_contraction(s, len, i))) return m;
    if((m = m_space_run(s, len, i, C_LET))) return m;
    if((m = m_space_run(s, len, i, C_DIG))) return m;
    if((m = m_space_run(s, len, i, C_OTH))) return m;
    if((m = m_ws_lookahead(s, len, i))) return m;
    if((m = m_ws(s, len, i))) return m;
    return 1;
}

// The pieces joined by '|' (module or reference); returns 0 if a split is 0 or runs past the end
static int split_join(const unsigned char *s, size_t len, int module, buf_t *out)
{
    size_t i = 0, k;
    out->n = 0;
    bput(out, "", 0);
    while(i < len){
        k = module ? tok_pretoken(s + i, len - i) : ref_pretoken(s, len, i);
        if(k == 0 || k > len - i) return 0;
        if(i) bput(out, "|", 1);
        bput(out, s + i, k);
        i += k;
    }
    return 1;
}

static void show(const char *what, const char *s, size_t n)
{
    size_t i;
    printf("  %s: \"", what);
    for(i = 0; i < n; ++i){
        unsigned char c = (unsigned char)s[i];
        if(c >= 0x20 && c < 0x7F && c != '\\') putchar(c);
        else printf("\\x%02x", c);
    }
    printf("\"\n");
}

// ------------------------------------------------------------------ statement 2: pretoken_table

typedef struct { const char *in; size_t inlen; const char *want; size_t wantlen; } pcase;

static void stmt2_pretoken_table(void)
{
    static const pcase tab[] = {
        {S_(""), S_("")},
        {S_("Hello world"), S_("Hello| world")},
        {S_("it's"), S_("it|'s")},
        {S_("don't"), S_("don|'t")},
        {S_("they're"), S_("they|'re")},
        {S_("we've"), S_("we|'ve")},
        {S_("I'm"), S_("I|'m")},
        {S_("we'll"), S_("we|'ll")},
        {S_("I'd"), S_("I|'d")},
        {S_("I'M"), S_("I|'|M")},            // 'M: the contractions are case-sensitive, so ' is an "other" run
        {S_("'ss"), S_("'s|s")},
        {S_("''s"), S_("''|s")},             // '' is no contraction; the others run is greedy
        {S_("'llama"), S_("'ll|ama")},
        {S_("abc123 45"), S_("abc|123| 45")},
        {S_("x!!? y"), S_("x|!!?| y")},
        {S_(" !!"), S_(" !!")},
        {S_("a  b"), S_("a| | b")},          // run [1,3) is not at the end and has 2 bytes: minus its last
        {S_("a   "), S_("a|   ")},           // a run at the end is whole
        {S_(" "), S_(" ")},
        {S_("a\n\nb"), S_("a|\n|\n|b")},
        {S_("\t\tx"), S_("\t|\t|x")},
        {S_("  's"), S_(" | '|s")},          // " '" is ` ?other+`: the contraction needs ' at the position
        {S_("a \x0b" "b"), S_("a| |\x0b|b")}, // 0x0B is \s
        {S_("a\x00" "b"), S_("a|\x00|b")},   // NUL is "other"
        {S_("9 \x7f"), S_("9| \x7f")},       // DEL is "other"
    };
    size_t i;
    buf_t got = {0}, ref = {0};
    cur = "pretoken_table";
    for(i = 0; i < sizeof tab/sizeof tab[0]; ++i){
        int okm = split_join((const unsigned char *)tab[i].in, tab[i].inlen, 1, &got);
        int okr = split_join((const unsigned char *)tab[i].in, tab[i].inlen, 0, &ref);
        int em = okm && got.n == tab[i].wantlen && memcmp(got.p, tab[i].want, got.n) == 0;
        int er = okr && ref.n == tab[i].wantlen && memcmp(ref.p, tab[i].want, ref.n) == 0;
        if(!em || !er){
            show("input", tab[i].in, tab[i].inlen);
            show("want", tab[i].want, tab[i].wantlen);
            show("module", got.p, got.n);
            show("reference", ref.p, ref.n);
        }
        CHECK(em, "case %zu: the module's split differs (above)", i);
        CHECK(er, "case %zu: the reference's split differs (above)", i);
    }
    CHECK(tok_pretoken((const unsigned char *)"x", 0) == 0, "tok_pretoken(len 0) = %zu", tok_pretoken((const unsigned char *)"x", 0));
    bfree(&got);
    bfree(&ref);
}

// ------------------------------------------------------------------ statement 3: pretoken_random

// The weighted alphabet: letters, the contraction letters again, digits, the six \s bytes, apostrophes,
// punctuation, NUL and DEL
static const char pool[] =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "strvemldstrvemldSTRVEMLD"
    "01234567890123"
    " \t\n\v\f\r    \n\n\t"
    "''''''"
    "!?.,;:-()\"#!!"
    "\x00\x7f\x00\x7f";
#define POOL_N (sizeof pool - 1)

static size_t random_ascii(char *s, size_t maxlen)
{
    size_t n = rnd() % (maxlen + 1), i;
    for(i = 0; i < n; ++i) s[i] = pool[rnd() % POOL_N];
    return n;
}

static void stmt3_pretoken_random(void)
{
    char s[64];
    int k, bad = 0;
    buf_t got = {0}, ref = {0};
    cur = "pretoken_random";
    rng_state = 3u;
    for(k = 0; k < 5000; ++k){
        size_t n = random_ascii(s, 48), i, w;
        int okm = split_join((const unsigned char *)s, n, 1, &got);
        int okr = split_join((const unsigned char *)s, n, 0, &ref);
        int same = okm && okr && got.n == ref.n && memcmp(got.p, ref.p, got.n) == 0;
        // the pieces concatenate back to the input: drop the separators (pieces may hold no '|': the
        // pool has none)
        int back = okm;
        for(i = 0, w = 0; back && i < got.n; ++i){
            if(got.p[i] == '|') continue;
            if(w >= n || got.p[i] != s[w]) back = 0;
            ++w;
        }
        if(w != n) back = 0;
        if((!same || !back) && bad < 5){
            show("input", s, n);
            show("module", got.p, got.n);
            show("reference", ref.p, ref.n);
        }
        if(!same || !back) ++bad;
        CHECK(same, "string %d: module and reference split differently", k);
        CHECK(back, "string %d: the pieces do not concatenate back to the input", k);
    }
    bfree(&got);
    bfree(&ref);
}

// ------------------------------------------------------------------ statement 4: bpe_hand

static void stmt4_bpe_hand(void)
{
    rvocab v = {0};
    tokenizer *t;
    cur = "bpe_hand";

    // Vocab H: singles at id = byte, "ll"=256, "he"=257, "hell"=258; merges: l l (rank 0), h e (1), he ll (2)
    rv_singles(&v);
    rv_add(&v, "ll", 2, 256);
    rv_add(&v, "he", 2, 257);
    rv_add(&v, "hell", 4, 258);
    rv_write(&v, D "H.json");
    wstr(D "H.merges", "#version: 0.2\nl l\nh e\nhe ll\n");
    t = load_ok(D "H.json", D "H.merges");
    {
        // "hello": h e l l o -> (l,l) r0 -> h e ll o -> (h,e) r1 -> he ll o -> (he,ll) r2 -> hell o; o = 111
        static const int w1[] = {258, 111};
        // "hello hello": pre-tokens "hello" and " hello"; " hello" -> [space single = 32] hell o
        static const int w2[] = {258, 111, 32, 258, 111};
        // "llll": all three pairs are (l,l) r0; one left-to-right pass without overlap -> ll ll
        static const int w3[] = {256, 256};
        enc_is(t, S_("hello"), w1, 2, "H hello");
        enc_is(t, S_("hello hello"), w2, 5, "H hello hello");
        enc_is(t, S_("llll"), w3, 2, "H llll");
    }
    tok_free(t);
    rv_free(&v);

    // singles + "ab"=256, "bc"=257; merges a b (0), b c (1): "abc" -> (a,b) r0 beats (b,c) r1 -> ab c; c = 99
    rv_singles(&v);
    rv_add(&v, "ab", 2, 256);
    rv_add(&v, "bc", 2, 257);
    rv_write(&v, D "v2.json");
    wstr(D "v2.merges", "a b\nb c\n");
    t = load_ok(D "v2.json", D "v2.merges");
    { static const int w[] = {256, 99}; enc_is(t, S_("abc"), w, 2, "abc"); }
    tok_free(t);
    rv_free(&v);

    // singles + "aa"=256; merges a a: "aaa" -> the pass merges (0,1), then 2 has no right neighbour -> aa a
    rv_singles(&v);
    rv_add(&v, "aa", 2, 256);
    rv_write(&v, D "v3.json");
    wstr(D "v3.merges", "a a\n");
    t = load_ok(D "v3.json", D "v3.merges");
    { static const int w[] = {256, 97}; enc_is(t, S_("aaa"), w, 2, "aaa"); }
    tok_free(t);
    rv_free(&v);

    // singles + "ab"=256, "aba"=257; merges ab a (0), a b (1): "abab" -> pairs (a,b) r1, (b,a) none, (a,b) r1
    // -> both (a,b) merge -> ab ab; (ab,ab) is no merge -> [256, 256] (aba never forms)
    rv_singles(&v);
    rv_add(&v, "ab", 2, 256);
    rv_add(&v, "aba", 3, 257);
    rv_write(&v, D "v4.json");
    wstr(D "v4.merges", "ab a\na b\n");
    t = load_ok(D "v4.json", D "v4.merges");
    { static const int w[] = {256, 256}; enc_is(t, S_("abab"), w, 2, "abab"); }
    tok_free(t);
    rv_free(&v);

    // singles + "ab"=256, "ba"=257; merges a b: "ba" -> (b,a) is absent and never merges -> b a = [98, 97]
    rv_singles(&v);
    rv_add(&v, "ab", 2, 256);
    rv_add(&v, "ba", 2, 257);
    rv_write(&v, D "v5.json");
    wstr(D "v5.merges", "a b\n");
    t = load_ok(D "v5.json", D "v5.merges");
    { static const int w[] = {98, 97}; enc_is(t, S_("ba"), w, 2, "ba"); }
    tok_free(t);
    rv_free(&v);
}

// ------------------------------------------------------------------ the reference BPE (raw bytes)

typedef struct { const char *p; size_t n; } piece;

// rv: the vocab (raw keys); m[nm]: the merges in rank order (raw). ids appended to out (cap enough).
static size_t ref_bpe_pretoken(const char *s, size_t len, const rpair *m, const size_t *ma, const size_t *mb, int nm,
                               const rvocab *rv, int *out)
{
    piece *sym = malloc((len + 1)*sizeof(piece)), *nsym_buf = malloc((len + 1)*sizeof(piece));
    int nsym = (int)len, i, r, j;
    size_t k = 0;
    for(i = 0; i < nsym; ++i){ sym[i].p = s + i; sym[i].n = 1; }
    for(;;){
        int best = -1;
        for(r = 0; r < nm && best < 0; ++r){
            for(i = 0; i + 1 < nsym; ++i){
                if(sym[i].n == ma[r] && sym[i + 1].n == mb[r] && memcmp(sym[i].p, m[r].a, ma[r]) == 0 && memcmp(sym[i + 1].p, m[r].b, mb[r]) == 0){
                    best = r;
                    break;
                }
            }
        }
        if(best < 0) break;
        for(i = 0, j = 0; i < nsym; ){
            if(i + 1 < nsym && sym[i].n == ma[best] && sym[i + 1].n == mb[best] && memcmp(sym[i].p, m[best].a, ma[best]) == 0 &&
               memcmp(sym[i + 1].p, m[best].b, mb[best]) == 0){
                nsym_buf[j].p = sym[i].p;
                nsym_buf[j].n = sym[i].n + sym[i + 1].n;
                i += 2;
            } else {
                nsym_buf[j] = sym[i];
                i += 1;
            }
            ++j;
        }
        nsym = j;
        memcpy(sym, nsym_buf, (size_t)nsym*sizeof(piece));
    }
    for(i = 0; i < nsym; ++i){
        int id = -1;
        for(j = 0; j < rv->n; ++j){
            if(rv->len[j] == sym[i].n && memcmp(rv->raw[j], sym[i].p, sym[i].n) == 0){ id = rv->id[j]; break; }
        }
        out[k++] = id;
    }
    free(sym);
    free(nsym_buf);
    return k;
}

static size_t ref_encode(const char *s, size_t len, const rpair *m, const size_t *ma, const size_t *mb, int nm, const rvocab *rv, int *out)
{
    size_t i = 0, k = 0, p;
    while(i < len){
        p = ref_pretoken((const unsigned char *)s, len, i);
        k += ref_bpe_pretoken(s + i, p, m, ma, mb, nm, rv, out + k);
        i += p;
    }
    return k;
}

// ------------------------------------------------------------------ statement 5: bpe_random

static const rpair rmerges[] = {
    {"t", "h"}, {" ", "t"}, {"h", "e"}, {" t", "he"}, {"i", "n"}, {" ", "a"}, {"e", "r"}, {"a", "n"}, {"o", "n"}, {"r", "e"},
    {"th", "e"}, {" ", "s"}, {"in", "g"}, {"e", "s"}, {"o", "r"}, {" ", "w"}, {"a", "t"}, {"e", "n"}, {" ", "c"}, {"i", "s"},
    {" ", "o"}, {" ", "b"}, {"l", "l"}, {"e", "d"}, {" ", "f"}, {"i", "t"}, {"a", "r"}, {" a", "n"}, {" an", "d"}, {" ", "m"},
    {"1", "2"}, {"12", "3"}, {" ", "1"}, {"'", "s"}, {"!", "!"}, {"\n", "\n"}, {" ", " "}, {"  ", " "}, {"o", "u"}, {"ou", "t"},
    {" ", "out"}, {"s", "t"}, {"a", "a"}, {"aa", "a"}, {"l", "o"}, {"he", "llo"}, {"ll", "o"}, {" ", "he"},
    {" he", "llo"}, {" w", "or"}, {"l", "d"}, {" wor", "ld"}, {"\t", "\t"}, {"?", "!"}, {"9", "9"}, {" 1", "2"},
};
#define NRM ((int)(sizeof rmerges/sizeof rmerges[0]))

static const char rpool[] =
    "thethethe and andinging hello hello world out out 123 12 99 's 's !! ?! aaa"
    "abcdefghijklmnopqrstuvwxyz ABCDEFG 0123456789 \t\n\n\t  '!?.,-";
#define RPOOL_N (sizeof rpool - 1)

static void stmt5_bpe_random(void)
{
    rvocab v = {0};
    size_t ma[NRM], mb[NRM];
    tokenizer *t;
    char s[80];
    int k, i, shown = 0;
    int ref[160];
    char err[TOK_ERR_LEN];
    cur = "bpe_random";
    CHECK(NRM >= 40, "only %d merges", NRM);
    rv_singles(&v);
    for(i = 0; i < NRM; ++i){
        char res[32];
        ma[i] = strlen(rmerges[i].a);
        mb[i] = strlen(rmerges[i].b);
        memcpy(res, rmerges[i].a, ma[i]);
        memcpy(res + ma[i], rmerges[i].b, mb[i]);
        rv_add(&v, res, ma[i] + mb[i], 256 + i);
    }
    rv_write(&v, D "r.json");
    merges_write(rmerges, NRM, D "r.merges");
    t = load_ok(D "r.json", D "r.merges");
    if(!t){ rv_free(&v); return; }
    CHECK(tok_merge_count(t) == NRM, "tok_merge_count %d, want %d", tok_merge_count(t), NRM);
    rng_state = 5u;
    for(k = 0; k < 2000; ++k){
        size_t n = rnd() % 64, j, nr, ni = 0, ni2 = 0, nt = 0, ni3 = 0;
        int *ids = 0, *ids2 = 0, *ids3 = 0;
        unsigned char *text = 0;
        int same, ok;
        // mostly runs copied from the pool, some single random ASCII bytes
        for(j = 0; j < n; ){
            if(rnd() % 8 == 0){ s[j++] = (char)(rnd() % 128); continue; }
            size_t at = rnd() % RPOOL_N, l = 1 + rnd() % 6;
            while(l-- && j < n && at < RPOOL_N) s[j++] = rpool[at++];
        }
        nr = ref_encode(s, n, rmerges, ma, mb, NRM, &v, ref);
        ok = !tok_encode(t, (const unsigned char *)s, n, &ids, &ni, err);
        CHECK(ok, "string %d: encode refused: %s", k, err);
        if(!ok) continue;
        same = ni == nr;
        for(j = 0; same && j < ni; ++j) if(ids[j] != ref[j]) same = 0;
        if(!same && shown++ < 5){
            show("input", s, n);
            printf("  module:");
            for(j = 0; j < ni; ++j) printf(" %d", ids[j]);
            printf("\n  reference:");
            for(j = 0; j < nr; ++j) printf(" %d", ref[j]);
            printf("\n");
        }
        CHECK(same, "string %d: module and reference ids differ", k);
        ok = !tok_decode(t, ids, ni, &text, &nt, err);
        CHECK(ok && nt == n && (n == 0 || memcmp(text, s, n) == 0), "string %d: decode(encode(s)) != s (%s)", k, ok ? "bytes" : err);
        ok = ok && !tok_encode(t, text, nt, &ids2, &ni2, err);
        same = ok && ni2 == ni;
        for(j = 0; same && j < ni; ++j) if(ids2[j] != ids[j]) same = 0;
        CHECK(same, "string %d: encode(decode(ids)) != ids", k);
        ok = !tok_encode(t, (const unsigned char *)s, n, &ids3, &ni3, err);
        same = ok && ni3 == ni;
        for(j = 0; same && j < ni; ++j) if(ids3[j] != ids[j]) same = 0;
        CHECK(same, "string %d: a second encode differs", k);
        free(ids);
        free(ids2);
        free(ids3);
        free(text);
    }
    tok_free(t);
    rv_free(&v);
}

// ------------------------------------------------------------------ statement 6: json_ok

static void stmt6_json_ok(void)
{
    // the keys as written, and their decoded UTF-8; id = position
    static const struct { const char *json; const char *dec; size_t declen; } keys[] = {
        {"\\\"", S_("\"")}, {"\\\\", S_("\\")}, {"\\/", S_("/")}, {"\\b", S_("\b")}, {"\\f", S_("\f")},
        {"\\n", S_("\n")}, {"\\r", S_("\r")}, {"\\t", S_("\t")}, {"\\u0041", S_("A")},
        {"\\u0120x", S_("\xc4\xa0x")},       // U+0120 = 0xC4 0xA0 in UTF-8
        {"\\u00e9", S_("\xc3\xa9")}, {"\\u00EA", S_("\xc3\xaa")}, {"\xc3\xab", S_("\xc3\xab")},
    };
    const int nk = (int)(sizeof keys/sizeof keys[0]);
    static const char *ws[] = {" ", "\t", "\r\n", "\n ", " \t\r"};
    buf_t b = {0};
    tokenizer *t;
    int i;
    char tmp[32];
    cur = "json_ok";
    bstr(&b, " \r\n{\t");
    for(i = 0; i < nk; ++i){
        if(i){ bstr(&b, ws[i % 5]); bstr(&b, ","); bstr(&b, ws[(i + 1) % 5]); }
        bstr(&b, "\""); bstr(&b, keys[i].json); bstr(&b, "\"");
        bstr(&b, ws[(i + 2) % 5]); bstr(&b, ":"); bstr(&b, ws[(i + 3) % 5]);
        snprintf(tmp, sizeof tmp, "%d", i);
        bstr(&b, tmp);
    }
    bstr(&b, "\n}\r\n\t ");
    wfile(D "ok.json", b.p, b.n);
    wstr(D "empty.merges", "");
    t = load_ok(D "ok.json", D "empty.merges");
    if(t){
        CHECK(tok_vocab_size(t) == nk, "tok_vocab_size %d, want %d", tok_vocab_size(t), nk);
        for(i = 0; i < nk; ++i){
            size_t len = 0;
            const char *k;
            CHECK(tok_id_of(t, keys[i].dec, keys[i].declen) == i, "key %s: tok_id_of %d, want %d", keys[i].json, tok_id_of(t, keys[i].dec, keys[i].declen), i);
            k = tok_key(t, i, &len);
            CHECK(k && len == keys[i].declen && memcmp(k, keys[i].dec, len) == 0, "key %s: tok_key(%d) does not round-trip", keys[i].json, i);
        }
        CHECK(tok_key(t, nk, 0) == 0 && tok_key(t, -1, 0) == 0, "tok_key outside [0, n) is not NULL");
        CHECK(tok_id_of(t, "zz", 2) == -1, "tok_id_of of an absent key is not -1");
        tok_free(t);
    }
    // the longest keys: 1024 'a', and 512 \u0120 (2 bytes each = 1024 bytes)
    b.n = 0;
    bstr(&b, "{\"");
    for(i = 0; i < 1024; ++i) bstr(&b, "a");
    bstr(&b, "\": 0, \"");
    for(i = 0; i < 512; ++i) bstr(&b, "\\u0120");
    bstr(&b, "\": 1}");
    wfile(D "long.json", b.p, b.n);
    t = load_ok(D "long.json", D "empty.merges");
    if(t){
        char k1[1024], k2[1024];
        memset(k1, 'a', 1024);
        for(i = 0; i < 512; ++i){ k2[2*i] = (char)0xC4; k2[2*i + 1] = (char)0xA0; }
        CHECK(tok_id_of(t, k1, 1024) == 0, "the 1024-byte 'a' key: tok_id_of %d", tok_id_of(t, k1, 1024));
        CHECK(tok_id_of(t, k2, 1024) == 1, "the 512 x U+0120 key: tok_id_of %d", tok_id_of(t, k2, 1024));
        tok_free(t);
    }
    bfree(&b);
}

// ------------------------------------------------------------------ statement 7: json_refused

static void refuse_vocab(const char *body, size_t len, const char *want, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    tokenizer *t;
    wfile(D "bad.json", body, len);
    t = tok_load(D "bad.json", D "empty.merges", err);
    CHECK(t == 0, "%s: tok_load accepted it", what);
    CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    tok_free(t);
}

static void stmt7_json_refused(void)
{
    static const struct { const char *body; size_t len; const char *want; } tab[] = {
        {S_("[]"), "vocab: byte 0: expected '{'"},
        {S_(""), "vocab: byte 0: unexpected end of file"},
        {S_("{\"a\":{}}"), "vocab: byte 5: nested object"},
        {S_("{\"a\":[0]}"), "vocab: byte 5: array"},
        {S_("{\"a\\q\":0}"), "vocab: byte 3: bad escape"},           // the backslash is byte 3
        {S_("{\"\\u12G4\":0}"), "vocab: byte 2: bad escape"},
        {S_("{\"\\uD800\":0}"), "vocab: byte 2: bad escape"},
        {S_("{\"a\":0,\"a\":1}"), "vocab: byte 7: duplicate key"},   // the second key's quote
        {S_("{\"\\u00e9\":0,\"\xc3\xa9\":1}"), "vocab: byte 12: duplicate key"},  // 1 + 8 ("\u00e9") + ":0," = 12
        {S_("{\"a\":1.5}"), "vocab: byte 5: value is not a non-negative integer"},
        {S_("{\"a\":-1}"), "vocab: byte 5: value is not a non-negative integer"},
        {S_("{\"a\":\"1\"}"), "vocab: byte 5: value is not a non-negative integer"},
        {S_("{\"a\":01}"), "vocab: byte 5: value is not a non-negative integer"},
        {S_("{\"a\":1234567890}"), "vocab: byte 5: value is not a non-negative integer"},
        {S_("{\"a\":true}"), "vocab: byte 5: value is not a non-negative integer"},
        {S_("{\"a\x01\":0}"), "vocab: byte 3: control character in string"},
        {S_("{\"\xc3\x28\":0}"), "vocab: byte 2: invalid UTF-8"},
        {S_("{\"\xc0\xaf\":0}"), "vocab: byte 2: invalid UTF-8"},
        {S_("{\"\xed\xa0\x80\":0}"), "vocab: byte 2: invalid UTF-8"},
        {S_("{\"a\":0,}"), "vocab: byte 7: syntax error"},
        {S_("{\"a\" 0}"), "vocab: byte 5: syntax error"},
        {S_("{\"a\":0} x"), "vocab: byte 8: syntax error"},
        {S_("{a:0}"), "vocab: byte 1: syntax error"},
        {S_("{\"a\":0"), "vocab: byte 6: unexpected end of file"},
        {S_("{\"ab"), "vocab: byte 4: unexpected end of file"},
        {S_("{}"), "vocab: no entries"},
        {S_("{\"a\":1}"), "vocab: id 1 is not below the entry count 1"},
        {S_("{\"a\":0,\"b\":0}"), "vocab: id 0 is given twice"},
    };
    size_t i;
    buf_t b = {0};
    char tmp[64], err[TOK_ERR_LEN] = "", want[600];
    int k;
    cur = "json_refused";
    for(i = 0; i < sizeof tab/sizeof tab[0]; ++i){
        snprintf(tmp, sizeof tmp, "case %zu", i);
        refuse_vocab(tab[i].body, tab[i].len, tab[i].want, tmp);
    }
    // a 1025-byte key, and 513 \u0120 (1026 bytes): both at the key's quote, byte 1
    bstr(&b, "{\"");
    for(k = 0; k < 1025; ++k) bstr(&b, "a");
    bstr(&b, "\":0}");
    refuse_vocab(b.p, b.n, "vocab: byte 1: key longer than 1024 bytes", "1025-byte key");
    b.n = 0;
    bstr(&b, "{\"");
    for(k = 0; k < 513; ++k) bstr(&b, "\\u0120");
    bstr(&b, "\":0}");
    refuse_vocab(b.p, b.n, "vocab: byte 1: key longer than 1024 bytes", "513 x \\u0120");
    // 1048577 entries
    b.n = 0;
    bstr(&b, "{");
    for(k = 0; k < 1048577; ++k){
        snprintf(tmp, sizeof tmp, k ? ",\"k%d\":%d" : "\"k%d\":%d", k, k);
        bstr(&b, tmp);
    }
    bstr(&b, "}");
    refuse_vocab(b.p, b.n, "vocab: more than 1048576 entries", "1048577 entries");
    bfree(&b);
    // a missing path
    remove(D "missing.json");
    {
        tokenizer *t = tok_load(D "missing.json", D "empty.merges", err);
        snprintf(want, sizeof want, "cannot open %s", D "missing.json");
        CHECK(t == 0 && strcmp(err, want) == 0, "missing vocab: \"%s\", want \"%s\"", err, want);
        tok_free(t);
    }
}

// ------------------------------------------------------------------ statement 8: merges

static void refuse_merges(const char *body, const char *want, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    tokenizer *t;
    wstr(D "bad.merges", body);
    t = tok_load(D "r.json", D "bad.merges", err);
    CHECK(t == 0, "%s: tok_load accepted it", what);
    CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    tok_free(t);
}

static void stmt8_merges(void)
{
    rvocab v = {0};
    tokenizer *t;
    char err[TOK_ERR_LEN] = "", want[600];
    cur = "merges";
    // singles + "bc"=256, "ab"=257
    rv_singles(&v);
    rv_add(&v, "bc", 2, 256);
    rv_add(&v, "ab", 2, 257);
    rv_write(&v, D "m.json");

    // "#version: 0.2" skipped on line 1: b c is rank 0, a b rank 1: "abc" -> (b,c) wins -> a bc = [97, 256]
    wstr(D "m1.merges", "#version: 0.2\nb c\na b\n");
    t = load_ok(D "m.json", D "m1.merges");
    if(t){
        static const int w[] = {97, 256};
        CHECK(tok_merge_count(t) == 2, "m1: %d merges, want 2", tok_merge_count(t));
        enc_is(t, S_("abc"), w, 2, "m1 abc");
        tok_free(t);
    }
    // the order decides, not the text: a b first -> ab c = [257, 99]
    wstr(D "m2.merges", "#version: 0.2\na b\nb c\n");
    t = load_ok(D "m.json", D "m2.merges");
    if(t){
        static const int w[] = {257, 99};
        enc_is(t, S_("abc"), w, 2, "m2 abc");
        tok_free(t);
    }
    // #version on line 2 is a merge (rank 1): 2 merges; a last line without LF counts
    wstr(D "m3.merges", "a b\n#version x");
    t = load_ok(D "m.json", D "m3.merges");
    if(t){ CHECK(tok_merge_count(t) == 2, "m3: %d merges, want 2", tok_merge_count(t)); tok_free(t); }
    // "#version: 0.2" twice: line 1 skipped, line 2 is the merge ("#version:", "0.2")
    wstr(D "m4.merges", "#version: 0.2\n#version: 0.2\n");
    t = load_ok(D "m.json", D "m4.merges");
    if(t){ CHECK(tok_merge_count(t) == 1, "m4: %d merges, want 1", tok_merge_count(t)); tok_free(t); }
    // "a  b\r\n" is one merge (fields are runs of non-space; one trailing CR dropped): "ab" -> [257]
    wstr(D "m5.merges", "a  b\r\n");
    t = load_ok(D "m.json", D "m5.merges");
    if(t){
        static const int w[] = {257};
        CHECK(tok_merge_count(t) == 1, "m5: %d merges, want 1", tok_merge_count(t));
        enc_is(t, S_("ab"), w, 1, "m5 ab");
        tok_free(t);
    }
    // a final LF adds no line
    wstr(D "m6.merges", "a b\n");
    t = load_ok(D "m.json", D "m6.merges");
    if(t){ CHECK(tok_merge_count(t) == 1, "m6: %d merges, want 1", tok_merge_count(t)); tok_free(t); }
    // an empty file and "#version: 0.2\n": 0 merges, every piece a single byte
    wstr(D "m7.merges", "");
    t = load_ok(D "m.json", D "m7.merges");
    if(t){
        static const int w[] = {97, 98, 99};
        CHECK(tok_merge_count(t) == 0, "empty: %d merges", tok_merge_count(t));
        enc_is(t, S_("abc"), w, 3, "empty merges abc");
        tok_free(t);
    }
    wstr(D "m8.merges", "#version: 0.2\n");
    t = load_ok(D "m.json", D "m8.merges");
    if(t){
        static const int w[] = {97, 98, 99};
        CHECK(tok_merge_count(t) == 0, "version only: %d merges", tok_merge_count(t));
        enc_is(t, S_("abc"), w, 3, "version-only merges abc");
        tok_free(t);
    }
    rv_free(&v);

    refuse_merges("a b c", "merges: line 1: expected 2 fields, got 3", "3 fields");
    refuse_merges("#version: 0.2\na b\nab\n", "merges: line 3: expected 2 fields, got 1", "1 field");
    refuse_merges("a b\n\nb c\n", "merges: line 2: expected 2 fields, got 0", "empty line");
    refuse_merges("a b\nc d\na b\n", "merges: line 3: duplicate pair (first at line 1)", "duplicate");
    remove(D "missing.merges");
    t = tok_load(D "r.json", D "missing.merges", err);
    snprintf(want, sizeof want, "cannot open %s", D "missing.merges");
    CHECK(t == 0 && strcmp(err, want) == 0, "missing merges: \"%s\", want \"%s\"", err, want);
    tok_free(t);
}

// ------------------------------------------------------------------ statement 9: encode_refused

static void refuse_encode(const tokenizer *t, const char *text, size_t len, const char *want, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    int *ids = (int *)&err;   // a non-NULL value: it must come back NULL
    size_t n = 7;
    int rc;
    if(!t) return;
    rc = tok_encode(t, (const unsigned char *)text, len, &ids, &n, err);
    CHECK(rc == -1, "%s: encode returned %d", what, rc);
    CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    CHECK(ids == 0 && n == 0, "%s: an output came back on a refusal", what);
}

static void stmt9_encode_refused(void)
{
    rvocab v = {0};
    tokenizer *t;
    int b;
    cur = "encode_refused";
    t = load_ok(D "H.json", D "H.merges");
    refuse_encode(t, S_("ab\x80" "c"), "encode: byte 2 is 0x80, not ASCII", "0x80");
    refuse_encode(t, S_("ab\xc3\xa9"), "encode: byte 2 is 0xC3, not ASCII", "0xC3");
    tok_free(t);
    // H without "hell" (n = 258): "hello" merges to hell o and hell is no key
    rv_singles(&v);
    rv_add(&v, "ll", 2, 256);
    rv_add(&v, "he", 2, 257);
    rv_write(&v, D "Hnohell.json");
    rv_free(&v);
    t = load_ok(D "Hnohell.json", D "H.merges");
    refuse_encode(t, S_("hello"), "encode: piece \"hell\" at byte 0 is not in the vocab", "no hell");
    tok_free(t);
    // singles without z, ids dense in byte order: bytes 0..121 at ids 0..121, bytes 123..255 at 122..254
    for(b = 0; b < 256; ++b){
        char c = (char)b;
        if(b == 'z') continue;
        rv_add(&v, &c, 1, b < 'z' ? b : b - 1);
    }
    rv_write(&v, D "noz.json");
    rv_free(&v);
    t = load_ok(D "noz.json", D "empty.merges");
    refuse_encode(t, S_("az"), "encode: piece \"z\" at byte 1 is not in the vocab", "no z");
    tok_free(t);
}

// ------------------------------------------------------------------ statement 10: decode

static void refuse_decode(const tokenizer *t, const int *ids, size_t n, const char *want, const char *what)
{
    char err[TOK_ERR_LEN] = "";
    unsigned char *text = (unsigned char *)err;
    size_t len = 7;
    int rc;
    if(!t) return;
    rc = tok_decode(t, ids, n, &text, &len, err);
    CHECK(rc == -1, "%s: decode returned %d", what, rc);
    CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    CHECK(text == 0 && len == 0, "%s: an output came back on a refusal", what);
}

static void stmt10_decode(void)
{
    buf_t b = {0};
    char sp[8], tmp[32], err[TOK_ERR_LEN] = "";
    tokenizer *t;
    int i, ids[256];
    unsigned char *text = 0;
    size_t len = 0;
    cur = "decode";
    // the singles plus "\u0400"=256, "\u0144"=257 and a raw-space key " "=258 (n = 259)
    bstr(&b, "{");
    for(i = 0; i < 256; ++i){
        char c = (char)i;
        size_t k = spell(&c, 1, sp);
        if(i) bstr(&b, ",");
        json_key(&b, sp, k);
        snprintf(tmp, sizeof tmp, ":%d", i);
        bstr(&b, tmp);
    }
    bstr(&b, ",\"\\u0400\":256,\"\\u0144\":257,\" \":258}");
    wfile(D "dec.json", b.p, b.n);
    bfree(&b);
    t = load_ok(D "dec.json", D "empty.merges");
    if(!t) return;
    CHECK(tok_vocab_size(t) == 259, "n = %d, want 259", tok_vocab_size(t));
    for(i = 0; i < 256; ++i) ids[i] = i;
    {
        int ok = !tok_decode(t, ids, 256, &text, &len, err), allin = ok && len == 256;
        for(i = 0; allin && i < 256; ++i) if(text[i] != (unsigned char)i) allin = 0;
        CHECK(allin, "ids 0..255 do not decode to bytes 0..255 (%s)", ok ? "bytes" : err);
        CHECK(ok && len == 256 && text[10] == '\n' && text[255] == 0xFF, "ids 10 and 255 do not give \\n and \\xff");
        free(text);
        text = (unsigned char *)err;
        ok = !tok_decode(t, ids, 0, &text, &len, err);
        CHECK(ok && len == 0 && text == 0, "0 ids do not give 0 bytes and NULL");
    }
    {
        static const int a[] = {259}, bm[] = {-1}, c[] = {256}, d[] = {5, 257}, e[] = {258};
        refuse_decode(t, a, 1, "decode: id 259 at position 0 is outside [0, 259)", "[259]");
        refuse_decode(t, bm, 1, "decode: id -1 at position 0 is outside [0, 259)", "[-1]");
        refuse_decode(t, c, 1, "decode: id 256 at position 0: codepoint U+0400 is not in the byte map", "[256]");
        refuse_decode(t, d, 2, "decode: id 257 at position 1: codepoint U+0144 is not in the byte map", "[5, 257]");
        refuse_decode(t, e, 1, "decode: id 258 at position 0: codepoint U+0020 is not in the byte map", "[258]");
    }
    tok_free(t);
}

// ------------------------------------------------------------------ statement 11: files_twice

static void stmt11_files_twice(void)
{
    tokenizer *a, *b, *c;
    char err[TOK_ERR_LEN];
    int i, same = 1;
    cur = "files_twice";
    a = load_ok(D "r.json", D "r.merges");
    b = load_ok(D "r.json", D "r.merges");
    if(a && b){
        same = tok_vocab_size(a) == tok_vocab_size(b) && tok_merge_count(a) == tok_merge_count(b);
        for(i = 0; same && i < tok_vocab_size(a); ++i){
            size_t la = 0, lb = 0;
            const char *ka = tok_key(a, i, &la), *kb = tok_key(b, i, &lb);
            if(!ka || !kb || la != lb || memcmp(ka, kb, la) != 0) same = 0;
        }
        CHECK(same, "two loads of the same files give different tok_key tables");
    }
    tok_free(a);
    tok_free(b);
    // a failed load (the vocab is good, the merges refused) leaks nothing: ASan's leak check reports it
    wstr(D "bad.merges", "a b c\n");
    c = tok_load(D "r.json", D "bad.merges", err);
    CHECK(c == 0, "the failed load returned a tokenizer");
    tok_free(c);
}

// ------------------------------------------------------------------ statement 12: scale

#define SC_MERGES 50000
#define SC_N      (256 + SC_MERGES + 1)
#define SC_HASH   (1u << 17)

static uint32_t fnv(const char *s, size_t n)
{
    uint32_t h = 2166136261u;
    size_t i;
    for(i = 0; i < n; ++i){ h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h;
}

static int is_lower_run(const char *s, size_t n, size_t from)
{
    size_t i;
    for(i = from; i < n; ++i) if(s[i] < 'a' || s[i] > 'z') return 0;
    return n > from;
}

static void stmt12_scale(void)
{
    rvocab v = {0};
    static int hash[SC_HASH];
    static rpair mg[SC_MERGES];
    static size_t ma[SC_MERGES], mb[SC_MERGES];
    int *word = malloc(SC_N*sizeof(int)), nword = 0;     // letters-only entries
    int *sword = malloc(SC_N*sizeof(int)), nsword = 0;   // " " + letters entries
    int k, i;
    char res[64];
    cur = "scale";
    memset(hash, -1, sizeof hash);
    rv_singles(&v);
    for(i = 'a'; i <= 'z'; ++i) word[nword++] = i;
    for(i = 0; i < 256; ++i){
        uint32_t h = fnv(v.raw[i], 1) & (SC_HASH - 1);
        while(hash[h] >= 0) h = (h + 1) & (SC_HASH - 1);
        hash[h] = i;
    }
    // 50000 merges, each of two earlier entries: a = a word, a spaced word or the space; b = a word;
    // the result must be new (so the pair is new too) and at most 24 bytes
    rng_state = 12u;
    for(k = 0; k < SC_MERGES; ){
        int a, b, recent = rnd() % 2;
        uint32_t r = rnd() % 10;
        if(r < 2) a = ' ';
        else if(r < 5 && nsword) a = sword[recent ? nsword - 1 - (int)(rnd() % (nsword < 64 ? nsword : 64)) : (int)(rnd() % nsword)];
        else a = word[recent ? nword - 1 - (int)(rnd() % (nword < 64 ? nword : 64)) : (int)(rnd() % nword)];
        b = word[(rnd() % 3) ? (int)(rnd() % nword) : nword - 1 - (int)(rnd() % (nword < 32 ? nword : 32))];
        size_t la = v.len[a], lb = v.len[b];
        if(la + lb > 24) continue;
        memcpy(res, v.raw[a], la);
        memcpy(res + la, v.raw[b], lb);
        uint32_t h = fnv(res, la + lb) & (SC_HASH - 1);
        int dup = 0;
        while(hash[h] >= 0){
            int e = hash[h];
            if(v.len[e] == la + lb && memcmp(v.raw[e], res, la + lb) == 0){ dup = 1; break; }
            h = (h + 1) & (SC_HASH - 1);
        }
        if(dup) continue;
        rv_add(&v, res, la + lb, 256 + k);
        hash[h] = v.n - 1;
        mg[k].a = v.raw[a];
        mg[k].b = v.raw[b];
        ma[k] = la;
        mb[k] = lb;
        if(res[0] == ' ') sword[nsword++] = v.n - 1;
        else if(is_lower_run(res, la + lb, 0)) word[nword++] = v.n - 1;
        ++k;
    }
    rv_add(&v, "<|endoftext|>", 13, 50256);
    rv_write(&v, D "scale.json");
    {
        // the merges file: mg[k].a / .b point into v.raw, which rv_add may have moved (realloc of the
        // pointer array, not of the strings): the strings themselves are stable
        buf_t b = {0};
        char sp[128];
        bstr(&b, "#version: 0.2\n");
        for(k = 0; k < SC_MERGES; ++k){
            bput(&b, sp, spell(mg[k].a, ma[k], sp));
            bstr(&b, " ");
            bput(&b, sp, spell(mg[k].b, mb[k], sp));
            bstr(&b, "\n");
        }
        wfile(D "scale.merges", b.p, b.n);
        bfree(&b);
    }
    // 1 MiB of ASCII text: spaced words and words from the vocab, digits, punctuation, newlines
    size_t tl = 1u << 20, tn = 0;
    char *text = malloc(tl + 64);
    while(tn < tl){
        uint32_t r = rnd() % 20;
        const char *w;
        size_t l;
        if(r < 12){ int e = sword[rnd() % nsword]; w = v.raw[e]; l = v.len[e]; }
        else if(r < 17){ int e = word[rnd() % nword]; w = v.raw[e]; l = v.len[e]; }
        else if(r < 18){ w = " 2024"; l = 5; }
        else if(r < 19){ w = ", "; l = 2; }
        else { w = ".\n"; l = 2; }
        if(tn + l > tl) l = tl - tn;
        memcpy(text + tn, w, l);
        tn += l;
    }
    {
        char err[TOK_ERR_LEN] = "";
        int *ids = 0, *ids512 = 0, *ref = malloc(1024*sizeof(int));
        size_t n = 0, n512 = 0, nr, j;
        clock_t t0 = clock();
        tokenizer *t = tok_load(D "scale.json", D "scale.merges", err);
        int ok = t != 0 && !tok_encode(t, (const unsigned char *)text, tn, &ids, &n, err);
        double sec = (double)(clock() - t0)/CLOCKS_PER_SEC;
        CHECK(ok, "load or encode refused: %s", err);
        printf("scale: tok_load + tok_encode of %zu bytes: %.3f s CPU (bound 20 s), %zu ids, vocab %d, merges %d\n",
               tn, sec, n, t ? tok_vocab_size(t) : -1, t ? tok_merge_count(t) : -1);
#if defined(__SANITIZE_ADDRESS__)
#define TOKREF_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TOKREF_ASAN 1
#endif
#endif
#ifdef TOKREF_ASAN
        printf("scale: the time bound is not gated under ASan\n");
#else
        CHECK(sec < 20.0, "%.3f s CPU, bound 20 s", sec);
#endif
        if(t){
            CHECK(tok_vocab_size(t) == SC_N && tok_merge_count(t) == SC_MERGES, "vocab %d merges %d", tok_vocab_size(t), tok_merge_count(t));
            ok = !tok_encode(t, (const unsigned char *)text, 512, &ids512, &n512, err);
            nr = ref_encode(text, 512, mg, ma, mb, SC_MERGES, &v, ref);
            int same = ok && n512 == nr;
            for(j = 0; same && j < nr; ++j) if(ids512[j] != ref[j]) same = 0;
            CHECK(same, "the first 512 bytes: module %zu ids, reference %zu ids, not the same", n512, nr);
            tok_free(t);
        }
        free(ids);
        free(ids512);
        free(ref);
    }
    free(text);
    free(word);
    free(sword);
    rv_free(&v);
}

int main(void)
{
    atexit(bail);
    gpu_index = -1;
    ref_byte_map();
    ref_classes();
    stmt1_byte_map();
    stmt2_pretoken_table();
    stmt3_pretoken_random();
    stmt4_bpe_hand();
    stmt5_bpe_random();
    stmt6_json_ok();
    stmt7_json_refused();
    stmt8_merges();
    stmt9_encode_refused();
    stmt10_decode();
    stmt11_files_twice();
    stmt12_scale();
    finished = 1;
    return m3a_end("tokenizerref");
}
