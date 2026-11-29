// The packed label file of the COCO training data (M2d1, .planmcp/spec-m2d1-train-data.md statements 1 to 7): the C reader
// (src/ayolo_data.c) and the converter tools/coco2darknet.py, on the golden dataset tests/golden/ay_basic.{json,ayl} (spec D29), on
// hand-made files and on mutations of the golden. Run from the repository root.
//
//   1 table       the golden read: counts, objects, boxes and polygons bit for bit; find by basename (also on an unsorted file)
//   2 reals       what a real may look like, stored equal to strtod of the text, and what is refused
//   3 refused     one mutation of the golden per row: its line and its D14 reason (no leak, no out-of-bounds read: every parse
//                 buffer is a malloc of exactly its length, so ASan sees an overrun); a header that claims too many images
//                 allocates nothing
//   4 fit         an empty table and a table of 20 000 images
//   5 sweep       every proper prefix of the golden is refused; every byte of the golden replaced by eight others never crashes
//   6 hash        the table hash moves with a coordinate, a class, a name byte and a box digit
//   7 converter   needs $PY: the converter on the golden JSON gives the golden file and the nine counts of D29, with and without
//                 --segm; its --selftest; the C reader on its file equals the table of 1
//
// Every hand number is written from the spec, not from the output of the code under test.
#include "ayolo_data.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>

static int checks, fails;
static const char *cur = "";

#define CHECK(cond, ...)                              \
    do {                                              \
        ++checks;                                     \
        if (!(cond)) {                                \
            ++fails;                                  \
            printf("FAIL %s: ", cur);                 \
            printf(__VA_ARGS__);                      \
            printf("\n");                             \
        }                                             \
    } while (0)

// a malloc of exactly len bytes (no terminator: an overrun is an ASan report)
static char *exact(const char *s, size_t len)
{
    char *b = malloc(len ? len : 1);
    if (len) memcpy(b, s, len);
    return b;
}

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    b = malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        fclose(f);
        return 0;
    }
    fclose(f);
    *len = (size_t)n;
    return b;
}

// parse text of a given length in an exact-size buffer
static int parse_text(const char *text, size_t len, ayolo_labels **L, char *err, size_t errlen)
{
    char *b = exact(text, len);
    int r = ayolo_labels_parse("t", b, len, L, err, errlen);
    free(b);
    return r;
}

// ---------------------------------------------------------------- the golden, from D29
typedef struct {
    int cls;
    double box[4];
    int nparts;
    int k[2];
    double xy[2][8];
} hobj;

typedef struct {
    const char *name;
    int w, h, nobj;
    hobj o[3];
} himg;

static const himg golden[3] = {
    {"a.jpg", 64, 48, 2, {
        {0, {0, 0, 8, 8}, 1, {4, 0}, {{0, 0, 8, 0, 8, 8, 0, 8}}},
        {2, {10, 8, 30, 24}, 1, {4, 0}, {{10, 8, 30, 8, 30, 24, 10, 24}}},
    }},
    {"b.jpg", 100, 80, 3, {
        {1, {90, 70, 100, 80}, 1, {3, 0}, {{90, 70, 120, 70, 120, 100}}},
        {0, {1.5, 2.5, 11.5, 12.5}, 0, {0, 0}, {{0}}},
        {2, {0, 0, 5, 5}, 2, {3, 3}, {{0, 0, 5, 0, 5, 5}, {0, 0, 5, 5, 0, 5}}},
    }},
    {"c.jpg", 32, 32, 0, {{0}}},
};

// the first place of the NUL-terminated `s` in text[0..len), or NULL (memmem is not in every libc's default headers)
static const char *find_sub(const char *text, size_t len, const char *s)
{
    size_t n = strlen(s), i;
    if (n > len) return 0;
    for (i = 0; i + n <= len; ++i)
        if (memcmp(text + i, s, n) == 0) return text + i;
    return 0;
}

static int same_bits(double a, double b)
{
    return memcmp(&a, &b, sizeof a) == 0;
}

// the table of statement 1 against L, bit for bit
static void check_golden(const ayolo_labels *L, const char *what)
{
    int ni = -1, nc = -1, no = -1, segm = -1, i, j, q, o = 0;
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    CHECK(ni == 3 && nc == 3 && no == 5 && segm == 1, "%s: info %d %d %d %d, want 3 3 5 1", what, ni, nc, no, segm);
    for (i = 0; i < 3; ++i) {
        const char *name = "";
        int w = -1, h = -1, first = -1, nobj = -1;
        ayolo_labels_image(L, i, &name, &w, &h, &first, &nobj);
        CHECK(strcmp(name, golden[i].name) == 0 && w == golden[i].w && h == golden[i].h && nobj == golden[i].nobj && first == o,
              "%s: image %d is %s %dx%d first %d n %d", what, i, name, w, h, first, nobj);
        for (j = 0; j < golden[i].nobj; ++j, ++o) {
            const hobj *g = &golden[i].o[j];
            int cls = -1, npoly = -1;
            double box[4] = {-1, -1, -1, -1};
            ayolo_labels_object(L, o, &cls, box, &npoly);
            CHECK(cls == g->cls && npoly == g->nparts, "%s: object %d class %d (want %d), %d parts (want %d)", what, o, cls, g->cls, npoly, g->nparts);
            for (q = 0; q < 4; ++q) CHECK(same_bits(box[q], g->box[q]), "%s: object %d box[%d] = %.17g, want %.17g", what, o, q, box[q], g->box[q]);
            for (q = 0; q < g->nparts; ++q) {
                const double *xy = 0;
                int k = -1, v;
                ayolo_labels_poly(L, o, q, &xy, &k);
                CHECK(k == g->k[q] && xy != 0, "%s: object %d part %d has %d points, want %d", what, o, q, k, g->k[q]);
                if (k == g->k[q] && xy)
                    for (v = 0; v < 2 * k; ++v) CHECK(same_bits(xy[v], g->xy[q][v]), "%s: object %d part %d value %d is %.17g, want %.17g", what, o, q, v, xy[v], g->xy[q][v]);
            }
        }
    }
}

// ---------------------------------------------------------------- lines of a text
typedef struct {
    char **line;   // each with its LF
    size_t *len;
    int n;
} lines_t;

static lines_t split_lines(const char *text, size_t len)
{
    lines_t t = {0, 0, 0};
    size_t i, start = 0;
    t.line = calloc(len + 1, sizeof(char *));
    t.len = calloc(len + 1, sizeof(size_t));
    for (i = 0; i < len; ++i) {
        if (text[i] == '\n') {
            t.line[t.n] = exact(text + start, i + 1 - start);
            t.len[t.n++] = i + 1 - start;
            start = i + 1;
        }
    }
    return t;
}

static void free_lines(lines_t *t)
{
    int i;
    for (i = 0; i < t->n; ++i) free(t->line[i]);
    free(t->line);
    free(t->len);
}

// the golden with line `no` (1-based) replaced by `repl` (without LF, `|` stands for TAB), or `repl` NULL to keep; the result in an exact buffer
static char *with_line(const lines_t *t, int no, const char *repl, size_t *outlen)
{
    size_t total = 0, pos = 0, rl = repl ? strlen(repl) + 1 : 0;
    int i;
    char *b;
    for (i = 0; i < t->n; ++i) total += (i + 1 == no && repl) ? rl : t->len[i];
    b = malloc(total ? total : 1);
    for (i = 0; i < t->n; ++i) {
        if (i + 1 == no && repl) {
            size_t k;
            for (k = 0; k + 1 < rl; ++k) b[pos + k] = repl[k] == '|' ? '\t' : repl[k];
            b[pos + rl - 1] = '\n';
            pos += rl;
        } else {
            memcpy(b + pos, t->line[i], t->len[i]);
            pos += t->len[i];
        }
    }
    *outlen = total;
    return b;
}

static char *g_text;
static size_t g_len;
static lines_t g_lines;

// one refusal: the message must be "t: line <line>: <reason>" (the whole reason when full, else a prefix of it)
static void expect_refused(const char *what, const char *buf, size_t len, int line, const char *reason, int full)
{
    ayolo_labels *L = (ayolo_labels *)1;
    char err[512] = "", want[512];
    char *b = exact(buf, len);
    int r = ayolo_labels_parse("t", b, len, &L, err, sizeof err);
    free(b);
    snprintf(want, sizeof want, "t: line %d: %s", line, reason);
    CHECK(r == -1, "%s: parse returned %d, want -1", what, r);
    if (r == 0) {
        ayolo_labels_free(L);
        return;
    }
    CHECK(L == 0, "%s: *L is not NULL after a refusal", what);
    if (full) CHECK(strcmp(err, want) == 0, "%s: message \"%s\", want \"%s\"", what, err, want);
    else CHECK(strncmp(err, want, strlen(want)) == 0, "%s: message \"%s\", want one starting with \"%s\"", what, err, want);
}

// the golden with line `no` replaced
static void refuse_line(const char *what, int no, const char *repl, int line, const char *reason, int full)
{
    size_t len;
    char *b = with_line(&g_lines, no, repl, &len);
    expect_refused(what, b, len, line, reason, full);
    free(b);
}

static long peak_rss_bytes(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return (long)ru.ru_maxrss;          // bytes
#else
    return (long)ru.ru_maxrss * 1024;   // kilobytes
#endif
}

// ---------------------------------------------------------------- 3: the header that claims too much (first thing: the peak is the process's own)
static void st_too_short(void)
{
    const char hdr[] = "AYL\t1\t1\t16777216\t80\t67108864\n";
    char text[sizeof hdr + 40];
    long before, after;
    char err[256] = "";
    ayolo_labels *L = (ayolo_labels *)1;
    int r;
    cur = "refused";
    memcpy(text, hdr, sizeof hdr - 1);
    memset(text + sizeof hdr - 1, 'x', 40);
    before = peak_rss_bytes();
    {
        char *b = exact(text, sizeof hdr - 1 + 40);
        r = ayolo_labels_parse("t", b, sizeof hdr - 1 + 40, &L, err, sizeof err);
        free(b);
    }
    after = peak_rss_bytes();
    CHECK(r == -1 && strcmp(err, "t: line 1: file is too short for its counts") == 0, "too short: %d \"%s\"", r, err);
    CHECK(after - before < 50L * 1024 * 1024, "too short: the peak resident set grew by %ld bytes: something was allocated for the counts", after - before);
}

// ---------------------------------------------------------------- 1
static void st_table(void)
{
    ayolo_labels *L = 0;
    char err[512] = "";
    int r;
    cur = "table";
    r = ayolo_labels_read("tests/golden/ay_basic.ayl", &L, err, sizeof err);
    CHECK(r == 0 && L != 0, "read of the golden failed: %s", err);
    if (r == 0 && L) {
        check_golden(L, "golden");
        CHECK(ayolo_labels_find(L, "a.jpg") == 0, "find a.jpg");
        CHECK(ayolo_labels_find(L, "b.jpg") == 1, "find b.jpg");
        CHECK(ayolo_labels_find(L, "c.jpg") == 2, "find c.jpg");
        CHECK(ayolo_labels_find(L, "d.jpg") == -1, "find d.jpg");
        CHECK(ayolo_labels_find(L, "") == -1, "find the empty name");
        CHECK(ayolo_labels_find(L, "a.jp") == -1, "find a.jp (a prefix of a name)");
        CHECK(ayolo_labels_find(L, "a.jpgx") == -1, "find a.jpgx");
        CHECK(ayolo_labels_find(L, "dir/a.jpg") == -1, "find a full path (the caller strips it)");
        ayolo_labels_free(L);
    }
    {   // names not in sorted order: each gives its file-order index
        const char *t = "AYL\t1\t0\t4\t1\t0\nI\tz.jpg\t5\t5\t0\nI\tm.jpg\t5\t5\t0\nI\ta.jpg\t5\t5\t0\nI\tq.jpg\t5\t5\t0\n";
        const char *absent[] = {"0.jpg", "a", "a.jpg ", "b.jpg", "n.jpg", "m.jp", "q.jpgg", "r.jpg", "zz.jpg", "z.jpg\n"};
        const char *have[] = {"z.jpg", "m.jpg", "a.jpg", "q.jpg"};
        int i;
        r = parse_text(t, strlen(t), &L, err, sizeof err);
        CHECK(r == 0 && L != 0, "unsorted file: %s", err);
        if (r == 0 && L) {
            for (i = 0; i < 4; ++i) CHECK(ayolo_labels_find(L, have[i]) == i, "unsorted: %s -> %d, want %d", have[i], ayolo_labels_find(L, have[i]), i);
            for (i = 0; i < 10; ++i) CHECK(ayolo_labels_find(L, absent[i]) == -1, "unsorted: absent %s -> %d", absent[i], ayolo_labels_find(L, absent[i]));
            ayolo_labels_free(L);
        }
    }
}

// ---------------------------------------------------------------- 2
static void st_reals(void)
{
    static const char *ok[] = {"0", "0.0", "-0.0", "10", "-3.25", "1e-05", "0.30000000000000004", "123456.789", "1048576.0", "-1048576.0"};
    static const char *bad[] = {"+1", ".5", "1.", "01", "1e", "0x10", "nan", "1,,2", "inf", "-", "1e+", "--1", "1.5.5", "1 2", " 1", "1e5.0"};
    static const char *notfin[] = {"1e999", "-1e999"};
    static const char *beyond[] = {"1048577.0", "1e7", "-1048577", "9999999"};
    char text[512], err[512], want[512];
    size_t i;
    ayolo_labels *L;
    cur = "reals";
    for (i = 0; i < sizeof ok / sizeof ok[0]; ++i) {
        int r, v;
        const double *xy = 0;
        int k = 0;
        double expect[6];
        snprintf(text, sizeof text, "AYL\t1\t1\t1\t1\t1\nI\ta\t10\t10\t1\nO\t0\t0.0\t0.0\t5.0\t5.0\t1\t%s,0,1,0,1,1\n", ok[i]);
        L = 0;
        r = parse_text(text, strlen(text), &L, err, sizeof err);
        CHECK(r == 0 && L, "real %s refused: %s", ok[i], err);
        if (r) continue;
        ayolo_labels_poly(L, 0, 0, &xy, &k);
        expect[0] = strtod(ok[i], 0);
        expect[1] = 0; expect[2] = 1; expect[3] = 0; expect[4] = 1; expect[5] = 1;
        CHECK(k == 3 && xy, "real %s: %d points", ok[i], k);
        if (k == 3 && xy)
            for (v = 0; v < 6; ++v) CHECK(same_bits(xy[v], expect[v]), "real %s: value %d is %.17g, want %.17g", ok[i], v, xy[v], expect[v]);
        ayolo_labels_free(L);
    }
    for (i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
        L = (ayolo_labels *)1;
        snprintf(text, sizeof text, "AYL\t1\t1\t1\t1\t1\nI\ta\t10\t10\t1\nO\t0\t0.0\t0.0\t5.0\t5.0\t1\t%s,0,1,0,1,1\n", bad[i]);
        {
            int r = parse_text(text, strlen(text), &L, err, sizeof err);
            CHECK(r == -1 && strcmp(err, "t: line 3: polygon 0: bad real") == 0, "real %s: %d \"%s\"", bad[i], r, err);
            if (r == 0) ayolo_labels_free(L);
        }
    }
    for (i = 0; i < sizeof notfin / sizeof notfin[0]; ++i) {
        int r;
        L = (ayolo_labels *)1;
        snprintf(text, sizeof text, "AYL\t1\t1\t1\t1\t1\nI\ta\t10\t10\t1\nO\t0\t0.0\t0.0\t5.0\t5.0\t1\t%s,0,1,0,1,1\n", notfin[i]);
        r = parse_text(text, strlen(text), &L, err, sizeof err);
        CHECK(r == -1 && strcmp(err, "t: line 3: polygon 0: not finite") == 0, "real %s: %d \"%s\"", notfin[i], r, err);
        if (r == 0) ayolo_labels_free(L);
    }
    for (i = 0; i < sizeof beyond / sizeof beyond[0]; ++i) {
        int r;
        L = (ayolo_labels *)1;
        snprintf(text, sizeof text, "AYL\t1\t1\t1\t1\t1\nI\ta\t10\t10\t1\nO\t0\t0.0\t0.0\t5.0\t5.0\t1\t%s,0,1,0,1,1\n", beyond[i]);
        snprintf(want, sizeof want, "t: line 3: polygon 0: |value| is beyond 1048576");
        r = parse_text(text, strlen(text), &L, err, sizeof err);
        CHECK(r == -1 && strcmp(err, want) == 0, "real %s: %d \"%s\"", beyond[i], r, err);
        if (r == 0) ayolo_labels_free(L);
    }
}

// ---------------------------------------------------------------- 3
static void st_refused(void)
{
    char big[300];
    char err[512];
    size_t len;
    char *b;
    int i;
    cur = "refused";
    // empty file, last LF removed
    expect_refused("empty file", "", 0, 1, "empty file", 1);
    expect_refused("last LF removed", g_text, g_len - 1, 9, "file does not end with a newline", 1);
    // header
    refuse_line("AYX", 1, "AYX|1|1|3|3|5", 1, "bad header", 1);
    refuse_line("5-field header", 1, "AYL|1|1|3|3", 1, "bad header", 1);
    refuse_line("7-field header", 1, "AYL|1|1|3|3|5|0", 1, "bad header", 1);
    refuse_line("version 2", 1, "AYL|2|1|3|3|5", 1, "unsupported version 2 (expected 1)", 1);
    refuse_line("segm 2", 1, "AYL|1|2|3|3|5", 1, "segm must be 0 or 1", 1);
    refuse_line("NI 01", 1, "AYL|1|1|01|3|5", 1, "images must be an integer from 0 to 16777216", 1);
    refuse_line("NI -1", 1, "AYL|1|1|-1|3|5", 1, "images must be an integer from 0 to 16777216", 1);
    refuse_line("NI 16777217", 1, "AYL|1|1|16777217|3|5", 1, "images must be an integer from 0 to 16777216", 1);
    refuse_line("NC 0", 1, "AYL|1|1|3|0|5", 1, "classes must be an integer from 1 to 65535", 1);
    refuse_line("NC 65536", 1, "AYL|1|1|3|65536|5", 1, "classes must be an integer from 1 to 65535", 1);
    refuse_line("NO 67108865", 1, "AYL|1|1|3|3|67108865", 1, "objects must be an integer from 0 to 67108864", 1);
    refuse_line("NI 4", 1, "AYL|1|1|4|3|5", 10, "file ends: expected image 4 of 4", 1);
    refuse_line("NI 2", 1, "AYL|1|1|2|3|5", 9, "more images than the header says (2)", 1);
    refuse_line("NO 6", 1, "AYL|1|1|3|3|6", 10, "the lines hold 5 objects, the header says 6", 1);
    refuse_line("NO 4", 1, "AYL|1|1|3|3|4", 5, "bad object count", 1);
    // image lines
    refuse_line("image line of 4 fields", 2, "I|a.jpg|64|2", 2, "bad image line", 1);
    refuse_line("image line of 6 fields", 2, "I|a.jpg|64|48|2|0", 2, "bad image line", 1);
    refuse_line("name a/b.jpg", 2, "I|a/b.jpg|64|48|2", 2, "bad image name", 1);
    refuse_line("empty name", 2, "I||64|48|2", 2, "bad image name", 1);
    memset(big, 'n', 256);
    memcpy(big + 256, "|64|48|2", 9);
    {
        char line[320];
        snprintf(line, sizeof line, "I|%s", big);
        refuse_line("name of 256 bytes", 2, line, 2, "bad image name", 1);
        memset(big, 'n', 255);
        big[255] = 0;
        snprintf(line, sizeof line, "I|%s|64|48|2", big);
        b = with_line(&g_lines, 2, line, &len);
        {
            ayolo_labels *L = 0;
            int r = parse_text(b, len, &L, err, sizeof err);
            CHECK(r == 0 && L, "a name of 255 bytes is refused: %s", err);
            if (r == 0) {
                CHECK(ayolo_labels_find(L, big) == 0, "the 255-byte name is not found");
                ayolo_labels_free(L);
            }
        }
        free(b);
    }
    refuse_line("c.jpg renamed a.jpg", 9, "I|a.jpg|32|32|0", 9, "duplicate image name", 1);
    refuse_line("width 0", 2, "I|a.jpg|0|48|2", 2, "bad width", 1);
    refuse_line("width 1048577", 2, "I|a.jpg|1048577|48|2", 2, "bad width", 1);
    refuse_line("width 6.0", 2, "I|a.jpg|6.0|48|2", 2, "bad width", 1);
    refuse_line("width 064", 2, "I|a.jpg|064|48|2", 2, "bad width", 1);
    refuse_line("height 0", 2, "I|a.jpg|64|0|2", 2, "bad height", 1);
    refuse_line("height 1048577", 2, "I|a.jpg|64|1048577|2", 2, "bad height", 1);
    refuse_line("height 6.0", 2, "I|a.jpg|64|6.0|2", 2, "bad height", 1);
    {   // the largest sizes are fine
        ayolo_labels *L = 0;
        b = with_line(&g_lines, 2, "I|a.jpg|1048576|1048576|2", &len);
        i = parse_text(b, len, &L, err, sizeof err);
        CHECK(i == 0, "a 1048576 x 1048576 image is refused: %s", err);
        if (i == 0) ayolo_labels_free(L);
        free(b);
    }
    refuse_line("a.jpg claims 3", 2, "I|a.jpg|64|48|3", 5, "bad object line", 1);
    refuse_line("a.jpg claims 1", 2, "I|a.jpg|64|48|1", 4, "bad image line", 1);
    // object lines
    refuse_line("class 3", 3, "O|3|0.0|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "class 3 is not below 3", 1);
    refuse_line("box x2 = x1", 3, "O|0|0.0|0.0|0.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box x2 < x1", 3, "O|0|4.0|0.0|3.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box y2 = y1", 3, "O|0|0.0|8.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box x2 > W", 3, "O|0|0.0|0.0|65.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box y2 > H", 3, "O|0|0.0|0.0|8.0|48.5|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box y1 < 0", 3, "O|0|0.0|-1.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box x1 < 0", 3, "O|0|-0.5|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    refuse_line("box a non-real", 3, "O|0|0.0|abc|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad box", 1);
    {   // a box that touches the borders is fine
        ayolo_labels *L = 0;
        b = with_line(&g_lines, 3, "O|0|0|0|64|48|0", &len);
        i = parse_text(b, len, &L, err, sizeof err);
        CHECK(i == 0, "a box over the whole image is refused: %s", err);
        if (i == 0) ayolo_labels_free(L);
        free(b);
    }
    refuse_line("NP 3 with one polygon field", 3, "O|0|0.0|0.0|8.0|8.0|3|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad object line", 1);
    refuse_line("NP 0 with a polygon field", 3, "O|0|0.0|0.0|8.0|8.0|0|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad object line", 1);
    refuse_line("object line of 6 fields", 3, "O|0|0.0|0.0|8.0|8.0", 3, "bad object line", 1);
    refuse_line("object line starting with I", 3, "I|0|0.0|0.0|8.0|8.0|0", 3, "bad object line", 1);
    refuse_line("NP 65537", 3, "O|0|0.0|0.0|8.0|8.0|65537|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad polygon count", 1);
    refuse_line("NP 01", 3, "O|0|0.0|0.0|8.0|8.0|01|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad polygon count", 1);
    refuse_line("NP -1", 3, "O|0|0.0|0.0|8.0|8.0|-1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", 3, "bad polygon count", 1);
    refuse_line("polygon of 5 values", 3, "O|0|0.0|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0", 3, "polygon 0: odd number of values", 1);
    refuse_line("polygon of 7 values", 3, "O|0|0.0|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0", 3, "polygon 0: odd number of values", 1);
    refuse_line("polygon of 4 values", 3, "O|0|0.0|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0", 3, "polygon 0: fewer than 3 points", 1);
    refuse_line("polygon of 2 values", 3, "O|0|0.0|0.0|8.0|8.0|1|0.0,0.0", 3, "polygon 0: fewer than 3 points", 1);
    refuse_line("polygon of 1 value", 3, "O|0|0.0|0.0|8.0|8.0|1|0.0", 3, "polygon 0: odd number of values", 1);
    refuse_line("second polygon of 4 values", 3, "O|0|0.0|0.0|8.0|8.0|2|0.0,0.0,8.0,0.0,8.0,8.0|1,1,2,2", 3, "polygon 1: fewer than 3 points", 1);
    // bad bytes
    refuse_line("CR before the LF", 2, "I|a.jpg|64|48|2\r", 2, "bad byte 0x0d", 1);
    {
        char *c;
        b = with_line(&g_lines, 2, "I|aXjpg|64|48|2", &len);
        c = memchr(b, 'X', len);
        *c = 0;
        expect_refused("NUL in a name", b, len, 2, "bad byte 0x00", 1);
        *c = (char)0xff;
        expect_refused("byte 0xff in a name", b, len, 2, "bad byte 0xff", 1);
        *c = 0x7f;
        expect_refused("byte 0x7f in a name", b, len, 2, "bad byte 0x7f", 1);
        *c = 0x1f;
        expect_refused("byte 0x1f in a name", b, len, 2, "bad byte 0x1f", 1);
        free(b);
    }
    {   // a bad byte on an earlier line wins over a structural fault on a later one, and the line of the byte is its own
        b = with_line(&g_lines, 6, "O|1|90.0|70.0|100.0|80.0|1|90.0,70.0,120.0,70.0,120.0,100.0\r", &len);
        expect_refused("CR on line 6", b, len, 6, "bad byte 0x0d", 1);
        free(b);
    }
    refuse_line("segm 0 over polygons", 1, "AYL|1|0|3|3|5", 3, "polygons in a file without segm", 1);
}

// ---------------------------------------------------------------- 4
static void st_fit(void)
{
    ayolo_labels *L = 0;
    char err[256] = "";
    int r, i, ni, nc, no, segm;
    char *text, name[64];
    size_t cap, len = 0;
    cur = "fit";
    r = parse_text("AYL\t1\t1\t0\t3\t0\n", 14, &L, err, sizeof err);
    CHECK(r == 0 && L, "the empty table is refused: %s", err);
    if (r == 0 && L) {
        ayolo_labels_info(L, &ni, &nc, &no, &segm);
        CHECK(ni == 0 && nc == 3 && no == 0 && segm == 1, "empty table info %d %d %d %d", ni, nc, no, segm);
        CHECK(ayolo_labels_find(L, "a.jpg") == -1 && ayolo_labels_find(L, "") == -1, "the empty table finds a name");
        ayolo_labels_free(L);
    }
    cap = 20000 * 30 + 64;
    text = malloc(cap);
    len += (size_t)snprintf(text + len, cap - len, "AYL\t1\t0\t20000\t1\t0\n");
    for (i = 0; i < 20000; ++i) len += (size_t)snprintf(text + len, cap - len, "I\timg%05d.jpg\t10\t10\t0\n", (i * 7919) % 20000);
    r = parse_text(text, len, &L, err, sizeof err);
    CHECK(r == 0 && L, "20 000 images refused: %s", err);
    if (r == 0 && L) {
        int bad = 0;
        for (i = 0; i < 20000; ++i) {
            snprintf(name, sizeof name, "img%05d.jpg", (i * 7919) % 20000);
            if (ayolo_labels_find(L, name) != i) ++bad;
        }
        CHECK(bad == 0, "%d of 20000 names not found at their index", bad);
        CHECK(ayolo_labels_find(L, "img20000.jpg") == -1 && ayolo_labels_find(L, "img0000.jpg") == -1, "an absent name was found");
        ayolo_labels_info(L, &ni, &nc, &no, &segm);
        CHECK(ni == 20000 && no == 0 && segm == 0, "20000 info %d %d %d %d", ni, nc, no, segm);
        ayolo_labels_free(L);
    }
    free(text);
}

// ---------------------------------------------------------------- 5
// a table that parsed has the header's counts: the images tile the objects
static int counts_hold(const ayolo_labels *L, int hni, int hnc, int hno, int hsegm)
{
    int ni, nc, no, segm, i, next = 0;
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    if (ni != hni || nc != hnc || no != hno || segm != hsegm) return 0;
    for (i = 0; i < ni; ++i) {
        const char *name;
        int w, h, first, nobj, j;
        ayolo_labels_image(L, i, &name, &w, &h, &first, &nobj);
        if (first != next || nobj < 0 || w < 1 || h < 1) return 0;
        for (j = 0; j < nobj; ++j) {
            int cls, npoly, q;
            double box[4];
            ayolo_labels_object(L, first + j, &cls, box, &npoly);
            if (cls < 0 || cls >= nc || !(box[0] >= 0 && box[0] < box[2] && box[2] <= w && box[1] >= 0 && box[1] < box[3] && box[3] <= h)) return 0;
            for (q = 0; q < npoly; ++q) {
                const double *xy;
                int k;
                ayolo_labels_poly(L, first + j, q, &xy, &k);
                if (k < 3 || !xy) return 0;
            }
        }
        next += nobj;
    }
    return next == no;
}

static void st_sweep(void)
{
    static const unsigned char bytes[] = {0x00, 0xff, '\t', '\n', ',', '-', 'e', ' '};
    size_t i, k;
    int accepted = 0;
    char err[256];
    cur = "sweep";
    for (i = 0; i < g_len; ++i) {   // every proper prefix
        ayolo_labels *L = (ayolo_labels *)1;
        int r = parse_text(g_text, i, &L, err, sizeof err);
        CHECK(r == -1, "the prefix of %zu bytes was accepted", i);
        if (r == 0) ayolo_labels_free(L);
    }
    for (i = 0; i < g_len; ++i) {
        for (k = 0; k < sizeof bytes; ++k) {
            ayolo_labels *L = 0;
            char *b = exact(g_text, g_len);
            int r, hni, hnc, hno, hsegm;
            b[i] = (char)bytes[k];
            r = ayolo_labels_parse("t", b, g_len, &L, err, sizeof err);
            if (r == 0) {
                // the header of the mutated text: AYL v segm NI NC NO
                int v, c;
                char hdr[128];
                size_t n = 0;
                while (n < g_len && b[n] != '\n' && n < sizeof hdr - 1) { hdr[n] = b[n]; ++n; }
                hdr[n] = 0;
                c = sscanf(hdr, "AYL\t%d\t%d\t%d\t%d\t%d", &v, &hsegm, &hni, &hnc, &hno);
                ++accepted;
                CHECK(c == 5 && counts_hold(L, hni, hnc, hno, hsegm), "byte 0x%02x at offset %zu: accepted, but its table does not hold the header's counts", bytes[k], i);
                ayolo_labels_free(L);
            } else {
                CHECK(L == 0, "byte 0x%02x at offset %zu: refused with *L not NULL", bytes[k], i);
                CHECK(err[0] != 0, "byte 0x%02x at offset %zu: refused without a message", bytes[k], i);
            }
            free(b);
        }
    }
    CHECK(accepted > 100, "only %d of %zu mutations of the golden were accepted: the sweep proves nothing if the parser refuses everything", accepted, g_len * sizeof bytes);
}

// ---------------------------------------------------------------- 6
static uint64_t hash_of(const char *text, size_t len, int *ok)
{
    ayolo_labels *L = 0;
    char err[256];
    uint64_t h = 0;
    *ok = parse_text(text, len, &L, err, sizeof err) == 0;
    if (*ok) {
        h = ayolo_labels_hash(L);
        ayolo_labels_free(L);
    }
    return h;
}

static void st_hash(void)
{
    struct { const char *what; const char *from, *to; } mut[] = {
        {"a polygon coordinate digit", "10.0,8.0,30.0,8.0,30.0,24.0,10.0,24.0", "10.0,8.0,30.0,8.0,30.0,24.0,10.0,25.0"},
        {"a class", "O\t2\t10.0\t8.0", "O\t1\t10.0\t8.0"},
        {"a name byte", "a.jpg", "a.jpa"},
        {"a box digit", "1.5\t2.5\t11.5\t12.5", "1.5\t2.5\t11.5\t12.25"},
        {"an image size", "I\tc.jpg\t32\t32", "I\tc.jpg\t32\t31"},
        {"the order of two parts", "0.0,0.0,5.0,0.0,5.0,5.0\t0.0,0.0,5.0,5.0,0.0,5.0", "0.0,0.0,5.0,5.0,0.0,5.0\t0.0,0.0,5.0,0.0,5.0,5.0"},
    };
    int ok1, ok2, i;
    uint64_t h1, h2;
    cur = "hash";
    h1 = hash_of(g_text, g_len, &ok1);
    h2 = hash_of(g_text, g_len, &ok2);
    CHECK(ok1 && ok2 && h1 == h2, "two reads of the same bytes hash to %016" PRIx64 " and %016" PRIx64, h1, h2);
    CHECK(h1 != 0, "the hash of the golden is 0");
    for (i = 0; i < (int)(sizeof mut / sizeof mut[0]); ++i) {
        const char *p = find_sub(g_text, g_len, mut[i].from);
        char *m;
        size_t fl = strlen(mut[i].from), tl = strlen(mut[i].to), n;
        if (!p) {
            CHECK(0, "mutation %s: the text to replace is not in the golden", mut[i].what);
            continue;
        }
        n = g_len - fl + tl;
        m = malloc(n);
        memcpy(m, g_text, (size_t)(p - g_text));
        memcpy(m + (p - g_text), mut[i].to, tl);
        memcpy(m + (p - g_text) + tl, p + fl, g_len - (size_t)(p - g_text) - fl);
        {
            int ok;
            uint64_t h = hash_of(m, n, &ok);
            if (!ok) CHECK(0, "mutation %s: the mutated file is refused", mut[i].what);
            else CHECK(h != h1, "mutation %s: the hash did not change (%016" PRIx64 ")", mut[i].what, h);
        }
        free(m);
    }
}

// ---------------------------------------------------------------- 7
static int run_cmd(const char *cmd)
{
    int st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static void st_converter(void)
{
    const char *py = getenv("PY");
    char cmd[2048], *out, *file;
    size_t olen, flen;
    ayolo_labels *L = 0;
    char err[512];
    int r, i;
    // D29, TAB as '|'
    static const char *segm_lines[] = {"AYL|1|1|3|3|5", "I|a.jpg|64|48|2",
        "O|0|0.0|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0",
        "O|2|10.0|8.0|30.0|24.0|1|10.0,8.0,30.0,8.0,30.0,24.0,10.0,24.0", "I|b.jpg|100|80|3",
        "O|1|90.0|70.0|100.0|80.0|1|90.0,70.0,120.0,70.0,120.0,100.0", "O|0|1.5|2.5|11.5|12.5|0",
        "O|2|0.0|0.0|5.0|5.0|2|0.0,0.0,5.0,0.0,5.0,5.0|0.0,0.0,5.0,5.0,0.0,5.0", "I|c.jpg|32|32|0"};
    static const char *box_lines[] = {"AYL|1|0|3|3|5", "I|a.jpg|64|48|2", "O|0|0.0|0.0|8.0|8.0|0", "O|2|10.0|8.0|30.0|24.0|0",
        "I|b.jpg|100|80|3", "O|1|90.0|70.0|100.0|80.0|0", "O|0|1.5|2.5|11.5|12.5|0", "O|2|0.0|0.0|5.0|5.0|0", "I|c.jpg|32|32|0"};
    static const char *segm_counts = "images=3\nimages_with_objects=2\nannotations=7\nobjects=5\ndropped_crowd=1\n"
                                     "dropped_degenerate_box=1\ndropped_polygon_parts=1\nobjects_without_polygon=1\nclasses=3\n";
    static const char *box_counts = "images=3\nimages_with_objects=2\nannotations=7\nobjects=5\ndropped_crowd=1\n"
                                    "dropped_degenerate_box=1\ndropped_polygon_parts=0\nobjects_without_polygon=0\nclasses=3\n";
    int pass;
    cur = "converter";
    if (!py || !py[0]) {
        printf("SKIP converter (PY is not set)\n");
        return;
    }
    for (pass = 0; pass < 2; ++pass) {
        const char **want = pass == 0 ? segm_lines : box_lines;
        char expect[2048] = "";
        for (i = 0; i < 9; ++i) {
            char line[512];
            size_t k, n;
            snprintf(line, sizeof line, "%s\n", want[i]);
            n = strlen(expect);
            for (k = 0; line[k]; ++k) expect[n + k] = line[k] == '|' ? '\t' : line[k];
            expect[n + k] = 0;
        }
        remove("obj/ay_conv.ayl");
        snprintf(cmd, sizeof cmd, "%s tools/coco2darknet.py %s tests/golden/ay_basic.json obj/ay_conv.ayl > obj/ay_conv.out 2> obj/ay_conv.err", py, pass == 0 ? "--segm" : "");
        r = run_cmd(cmd);
        CHECK(r == 0, "%s: the converter exited %d", pass == 0 ? "--segm" : "no --segm", r);
        out = slurp("obj/ay_conv.out", &olen);
        CHECK(out && olen == strlen(pass == 0 ? segm_counts : box_counts) && memcmp(out, pass == 0 ? segm_counts : box_counts, olen) == 0,
              "%s: the converter's counts differ from D29: \"%.*s\"", pass == 0 ? "--segm" : "no --segm", (int)(out ? olen : 0), out ? out : "");
        free(out);
        file = slurp("obj/ay_conv.ayl", &flen);
        CHECK(file && flen == strlen(expect) && memcmp(file, expect, flen) == 0, "%s: the file differs from D29's text", pass == 0 ? "--segm" : "no --segm");
        if (pass == 0) {
            size_t glen;
            char *golden_bytes = slurp("tests/golden/ay_basic.ayl", &glen);
            CHECK(file && golden_bytes && flen == glen && memcmp(file, golden_bytes, glen) == 0, "--segm: the file is not tests/golden/ay_basic.ayl byte for byte");
            free(golden_bytes);
            if (file) {
                r = ayolo_labels_parse("conv", file, flen, &L, err, sizeof err);
                CHECK(r == 0 && L, "the C reader refuses the converter's file: %s", err);
                if (r == 0 && L) {
                    check_golden(L, "converter file");
                    ayolo_labels_free(L);
                }
            }
        }
        free(file);
    }
    snprintf(cmd, sizeof cmd, "%s tools/coco2darknet.py --selftest > obj/ay_self.out 2> obj/ay_self.err", py);
    r = run_cmd(cmd);
    CHECK(r == 0, "coco2darknet.py --selftest exited %d", r);
    if (r != 0) {
        char *e = slurp("obj/ay_self.err", &olen);
        if (e) printf("%.*s\n", (int)(olen > 2000 ? 2000 : olen), e);
        free(e);
    }
}

int main(void)
{
    g_text = slurp("tests/golden/ay_basic.ayl", &g_len);
    if (!g_text) {
        printf("FAIL: tests/golden/ay_basic.ayl is missing (run from the repository root)\n");
        return 2;
    }
    g_lines = split_lines(g_text, g_len);
    CHECK(g_lines.n == 9, "the golden has %d lines, expected 9", g_lines.n);
    st_too_short();
    st_table();
    st_reals();
    st_refused();
    st_fit();
    st_sweep();
    st_hash();
    st_converter();
    free_lines(&g_lines);
    free(g_text);
    if (fails) {
        printf("ayfile: FAILED %d of %d checks\n", fails, checks);
        return 1;
    }
    printf("ayfile: PASS (%d checks)\n", checks);
    return 0;
}
