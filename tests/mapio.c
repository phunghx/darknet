// COCO box AP (src/map.c): the readers. The ground-truth TSV reader and the detections JSON reader,
// every acceptance and every refusal, and the image id of a path.
//
//   31 roundtrip     tests/golden/map_roundtrip.tsv (tools/coco2tsv.py on map_roundtrip.json) read back:
//                    counts and every field of the annotations, against hex-float constants
//   32 tsv_refused   one row per refusal: the bytes, the reason, and the offset of the offending byte,
//                    field or line, marked with '@' in the row (a missing line is reported at the end)
//   33 json_accepted valid's layout, pycocotools' layout, whitespace, ids as 1.0 and 1e2, escapes, depth 32
//   34 json_refused  the same kind of rows for the JSON reader, and the limits
//   35 sweep         every proper prefix is refused; one byte substituted at every offset never overreads
//   36 id_from_path  coco_image_id_from_path
//
// Buffers are exact-size malloc blocks, so an overread shows under AddressSanitizer. A row's '@' marks the
// byte before which the message must put its offset; it is removed before the parse.
#include "map.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int mi_checks, mi_fails;

#define MI_CHECK(cond, ...)                \
    do {                                   \
        ++mi_checks;                       \
        if (!(cond)) {                     \
            ++mi_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int mi_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// an exact-size malloc copy
static char *mi_dup(const char *s, size_t n)
{
    char *b = malloc(n ? n : 1);
    if (n) memcpy(b, s, n);
    return b;
}

// remove the first '@' of s[0..n): returns the new length and its offset
static size_t mi_strip(const char *s, size_t n, char **out, size_t *off)
{
    const char *at = memchr(s, '@', n);
    char *b;
    if (!at) {
        *off = (size_t)-1;
        *out = mi_dup(s, n);
        return n;
    }
    *off = (size_t)(at - s);
    b = malloc(n);
    memcpy(b, s, *off);
    memcpy(b + *off, at + 1, n - *off - 1);
    *out = b;
    return n - 1;
}

typedef struct {
    const char *text;
    size_t len;
    const char *reason;
} row;

#define ROW(lit, reason) {lit, sizeof(lit) - 1, reason}

// 0 for TSV, 1 for JSON
static void mi_refused(int json, const row *r, int idx)
{
    char *buf, err[512], want[64];
    size_t off, n;
    void *out = (void *)1;
    int rc;
    const char *name = json ? "t.json" : "t.tsv";
    n = mi_strip(r->text, r->len, &buf, &off);
    err[0] = 0;
    if (json) rc = map_dets_parse(name, buf, n, (map_dets **)&out, err, sizeof err);
    else rc = map_gt_parse(name, buf, n, (map_gt **)&out, err, sizeof err);
    MI_CHECK(rc == -1, "%s row %d (%s): accepted", json ? "json" : "tsv", idx, r->reason);
    MI_CHECK(rc != 0 || out == 0, "%s row %d: a refusal left a result", json ? "json" : "tsv", idx);
    if (rc == 0) {
        if (json) map_dets_free((map_dets *)out);
        else map_gt_free((map_gt *)out);
    } else {
        MI_CHECK(out == 0, "%s row %d: *out not cleared on a refusal", json ? "json" : "tsv", idx);
        if (off == (size_t)-1) {
            MI_CHECK(0, "%s row %d: no '@' marker", json ? "json" : "tsv", idx);
        } else {
            snprintf(want, sizeof want, "%s: byte %zu: ", name, off);
            MI_CHECK(strncmp(err, want, strlen(want)) == 0, "%s row %d (%s): message '%s', expected it to start '%s'", json ? "json" : "tsv", idx, r->reason, err,
                     want);
        }
        MI_CHECK(strstr(err, r->reason) != 0, "%s row %d: message '%s' lacks '%s'", json ? "json" : "tsv", idx, err, r->reason);
    }
    free(buf);
}

// ---------------------------------------------------------------- the valid files
#define H2 "MAPGT\t1\t2\t1\t2\n"
#define IMG "5\t10\t20\n7\t30\t40\n"
#define CAT "3\n"
#define A1 "5\t3\t1\t2\t3\t4\t5\t0\n"
#define A2 "7\t3\t1\t2\t3\t4\t5\t1\n"
#define TSV_OK H2 IMG CAT A1 A2

// ---------------------------------------------------------------- 31 roundtrip
static void mi_roundtrip(void)
{
    static const struct {
        int img, cat;
        double box[4], area;
        int crowd;
    } want[2] = {
        {7, 18, {0x1.3333333333334p-2, 0x1.5f0d89374bc69p+9, 0x1.4f8b588e368f1p-17, 0x1.4p+3}, 0x1.0e18p+12, 1},
        {3, 1, {0x1.91p+6, 0x1.91p+7, 0x1.e2p+4, 0x1.408p+5}, 0x1.ed8p+9, 0},
    };
    map_gt *g = 0;
    char err[512];
    int ni, nc, na, i, k;
    if (map_gt_read("tests/golden/map_roundtrip.tsv", &g, err, sizeof err)) {
        MI_CHECK(0, "roundtrip: %s", err);
        return;
    }
    map_gt_counts(g, &ni, &nc, &na);
    MI_CHECK(ni == 2 && nc == 2 && na == 2, "roundtrip: counts %d %d %d", ni, nc, na);
    for (i = 0; i < na && i < 2; ++i) {
        int img, cat, crowd;
        double box[4], area;
        map_gt_ann(g, i, &img, &cat, box, &area, &crowd);
        MI_CHECK(img == want[i].img, "roundtrip ann %d: image_id %d, expected %d", i, img, want[i].img);
        MI_CHECK(cat == want[i].cat, "roundtrip ann %d: category_id %d, expected %d", i, cat, want[i].cat);
        for (k = 0; k < 4; ++k) {
            MI_CHECK(memcmp(&box[k], &want[i].box[k], sizeof(double)) == 0, "roundtrip ann %d: box[%d] is %.17g, expected %.17g", i, k, box[k], want[i].box[k]);
        }
        MI_CHECK(memcmp(&area, &want[i].area, sizeof area) == 0, "roundtrip ann %d: area %.17g, expected %.17g", i, area, want[i].area);
        MI_CHECK(crowd == want[i].crowd, "roundtrip ann %d: iscrowd %d, expected %d", i, crowd, want[i].crowd);
    }
    map_gt_free(g);
}

// ---------------------------------------------------------------- 32 tsv_refused
static void mi_tsv_refused(void)
{
    static const row rows[] = {
        ROW("@", "empty file"),
        ROW("@\xEF\xBB\xBF" TSV_OK, "0x80"),
        ROW("MAPGT\t1\t2\t1\t2\n5\t10\t2@\0\n7\t30\t40\n" CAT A1 A2, "NUL"),
        ROW(H2 "5\t10\t20@\r\n7\t30\t40\n" CAT A1 A2, "carriage return"),
        ROW(H2 "5\t10\t2@\xC3" "\xA9\n7\t30\t40\n" CAT A1 A2, "0x80"),
        ROW("@MAPGX\t1\t2\t1\t2\n" IMG CAT A1 A2, "magic"),
        ROW("MAPGT\t@2\t2\t1\t2\n" IMG CAT A1 A2, "version"),
        ROW("MAPGT\t@01\t2\t1\t2\n" IMG CAT A1 A2, "version"),
        ROW("@MAPGT\t1\t2\t1\n" IMG CAT A1 A2, "5 fields"),
        ROW("@MAPGT\t1\t2\t1\t2\t0\n" IMG CAT A1 A2, "5 fields"),
        ROW("@MAPGT\n" IMG CAT A1 A2, "5 fields"),
        // non-canonical integers: 01, +1, -1, empty
        ROW("MAPGT\t1\t@02\t1\t2\n" IMG CAT A1 A2, "canonical"),
        ROW("MAPGT\t1\t@+2\t1\t2\n" IMG CAT A1 A2, "canonical"),
        ROW("MAPGT\t1\t2\t@-1\t2\n" IMG CAT A1 A2, "canonical"),
        ROW("MAPGT\t1\t2\t1\t@\n" IMG CAT A1 A2, "canonical"),
        ROW("MAPGT\t1\t@\t1\t2\n" IMG CAT A1 A2, "canonical"),
        ROW(H2 "@05\t10\t20\n7\t30\t40\n" CAT A1 A2, "canonical"),
        ROW(H2 "5\t@+10\t20\n7\t30\t40\n" CAT A1 A2, "canonical"),
        ROW(H2 IMG "@03\n" A1 A2, "canonical"),
        ROW(H2 IMG CAT "@+5\t3\t1\t2\t3\t4\t5\t0\n" A2, "canonical"),
        ROW(H2 IMG CAT "5\t3\t1\t2\t3\t4\t5\t@00\n" A2, "canonical"),
        ROW(H2 IMG CAT "5\t3\t1\t2\t3\t4\t5\t@\n" A2, "canonical"),
        // counts over the limits, and not below 2^31
        ROW("MAPGT\t1\t@16777217\t1\t2\n" IMG CAT A1 A2, "over the limit"),
        ROW("MAPGT\t1\t2\t@65537\t2\n" IMG CAT A1 A2, "over the limit"),
        ROW("MAPGT\t1\t2\t1\t@67108865\n" IMG CAT A1 A2, "over the limit"),
        ROW("MAPGT\t1\t@2147483648\t1\t2\n" IMG CAT A1 A2, "2^31"),
        ROW(H2 "@2147483648\t10\t20\n7\t30\t40\n" CAT A1 A2, "2^31"),
        // 11 digits and 20 digits: the digit count is checked before the digits are summed (20 digits would wrap a long to 1)
        ROW(H2 "@12345678901\t10\t20\n7\t30\t40\n" CAT A1 A2, "2^31"),
        ROW(H2 "@18446744073709551617\t10\t20\n7\t30\t40\n" CAT A1 A2, "2^31"),
        ROW("MAPGT\t1\t@18446744073709551617\t1\t2\n" IMG CAT A1 A2, "2^31"),
        // counts that cannot fit the file: the maxima in 100 bytes, refused before anything is allocated
        ROW("@MAPGT\t1\t1\t0\t1\n1\t5\t5\n", "cannot fit"),
        // too few lines (the lines are long enough that the counts could fit)
        ROW("MAPGT\t1\t2\t0\t0\n1000000\t1000\t1000\n@", "missing image line 2 of 2"),
        ROW("MAPGT\t1\t0\t2\t0\n1000000000\n@", "missing category line 2 of 2"),
        ROW("MAPGT\t1\t1\t1\t2\n1\t5\t5\n1\n1\t1\t100000.5\t200000.5\t300000.5\t400000.5\t500000.5\t0\n@", "missing annotation line 2 of 2"),
        // no final LF
        ROW(H2 IMG CAT A1 "7\t3\t1\t2\t3\t4\t5\t1@", "missing line feed"),
        ROW("MAPGT\t1\t0\t0\t0@", "missing line feed"),
        ROW("MAPGT\t1\t0\t1\t0\n1000000000@", "missing line feed"),
        ROW("MAPGT\t1\t2\t0\t0\n5\t10\t20\n7\t30\t40@", "missing line feed"),
        // extra data
        ROW(TSV_OK "@x", "extra data"),
        ROW(TSV_OK "@\n", "extra data"),
        // a wrong field count for each line type
        ROW(H2 "@5\t10\n7\t30\t40\n" CAT A1 A2, "image line needs 3 fields"),
        ROW(H2 "@5\t10\t20\t1\n7\t30\t40\n" CAT A1 A2, "image line needs 3 fields"),
        ROW(H2 IMG "@3\t4\n" A1 A2, "category line needs 1 field"),
        ROW(H2 IMG "@\n" A1 A2, "canonical"),
        ROW(H2 IMG CAT "@5\t3\t1\t2\t3\t4\t5\n" A2, "annotation line needs 8 fields"),
        ROW(H2 IMG CAT "@5\t3\t1\t2\t3\t4\t5\t0\t0\n" A2, "annotation line needs 8 fields"),
        // duplicates
        ROW(H2 "5\t10\t20\n@5\t30\t40\n" CAT A1 A2, "duplicate image id 5"),
        ROW("MAPGT\t1\t2\t2\t2\n" IMG "3\n@3\n" A1 A2, "duplicate category id 3"),
        // an annotation of an unlisted image or category
        ROW(H2 IMG CAT "@6\t3\t1\t2\t3\t4\t5\t0\n" A2, "image id 6 is not listed"),
        ROW(H2 IMG CAT "5\t@4\t1\t2\t3\t4\t5\t0\n" A2, "category id 4 is not listed"),
        ROW(H2 IMG CAT A1 "7\t@4\t1\t2\t3\t4\t5\t1\n", "category id 4 is not listed"),
        // iscrowd 2, width 0, height 0
        ROW(H2 IMG CAT "5\t3\t1\t2\t3\t4\t5\t@2\n" A2, "iscrowd must be 0 or 1"),
        ROW(H2 "5\t@0\t20\n7\t30\t40\n" CAT A1 A2, "width must be at least 1"),
        ROW(H2 "5\t10\t20\n7\t30\t@0\n" CAT A1 A2, "height must be at least 1"),
    };
    int i;
    for (i = 0; i < (int)(sizeof rows / sizeof rows[0]); ++i) mi_refused(0, &rows[i], i);
    // the maxima of the three counts in a buffer of 100 bytes: refused before anything is allocated
    {
        char text[128];
        row r;
        size_t n;
        snprintf(text, sizeof text, "@MAPGT\t1\t16777216\t65536\t67108864\n");
        n = strlen(text);
        memset(text + n, 'x', 101 - n);   // 100 bytes plus the marker
        r.text = text;
        r.len = 101;
        r.reason = "cannot fit";
        mi_refused(0, &r, 900);
    }
    // the real fields: inf, nan, 1e999, 1e-999, .5, 5., 1e in each of x, y, w, h, area
    {
        static const char *tok[7] = {"inf", "nan", "1e999", "1e-999", ".5", "5.", "1e"};
        static const char *why[7] = {"not a number", "not a number", "not finite", "not finite", "not a number", "not a number", "not a number"};
        static const char *name[5] = {"x", "y", "w", "h", "area"};
        int f, t;
        for (f = 0; f < 5; ++f) {
            for (t = 0; t < 7; ++t) {
                char text[512];
                static const char *fld[5] = {"1", "2", "3", "4", "5"};
                char line[128] = "5\t3\t";
                int j;
                for (j = 0; j < 5; ++j) {
                    if (j == f) strcat(line, "@");
                    strcat(line, j == f ? tok[t] : fld[j]);
                    strcat(line, "\t");
                }
                strcat(line, "0\n");
                snprintf(text, sizeof text, "%s%s%s%s%s", H2, IMG, CAT, line, A2);
                {
                    row r;
                    r.text = text;
                    r.len = strlen(text);
                    r.reason = why[t];
                    mi_refused(0, &r, 1000 + f * 10 + t);
                    (void)name;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 33 json_accepted
typedef struct {
    int img, cat;
    double b[4], score;
} want_det;

static void mi_accepted(const char *what, const char *text, size_t len, int n, const want_det *w)
{
    char *buf = mi_dup(text, len), err[512];
    map_dets *d = 0;
    int i, k;
    if (map_dets_parse("a.json", buf, len, &d, err, sizeof err)) {
        MI_CHECK(0, "json_accepted %s: refused: %s", what, err);
        free(buf);
        return;
    }
    MI_CHECK(map_dets_count(d) == n, "json_accepted %s: %d detections, expected %d", what, map_dets_count(d), n);
    for (i = 0; i < n && i < map_dets_count(d); ++i) {
        int img, cat;
        double b[4], s;
        map_dets_get(d, i, &img, &cat, b, &s);
        MI_CHECK(img == w[i].img && cat == w[i].cat, "json_accepted %s det %d: ids %d %d, expected %d %d", what, i, img, cat, w[i].img, w[i].cat);
        for (k = 0; k < 4; ++k) {
            MI_CHECK(mi_finite(b[k]) && b[k] == w[i].b[k], "json_accepted %s det %d: bbox[%d] %.17g, expected %.17g", what, i, k, b[k], w[i].b[k]);
        }
        MI_CHECK(mi_finite(s) && s == w[i].score, "json_accepted %s det %d: score %.17g, expected %.17g", what, i, s, w[i].score);
    }
    map_dets_free(d);
    free(buf);
}

#define ACC(what, lit, n, ...)                         \
    do {                                               \
        static const want_det w_[] = {__VA_ARGS__};    \
        mi_accepted(what, lit, sizeof(lit) - 1, n, w_); \
    } while (0)

static void mi_json_accepted(void)
{
    static const want_det none[1] = {{0, 0, {0, 0, 0, 0}, 0}};
    mi_accepted("[]", "[]", 2, 0, none);
    mi_accepted("[ newline ]", "[\n]\n", 4, 0, none);
    mi_accepted("whitespace only inside", " \t\r\n[ \t\r\n] \t\r\n", 12, 0, none);
    // `darknet detector valid`
    ACC("valid layout",
        "[\n{\"image_id\":139, \"category_id\":18, \"bbox\":[1.500000, 2.250000, 30.000000, 40.125000], \"score\":0.900000},\n"
        "{\"image_id\":139, \"category_id\":1, \"bbox\":[0.000000, 0.000000, 5.000000, 6.000000], \"score\":0.005000}\n]\n",
        2, {139, 18, {1.5, 2.25, 30.0, 40.125}, 0.9}, {139, 1, {0, 0, 5, 6}, 0.005});
    // json.dumps style
    ACC("pycocotools style", "[{\"image_id\": 1, \"category_id\": 2, \"bbox\": [1.5, 2.25, 3.0, 4.0], \"score\": 0.7182818284590452}]", 1,
        {1, 2, {1.5, 2.25, 3.0, 4.0}, 0.7182818284590452});
    ACC("CR and TAB", "[\r\n\t{\r\n\t\t\"image_id\"\t:\t3\r\n\t,\"category_id\":4,\t\"bbox\"\r:[5\t,6\r\n,7,8],\"score\":9}\r\n\t]\r\n", 1, {3, 4, {5, 6, 7, 8}, 9});
    ACC("ids 1.0 and 1e2", "[{\"image_id\":1.0,\"category_id\":1e2,\"bbox\":[1,2,3,4],\"score\":0.5},{\"image_id\":-0,\"category_id\":2E+1,\"bbox\":[1,2,3,4],\"score\":0.5}]", 2,
        {1, 100, {1, 2, 3, 4}, 0.5}, {0, 20, {1, 2, 3, 4}, 0.5});
    ACC("-1.5E-3", "[{\"image_id\":1,\"category_id\":1,\"bbox\":[-1.5E-3,1e-05,0.30000000000000004,1E5],\"score\":-1.5E-3}]", 1,
        {1, 1, {-1.5e-3, 1e-05, 0.30000000000000004, 1e5}, -1.5e-3});
    // other keys: nested objects, arrays, literals, strings with every escape and e-acute (UTF-8 bytes), the key image_id inside an ignored value
    ACC("extra keys",
        "[{\"segmentation\":[[1,2,3],[4.5]],\"image_id\":2,\"x\":{\"a\":[true,false,null,{}],\"image_id\":99,\"b\":{\"c\":[[]]}},"
        "\"s\":\"q\\\"\\\\\\/\\b\\f\\n\\r\\t \\" "u00e9 \xC3" "\xA9\",\"category_id\":3,\"n\":-0.5e+2,\"bbox\":[1,2,3,4],\"score\":0.25,\"t\":true}]",
        1, {2, 3, {1, 2, 3, 4}, 0.25});
    // a key written with an escape, compared after unescaping; any key order
    ACC("escaped key, any order", "[{\"score\":0.5,\"bbox\":[1,2,3,4],\"category_id\":6,\"image\\" "u005fid\":5}]", 1, {5, 6, {1, 2, 3, 4}, 0.5});
    ACC("several objects", "[{\"image_id\":1,\"category_id\":1,\"bbox\":[1,2,3,4],\"score\":0.1} , {\"image_id\":2,\"category_id\":2,\"bbox\":[5,6,7,8],\"score\":0.2},\n"
        "{\"image_id\":3,\"category_id\":3,\"bbox\":[9,10,11,12],\"score\":0.3}]", 3,
        {1, 1, {1, 2, 3, 4}, 0.1}, {2, 2, {5, 6, 7, 8}, 0.2}, {3, 3, {9, 10, 11, 12}, 0.3});
    // depth 32: the array, the object and 30 nested arrays
    {
        char text[512] = "[{\"image_id\":1,\"category_id\":1,\"bbox\":[1,2,3,4],\"score\":0.5,\"deep\":";
        int i;
        want_det w = {1, 1, {1, 2, 3, 4}, 0.5};
        for (i = 0; i < 30; ++i) strcat(text, "[");
        for (i = 0; i < 30; ++i) strcat(text, "]");
        strcat(text, "}]");
        mi_accepted("depth 32", text, strlen(text), 1, &w);
    }
}

// ---------------------------------------------------------------- 34 json_refused
#define DET1 "{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}"

static void mi_json_refused(void)
{
    static const row rows[] = {
        ROW("@", "empty input"),
        ROW("  \n@", "empty input"),
        ROW("@\xEF\xBB\xBF[]", "expected '['"),
        ROW("@{}", "expected '['"),
        ROW("@1", "expected '['"),
        ROW("@\"a\"", "expected '['"),
        ROW("[]  @x", "data after"),
        ROW("[" DET1 "] @[]", "data after"),
        ROW("[" DET1 "]@,", "data after"),
        // cut off
        ROW("[@", "unterminated array"),
        ROW("[" DET1 "@", "unterminated array"),
        ROW("[" DET1 ",@", "unterminated array"),
        ROW("[{@", "unterminated object"),
        ROW("[{\"image_id\"@", "unterminated object"),
        ROW("[{\"image_id\":@", "missing"),
        ROW("[{\"image_id\":1@", "unterminated object"),
        ROW("[{\"image_id\":1,@", "unterminated object"),
        ROW("[{\"bbox\":[@", "unterminated bbox"),
        ROW("[{\"bbox\":[1@", "unterminated bbox"),
        ROW("[{\"bbox\":[1,@", "unterminated bbox"),
        ROW("[{\"x\":\"abc@", "unterminated string"),
        ROW("[{\"x\":\"a\\@", "unterminated string"),
        ROW("[{\"x\":[@", "unexpected end of data"),
        ROW("[{\"x\":{@", "unterminated object"),
        ROW("[{\"x\":[1@", "unterminated array"),
        ROW("[{\"x\":\"\\" "u12@", "unterminated string"),
        ROW("[{\"x\":{@1:2}}]", "expected a string key"),
        ROW("[{\"x\":{\"a\"@", "unterminated object"),
        ROW("[{\"x\":{@", "unterminated object"),
        ROW("[{\"x\":{\"a\"@1}}]", "expected ':'"),
        ROW("[{\"x\":{\"a\":1,@", "unterminated object"),
        ROW("[{\"bbox\":@", "bbox is missing"),
        ROW("[{\"bbox\":[1 @2,3,4],\"image_id\":1}]", "expected ',' or ']' in bbox"),
        ROW("[{\"bbox\":[1,2,3,4@", "unterminated bbox"),
        ROW("[{\"bbox\":[1,2,3,4 @5],\"image_id\":1}]", "expected ',' or ']' in bbox"),
        ROW("[{\"x\":@tr", "invalid value"),
        ROW("[{\"x\":@-", "invalid number"),
        ROW("[{\"x\":@1e", "invalid number"),
        // an element that is not an object, a trailing comma, a missing comma or colon, a key that is not a string
        ROW("[@1]", "must be an object"),
        ROW("[@[]]", "must be an object"),
        ROW("[@\"a\"]", "must be an object"),
        ROW("[@null]", "must be an object"),
        ROW("[" DET1 ",@]", "must be an object"),
        ROW("[" DET1 "@" DET1 "]", "expected ',' or ']'"),
        ROW("[{\"image_id\":1@\"category_id\":2}]", "expected ',' or '}'"),
        ROW("[{\"image_id\"@1}]", "expected ':'"),
        ROW("[{@1:2}]", "expected a string key"),
        ROW("[{\"image_id\":1,@}]", "expected a string key"),
        ROW("[{\"x\":1,@2:3}]", "expected a string key"),
        ROW("[{@'a':1}]", "expected a string key"),
        ROW("[{\"x\":[1 @2]}]", "expected ',' or ']'"),
        ROW("[{\"x\":{\"a\":1 @\"b\":2}}]", "expected ',' or '}'"),
        // bytes below 0x20 and NUL in a string; bad escapes
        ROW("[{\"x\":\"a@\x01" "b\"}]", "control character"),
        ROW("[{\"x\":\"a@\nb\"}]", "control character"),
        ROW("[{\"x\":\"a@\0b\"}]", "control character"),
        ROW("[{\"x\":\"a@\\x\"}]", "bad escape"),
        ROW("[{\"x\":\"@\\q\"}]", "bad escape"),
        ROW("[{\"x\":\"\\" "u12@\"}]", "bad \\u escape"),
        ROW("[{\"x\":\"\\" "u@ZZZZ\"}]", "bad \\u escape"),
        ROW("[{\"x\":\"\\" "u00@g1\"}]", "bad \\u escape"),
        ROW("[{\"image\\" "u00@zzid\":1}]", "bad \\u escape"),
        // numbers
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@+1}]", "must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@01}]", "invalid number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@.5}]", "must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@5.}]", "invalid number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@1e}]", "invalid number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@-}]", "invalid number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@NaN}]", "must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@Infinity}]", "must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@-Infinity}]", "invalid number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@1e999}]", "out of range"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@-1e999}]", "out of range"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@1e-999}]", "out of range"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,@1e999,3,4],\"score\":0.5}]", "out of range"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"x\":@0123,\"score\":0.5}]", "invalid number"),
        // an object missing each of the four keys: reported at the object start, the message names the key
        ROW("[@{\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "missing key \"image_id\""),
        ROW("[@{\"image_id\":1,\"bbox\":[1,2,3,4],\"score\":0.5}]", "missing key \"category_id\""),
        ROW("[@{\"image_id\":1,\"category_id\":2,\"score\":0.5}]", "missing key \"bbox\""),
        ROW("[@{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4]}]", "missing key \"score\""),
        ROW("[@{}]", "missing key \"image_id\""),
        ROW("[" DET1 ",@{\"image_id\":1,\"x\":{\"bbox\":[1,2,3,4],\"score\":0.5,\"category_id\":2}}]", "missing key \"category_id\""),
        // each known key of the wrong type
        ROW("[{\"image_id\":@\"1\",\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "image_id must be a number"),
        ROW("[{\"image_id\":@1.5,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "image_id must be an integral number"),
        ROW("[{\"image_id\":@null,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "image_id must be a number"),
        ROW("[{\"image_id\":@3000000000,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "image_id is out of range"),
        ROW("[{\"image_id\":@-2147483648,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "image_id is out of range"),
        ROW("[{\"image_id\":@true,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "image_id must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":@\"2\",\"bbox\":[1,2,3,4],\"score\":0.5}]", "category_id must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":@2.5,\"bbox\":[1,2,3,4],\"score\":0.5}]", "category_id must be an integral number"),
        ROW("[{\"image_id\":1,\"category_id\":@null,\"bbox\":[1,2,3,4],\"score\":0.5}]", "category_id must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":@3000000000,\"bbox\":[1,2,3,4],\"score\":0.5}]", "category_id is out of range"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3@],\"score\":0.5}]", "exactly 4 numbers, found 3"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[@],\"score\":0.5}]", "exactly 4 numbers, found 0"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4,@5],\"score\":0.5}]", "exactly 4 numbers, found more"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,@\"3\",4],\"score\":0.5}]", "bbox element must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,@null],\"score\":0.5}]", "bbox element must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":@5,\"score\":0.5}]", "bbox must be an array"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":@null,\"score\":0.5}]", "bbox must be an array"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@\"a\"}]", "score must be a number"),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@null}]", "score must be a number"),
        // a repeated known key (Python would keep the last; no writer repeats one)
        ROW("[{\"image_id\":1,@\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5}]", "repeated key \"image_id\""),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5,@\"bbox\":[1,2,3,4]}]", "repeated key \"bbox\""),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5,@\"image\\" "u005fid\":1}]", "repeated key \"image_id\""),
        ROW("[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":0.5,@\"score\":0.5}]", "repeated key \"score\""),
    };
    int i;
    for (i = 0; i < (int)(sizeof rows / sizeof rows[0]); ++i) mi_refused(1, &rows[i], i);
    // depth 33: the array, the object and 31 nested arrays; the offending byte is the 31st inner '['
    {
        char text[512] = "[{\"image_id\":1,\"category_id\":1,\"bbox\":[1,2,3,4],\"score\":0.5,\"deep\":";
        int i2;
        row r;
        for (i2 = 0; i2 < 30; ++i2) strcat(text, "[");
        strcat(text, "@[");
        for (i2 = 0; i2 < 31; ++i2) strcat(text, "]");
        strcat(text, "}]");
        r.text = text;
        r.len = strlen(text);
        r.reason = "nesting deeper than 32";
        mi_refused(1, &r, 2000);
    }
    // depth 33 made of objects: the array, the object and 30 nested objects are 32; the 31st nested object is refused
    {
        char text[1024] = "[{\"image_id\":1,\"category_id\":1,\"bbox\":[1,2,3,4],\"score\":0.5,\"o\":";
        int i2;
        row r;
        for (i2 = 0; i2 < 30; ++i2) strcat(text, "{\"o\":");
        strcat(text, "@{\"o\":1}");
        for (i2 = 0; i2 < 30; ++i2) strcat(text, "}");
        strcat(text, "}]");
        r.text = text;
        r.len = strlen(text);
        r.reason = "nesting deeper than 32";
        mi_refused(1, &r, 2001);
    }
    // a number token of 65 bytes is refused, in a known field and in a skipped value
    {
        char text[512], num[80];
        row r;
        int i2;
        num[0] = '1';
        for (i2 = 1; i2 < 65; ++i2) num[i2] = '0';
        num[65] = 0;
        snprintf(text, sizeof text, "[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"score\":@%s}]", num);
        r.text = text;
        r.len = strlen(text);
        r.reason = "longer than 64";
        mi_refused(1, &r, 2002);
        snprintf(text, sizeof text, "[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"x\":@%s,\"score\":0.5}]", num);
        r.len = strlen(text);
        mi_refused(1, &r, 2003);
        // 64 bytes is accepted in a skipped value
        snprintf(text, sizeof text, "[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,2,3,4],\"x\":%.64s,\"score\":0.5}]", num);
        {
            char err[256];
            map_dets *d = 0;
            char *buf = mi_dup(text, strlen(text));
            MI_CHECK(map_dets_parse("n.json", buf, strlen(text), &d, err, sizeof err) == 0, "json: a 64-byte number in a skipped value: %s", err);
            map_dets_free(d);
            free(buf);
        }
    }
    // more than map_limit_dets objects: 4 objects with a limit of 3, reported at the start of the 4th
    {
        int saved = map_limit_dets;
        row r = ROW("[" DET1 "," DET1 "," DET1 ",@" DET1 "]", "more than 3 detections");
        map_limit_dets = 3;
        mi_refused(1, &r, 3000);
        {
            // 3 objects pass
            char err[256];
            map_dets *d = 0;
            const char t[] = "[" DET1 "," DET1 "," DET1 "]";
            char *buf = mi_dup(t, sizeof t - 1);
            MI_CHECK(map_dets_parse("l.json", buf, sizeof t - 1, &d, err, sizeof err) == 0 && map_dets_count(d) == 3, "json_refused: 3 objects with a limit of 3: %s", err);
            map_dets_free(d);
            free(buf);
        }
        map_limit_dets = saved;
    }
}

// ---------------------------------------------------------------- file-level refusals
static void mi_files(void)
{
    char err[512];
    map_gt *g = 0;
    map_dets *d = 0;
    FILE *f;
    size_t saved = map_limit_file;
    // cannot open: the path, no offset
    MI_CHECK(map_gt_read("obj/no/such/file.tsv", &g, err, sizeof err) == -1 && g == 0, "files: a missing TSV was read");
    MI_CHECK(strstr(err, "obj/no/such/file.tsv") != 0 && strstr(err, ": byte ") == 0, "files: message '%s' must name the path and hold no offset", err);
    MI_CHECK(map_dets_read("obj/no/such/file.json", &d, err, sizeof err) == -1 && d == 0, "files: a missing JSON was read");
    MI_CHECK(strstr(err, "obj/no/such/file.json") != 0 && strstr(err, ": byte ") == 0, "files: message '%s' must name the path and hold no offset", err);
    // over map_limit_file: the path, no offset; at the limit it is accepted
    f = fopen("obj/mapio_big.json", "wb");
    if (!f) {
        MI_CHECK(0, "files: cannot write obj/mapio_big.json");
        return;
    }
    fputs("[" DET1 "," DET1 "]", f);
    fclose(f);
    {
        long n;
        FILE *h = fopen("obj/mapio_big.json", "rb");
        fseek(h, 0, SEEK_END);
        n = ftell(h);
        fclose(h);
        map_limit_file = (size_t)n - 1;
        MI_CHECK(map_dets_read("obj/mapio_big.json", &d, err, sizeof err) == -1 && d == 0, "files: a file one byte over map_limit_file was read");
        MI_CHECK(strstr(err, "obj/mapio_big.json") != 0 && strstr(err, ": byte ") == 0 && strstr(err, "too large") != 0, "files: message '%s'", err);
        map_limit_file = (size_t)n;
        MI_CHECK(map_dets_read("obj/mapio_big.json", &d, err, sizeof err) == 0 && map_dets_count(d) == 2, "files: a file of exactly map_limit_file bytes: %s", err);
        map_dets_free(d);
        map_limit_file = (size_t)n - 1;
        d = 0;
        MI_CHECK(map_gt_read("obj/mapio_big.json", &g, err, sizeof err) == -1 && g == 0 && strstr(err, "too large") != 0, "files: the TSV reader ignored map_limit_file: %s", err);
    }
    map_limit_file = saved;
    remove("obj/mapio_big.json");
}

// ---------------------------------------------------------------- 35 sweep
static void mi_sweep(void)
{
    static const char tsv[] = "MAPGT\t1\t2\t1\t2\n5\t10\t20\n7\t30\t40\n3\n5\t3\t-1.5e+16\t1e-05\t3.25\t4\t5\t0\n7\t3\t1\t2\t3\t4\t5\t1\n";
    static const char json[] =
        "[{\"image_id\":1,\"category_id\":2,\"bbox\":[1,-2.5e-3,3,4],\"score\":0.5,\"s\":\"a\\n\",\"z\":{\"k\":[true,null]}},"
        "{\"image_id\":3.0,\"category_id\":1e1,\"bbox\":[5,6,7,8],\"score\":-1}]";
    static const unsigned char subst[7] = {0x00, 0xff, '"', '\\', ',', '-', '\n'};
    size_t len, i, s;
    int pass;
    for (pass = 0; pass < 2; ++pass) {
        const char *src = pass ? json : tsv;
        len = pass ? sizeof json - 1 : sizeof tsv - 1;
        // the valid file parses
        {
            char *b = mi_dup(src, len), err[256];
            void *out = 0;
            int rc = pass ? map_dets_parse("s", b, len, (map_dets **)&out, err, sizeof err) : map_gt_parse("s", b, len, (map_gt **)&out, err, sizeof err);
            MI_CHECK(rc == 0, "sweep: the valid %s was refused: %s", pass ? "JSON" : "TSV", err);
            if (rc == 0) {
                if (pass) map_dets_free(out);
                else map_gt_free(out);
            }
            free(b);
        }
        // every proper prefix is refused
        for (i = 0; i < len; ++i) {
            char *b = mi_dup(src, i), err[256];
            void *out = 0;
            int rc = pass ? map_dets_parse("p", b, i, (map_dets **)&out, err, sizeof err) : map_gt_parse("p", b, i, (map_gt **)&out, err, sizeof err);
            MI_CHECK(rc == -1 && out == 0, "sweep: the %s prefix of %zu bytes was accepted", pass ? "JSON" : "TSV", i);
            if (rc == 0) {
                if (pass) map_dets_free(out);
                else map_gt_free(out);
            }
            free(b);
        }
        // one byte substituted at every offset
        for (i = 0; i < len; ++i) {
            for (s = 0; s < sizeof subst; ++s) {
                char *b = mi_dup(src, len), err[256];
                void *out = 0;
                int rc;
                b[i] = (char)subst[s];
                rc = pass ? map_dets_parse("m", b, len, (map_dets **)&out, err, sizeof err) : map_gt_parse("m", b, len, (map_gt **)&out, err, sizeof err);
                if (rc == 0) {
                    if (pass) {
                        MI_CHECK(map_dets_count(out) >= 0 && map_dets_count(out) <= 4, "sweep: JSON byte %zu -> 0x%02x gave %d objects", i, subst[s], map_dets_count(out));
                        map_dets_free(out);
                    } else {
                        int ni, nc, na;
                        map_gt_counts(out, &ni, &nc, &na);
                        MI_CHECK(ni == 2 && nc == 1 && na == 2, "sweep: TSV byte %zu -> 0x%02x gave counts %d %d %d", i, subst[s], ni, nc, na);
                        map_gt_free(out);
                    }
                } else {
                    MI_CHECK(out == 0, "sweep: a refusal left a result");
                }
                free(b);
            }
        }
    }
}

// ---------------------------------------------------------------- 36 id_from_path
static void mi_ids(void)
{
    static const struct {
        const char *path;
        int id;
    } rows[] = {
        {"/home/x/yolo_data/coco/val2017/000000000139.jpg", 139},
        {"COCO_val2014_000000000139.jpg", 139},
        {"val2017/000000000139.jpg", 139},
        {"000000000139.jpg", 139},
        {"/a_b/c/dog.jpg", 0},
        {"x_1_2.jpg", 2},
        {"/p/_/12.jpg", 12},
        {"a_", 0},
    };
    int i;
    for (i = 0; i < (int)(sizeof rows / sizeof rows[0]); ++i) {
        int got = coco_image_id_from_path(rows[i].path);
        MI_CHECK(got == rows[i].id, "id_from_path '%s': %d, expected %d", rows[i].path, got, rows[i].id);
    }
}

int main(void)
{
    printf("roundtrip\n");
    mi_roundtrip();
    printf("tsv_refused\n");
    mi_tsv_refused();
    printf("json_accepted\n");
    mi_json_accepted();
    printf("json_refused\n");
    mi_json_refused();
    printf("files\n");
    mi_files();
    printf("sweep\n");
    mi_sweep();
    printf("id_from_path\n");
    mi_ids();
    if (mi_fails) {
        printf("mapio: FAIL (%d of %d checks)\n", mi_fails, mi_checks);
        return 1;
    }
    printf("mapio: PASS (%d checks)\n", mi_checks);
    return 0;
}
