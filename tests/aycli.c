// `darknet detector sample` (M2d1, .planmcp/spec-m2d1-train-data.md statements 31 to 34): the augmented samples of a train list written
// as PNG with the instance plane and the boxes drawn, and the row table on stdout. Run from the repository root through system() with
// -nogpu; the program is ./darknet (AY_DARKNET names another one: the mutant runs use it); the files are under obj/aycli/.
//
//   31 sample_masks   a net with [proto] and [detect], one solid 64x32 image, no augmentation: the stdout lines, the PNG pixels
//   32 sample_box     a box-only net (no tint, the box from the annotation); a two-image list with mosaic 1
//   33 sample_refused every refusal: exit status, stderr, and stdout empty unless said
//   34 sample_square  a 32x16 net: the mosaic is refused, the letterbox runs and the rows are normalised by 32 and 16
//
// Hand numbers (statement 31): net 32x32, image 64x32: tile 32x16 (nh = (32*32 + 63)/64 = 16), pad (0,8), r = .5; the object box
// (0,0,32,32) is (0,8,16,24) on the net, row (8/32, 16/32, 16/32, 16/32) = (.25, .5, .5, .5); its square plane covers plane pixels
// (0..3, 2..5) = net pixels 0..15 x 8..23; row 0 has colour get_color(c, 0, 12) = (1, 0, 1); a plane pixel is .5*pixel + .5*colour:
// (200,100,50) -> (227.5, 50, 152.5); draw_bbox width 2 draws the lines 8, 24 (i = 0) and 9, 23 (i = 1), columns 0, 16 and 1, 15.
#include "darknet.h"
#include "ayolo_data.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int checks, fails;
static const char *cur = "";
static int finished;

// load_image_stb exits with status 0 on a file it cannot read, which `make test` would take for a pass: report it as a failure
static void bail(void)
{
    if (!finished) {
        printf("FAIL: the program exited before the end (a library call exited)\n");
        fflush(stdout);
        _exit(1);
    }
}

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
    b[n] = 0;
    fclose(f);
    if (len) *len = (size_t)n;
    return b;
}

static void put(const char *path, const char *text)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fputs(text, f);
    fclose(f);
}

// ---------------------------------------------------------------- fixtures
static void write_ppm(const char *path, int w, int h, int solid)
{
    FILE *f = fopen(path, "wb");
    int x, y;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (y = 0; y < h; ++y)
        for (x = 0; x < w; ++x) {
            unsigned char px[3];
            if (solid) {
                px[0] = 200;
                px[1] = 100;
                px[2] = 50;
            } else {
                px[0] = (unsigned char)(x * 255 / (w - 1));
                px[1] = (unsigned char)(y * 255 / (h - 1));
                px[2] = (unsigned char)((x + y) % 256);
            }
            fwrite(px, 1, 3, f);
        }
    fclose(f);
}

static void write_net(const char *path, int w, int h, int with_proto, int with_detect)
{
    char t[2048];
    int n = snprintf(t, sizeof t, "[net]\nbatch=1\nheight=%d\nwidth=%d\nchannels=3\nlearning_rate=0.01\nmomentum=0.9\ndecay=0.0005\npolicy=constant\nmax_batches=100\n\n", h, w);
    if (!with_detect) {
        snprintf(t + n, sizeof t - (size_t)n, "[convolutional]\nfilters=4\nsize=1\nstride=4\npad=0\nactivation=linear\n");
    } else if (with_proto) {
        snprintf(t + n, sizeof t - (size_t)n,
                 "[convolutional]\nfilters=10\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
                 "[convolutional]\nfilters=3\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
                 "[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
                 "[detect]\nclasses=3\nmax=4\nmask=3\nproto=-2\ntruth_block=0\n");
    } else {
        snprintf(t + n, sizeof t - (size_t)n, "[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n[detect]\nclasses=3\nmax=4\n");
    }
    put(path, t);
}

static const char *gains_off = "mosaic = 0\nscale = 0\ntranslate = 0\nflip_lr = 0\nhsv_h = 0\nhsv_s = 0\nhsv_v = 0\n";

static void write_data(const char *path, const char *list, const char *packed, int classes, const char *extra)
{
    char t[2048];
    snprintf(t, sizeof t, "classes = %d\ntrain = %s\npacked = %s\n%s", classes, list, packed, extra);
    put(path, t);
}

#define D "obj/aycli/"

static void fixture(void)
{
    mkdir("obj", 0777);
    mkdir(D, 0777);
    mkdir(D "ayout", 0777);
    write_ppm(D "a.ppm", 64, 32, 1);
    write_ppm(D "b.ppm", 40, 40, 0);
    put(D "t1.ayl", "AYL\t1\t1\t1\t3\t1\nI\ta.ppm\t64\t32\t1\nO\t2\t0\t0\t32\t32\t1\t0,0,32,0,32,32,0,32\n");
    put(D "t1np.ayl", "AYL\t1\t0\t1\t3\t1\nI\ta.ppm\t64\t32\t1\nO\t2\t0\t0\t32\t32\t0\n");
    put(D "t1big.ayl", "AYL\t1\t1\t1\t3\t1\nI\ta.ppm\t65\t32\t1\nO\t2\t0\t0\t32\t32\t1\t0,0,32,0,32,32,0,32\n");
    put(D "t2.ayl", "AYL\t1\t1\t2\t3\t2\nI\ta.ppm\t64\t32\t1\nO\t2\t0\t0\t32\t32\t1\t0,0,32,0,32,32,0,32\nI\tb.ppm\t40\t40\t1\nO\t0\t5\t5\t35\t35\t1\t5,5,35,5,35,35,5,35\n");
    put(D "t3.ayl", "AYL\t1\t1\t3\t3\t2\nI\ta.ppm\t64\t32\t1\nO\t2\t0\t0\t32\t32\t1\t0,0,32,0,32,32,0,32\nI\tb.ppm\t40\t40\t1\nO\t0\t5\t5\t35\t35\t1\t5,5,35,5,35,35,5,35\nI\tgone.ppm\t10\t10\t0\n");
    // two objects: row 0 (class 2) covers the whole image, row 1 (class 1) is a triangle whose box outline runs over row 0's mask
    put(D "t4.ayl", "AYL\t1\t1\t1\t3\t2\nI\ta.ppm\t64\t32\t2\nO\t2\t0\t0\t64\t32\t1\t0,0,64,0,64,32,0,32\nO\t1\t10\t4\t30\t28\t1\t10,4,30,4,10,28\n");
    put(D "bad.ayl", "garbage\n");
    put(D "l1.list", D "a.ppm\n");
    put(D "l2.list", D "a.ppm\n" D "b.ppm\n");
    put(D "lgone.list", D "a.ppm\n" D "gone.ppm\n");
    put(D "lnot.list", D "a.ppm\n" D "zzz.ppm\n");
    put(D "lempty.list", "");
    write_net(D "mask.cfg", 32, 32, 1, 1);
    write_net(D "box.cfg", 32, 32, 0, 1);
    write_net(D "wide.cfg", 32, 16, 0, 1);
    write_net(D "conv.cfg", 32, 32, 0, 0);
    write_data(D "d1.data", D "l1.list", D "t1.ayl", 3, gains_off);
    write_data(D "d2.data", D "l2.list", D "t2.ayl", 3, "mosaic = 1\n");
    write_data(D "dwide1.data", D "l1.list", D "t1.ayl", 3, "mosaic = 1\n");
    write_data(D "dwide0.data", D "l1.list", D "t1.ayl", 3, gains_off);
    write_data(D "d4.data", D "l1.list", D "t4.ayl", 3, gains_off);
}

// ---------------------------------------------------------------- running
static int run_args(const char *args, const char *out, const char *err)
{
    char cmd[4096];
    int st;
    snprintf(cmd, sizeof cmd, "%s %s > %s 2> %s", bin(), args, out, err);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

// `darknet detector sample <args> -nogpu`, stdout in D out, stderr in D err
static int sample(const char *args, char **out, char **err)
{
    char a[2048];
    int st;
    snprintf(a, sizeof a, "detector sample %s", args);
    st = run_args(a, D "out.txt", D "err.txt");
    *out = slurp(D "out.txt", 0);
    *err = slurp(D "err.txt", 0);
    if (!*out) *out = strdup("");
    if (!*err) *err = strdup("");
    return st;
}

// a PNG file decoded with load_image_color, or an empty image (w = 0) when the file is missing or not a PNG
static image load_png(const char *path)
{
    size_t n = 0;
    char *raw = slurp(path, &n);
    image im;
    memset(&im, 0, sizeof im);
    if (raw && n > 8 && memcmp(raw, "\x89PNG\r\n\x1a\n", 8) == 0) im = load_image_color((char *)path, 0, 0);
    free(raw);
    return im;
}

// the value (0..255 scale) of channel c at (x, y) of a PNG, -1 when the file cannot be read
static float png_px(const image im, int x, int y, int c)
{
    return im.data[((size_t)c * im.h + y) * im.w + x] * 255.0f;
}

static void chk_png(const char *what, const image im, int x, int y, float r, float g, float b)
{
    float got[3], want[3];
    int k;
    got[0] = png_px(im, x, y, 0);
    got[1] = png_px(im, x, y, 1);
    got[2] = png_px(im, x, y, 2);
    want[0] = r;
    want[1] = g;
    want[2] = b;
    for (k = 0; k < 3; ++k)
        CHECK(fabsf(got[k] - want[k]) <= 1.0f, "%s: pixel (%d,%d) channel %d is %.1f, want %.1f", what, x, y, k, (double)got[k], (double)want[k]);
}

static int line_count(const char *s, const char *prefix)
{
    int n = 0;
    size_t pl = strlen(prefix);
    while (*s) {
        if (strncmp(s, prefix, pl) == 0) ++n;
        s = strchr(s, '\n');
        if (!s) break;
        ++s;
    }
    return n;
}

// ---------------------------------------------------------------- 31
static void st_sample_masks(void)
{
    char *out, *err, *out2, *err2;
    int st, st2, k;
    static const char *expect =
        "sample 0 a.ppm mosaic=0 rows=1 objects=1 outside=0 filtered=0 cut=0\n"
        "  0 2 0.250000 0.500000 0.500000 0.500000\n"
        "sample 1 a.ppm mosaic=0 rows=1 objects=1 outside=0 filtered=0 cut=0\n"
        "  0 2 0.250000 0.500000 0.500000 0.500000\n"
        "wrote 2 samples to obj/aycli/ayout\n";
    static const char *seeds[] = {"-seed 5", "-seed 0", "-seed 123456789"};
    cur = "sample_masks";
    remove(D "ayout/sample_0000.png");
    remove(D "ayout/sample_0001.png");
    st = sample(D "d1.data " D "mask.cfg 2 " D "ayout -nogpu", &out, &err);
    CHECK(st == 0, "exit status %d, stderr: %.300s", st, err);
    CHECK(strcmp(out, expect) == 0, "stdout:\n%s\nwant:\n%s", out, expect);
    for (k = 0; k < 2; ++k) {
        char path[128];
        image im;
        snprintf(path, sizeof path, D "ayout/sample_%04d.png", k);
        {   // a PNG file: its 8-byte signature
            size_t n = 0;
            char *raw = slurp(path, &n);
            CHECK(raw && n > 8 && memcmp(raw, "\x89PNG\r\n\x1a\n", 8) == 0, "%s is not a PNG file", path);
            free(raw);
        }
        im = load_png(path);
        CHECK(im.w == 32 && im.h == 32 && im.c == 3, "%s decodes to %dx%dx%d", path, im.w, im.h, im.c);
        if (im.w == 32 && im.h == 32) {
            chk_png("border", im, 5, 2, 114, 114, 114);
            chk_png("border", im, 31, 7, 114, 114, 114);
            chk_png("border", im, 20, 27, 114, 114, 114);
            chk_png("border", im, 31, 31, 114, 114, 114);
            chk_png("tint", im, 10, 12, 227.5f, 50, 152.5f);
            chk_png("tint", im, 8, 16, 227.5f, 50, 152.5f);
            chk_png("tint", im, 3, 22, 227.5f, 50, 152.5f);
            chk_png("plain image", im, 24, 12, 200, 100, 50);
            chk_png("plain image", im, 31, 20, 200, 100, 50);
            chk_png("plain image", im, 20, 8 + 4, 200, 100, 50);
            // the box (0,8,16,24), width 2: rows 8, 9, 23, 24 and columns 0, 1, 15, 16 are magenta
            chk_png("outline", im, 0, 8, 255, 0, 255);
            chk_png("outline", im, 8, 8, 255, 0, 255);
            chk_png("outline", im, 8, 9, 255, 0, 255);
            chk_png("outline", im, 8, 23, 255, 0, 255);
            chk_png("outline", im, 8, 24, 255, 0, 255);
            chk_png("outline", im, 0, 16, 255, 0, 255);
            chk_png("outline", im, 1, 16, 255, 0, 255);
            chk_png("outline", im, 15, 16, 255, 0, 255);
            chk_png("outline", im, 16, 16, 255, 0, 255);
            chk_png("outline", im, 16, 8, 255, 0, 255);
            chk_png("outline", im, 0, 24, 255, 0, 255);
            chk_png("inside the outline", im, 8, 11, 227.5f, 50, 152.5f);
            chk_png("inside the outline", im, 14, 22, 227.5f, 50, 152.5f);
            chk_png("outside the box", im, 17, 16, 200, 100, 50);
            chk_png("outside the box", im, 8, 25, 114, 114, 114);
        }
        free_image(im);
    }
    // another seed, the same samples (nothing is random with one image and zero gains)
    for (k = 0; k < 3; ++k) {
        char args[256], p0[128], p1[128];
        size_t l0, l1, m0, m1;
        char *a0, *a1, *b0, *b1;
        a0 = slurp(D "ayout/sample_0000.png", &l0);
        a1 = slurp(D "ayout/sample_0001.png", &l1);
        snprintf(args, sizeof args, D "d1.data " D "mask.cfg 2 " D "ayout %s -nogpu", seeds[k]);
        st2 = sample(args, &out2, &err2);
        CHECK(st2 == 0 && strcmp(out2, expect) == 0, "%s: exit %d, stdout differs from the default seed's", seeds[k], st2);
        b0 = slurp(D "ayout/sample_0000.png", &m0);
        b1 = slurp(D "ayout/sample_0001.png", &m1);
        CHECK(a0 && b0 && l0 == m0 && memcmp(a0, b0, l0) == 0 && a1 && b1 && l1 == m1 && memcmp(a1, b1, l1) == 0, "%s: the PNGs differ from the default seed's", seeds[k]);
        (void)p0;
        (void)p1;
        free(a0); free(a1); free(b0); free(b1);
        free(out2);
        free(err2);
    }
    {   // two rows: the masks first, then the boxes. Net 32x32, image 64x32: tile 32x16 at rows 8..23. Row 0 (class 2): the whole tile, box (0,8,32,24), row
        // (.5, .5, 1, .5). Row 1 (class 1): the triangle (10,4),(30,4),(10,28) -> net (5,10),(15,10),(5,22), box (5,10,15,22), row (.3125, .5, .3125, .375).
        // The outline of row 1 at pixel (12,22) lies over plane pixel (3,5), which only row 0 covers: it must be the colour of row 1 itself, get_color(c, 1, 12)
        // = (.5833, 0, 1) = (148.75, 0, 255), and not that colour blended with the tint of row 0 (201.9, 0, 255): the boxes are drawn after the masks
        char *o4, *e4;
        int s4 = sample(D "d4.data " D "mask.cfg 1 " D "ayout -nogpu", &o4, &e4);
        image im4;
        CHECK(s4 == 0, "two objects: exit status %d, stderr: %.300s", s4, e4);
        CHECK(strcmp(o4, "sample 0 a.ppm mosaic=0 rows=2 objects=2 outside=0 filtered=0 cut=0\n  0 2 0.500000 0.500000 1.000000 0.500000\n  1 1 0.312500 0.500000 0.312500 0.375000\nwrote 1 samples to obj/aycli/ayout\n") == 0,
              "two objects: stdout:\n%s", o4);
        im4 = load_png(D "ayout/sample_0000.png");
        if (im4.w == 32 && im4.h == 32) {
            chk_png("row 1 outline over row 0's mask", im4, 12, 22, 148.75f, 0, 255);
            chk_png("row 1 outline over row 0's mask", im4, 12, 21, 148.75f, 0, 255);
            chk_png("row 0 only", im4, 25, 15, 227.5f, 50, 152.5f);
            chk_png("row 0 outline", im4, 31, 8, 255, 0, 255);
        } else CHECK(0, "two objects: the PNG is %dx%d", im4.w, im4.h);
        free_image(im4);
        free(o4);
        free(e4);
    }
    free(out);
    free(err);
}

// ---------------------------------------------------------------- 32
static void st_sample_box(void)
{
    char *out, *err;
    int st;
    image im;
    cur = "sample_box";
    remove(D "ayout/sample_0000.png");
    st = sample(D "d1.data " D "box.cfg 1 " D "ayout -nogpu", &out, &err);
    CHECK(st == 0, "box net: exit status %d, stderr: %.300s", st, err);
    CHECK(strcmp(out, "sample 0 a.ppm mosaic=0 rows=1 objects=1 outside=0 filtered=0 cut=0\n  0 2 0.250000 0.500000 0.500000 0.500000\nwrote 1 samples to obj/aycli/ayout\n") == 0,
          "box net: stdout:\n%s", out);
    im = load_png(D "ayout/sample_0000.png");
    if (im.w == 32 && im.h == 32) {
        chk_png("no tint", im, 10, 12, 200, 100, 50);
        chk_png("no tint", im, 3, 22, 200, 100, 50);
        chk_png("no tint", im, 8, 16, 200, 100, 50);
        chk_png("border", im, 5, 2, 114, 114, 114);
        chk_png("outline", im, 0, 8, 255, 0, 255);
        chk_png("outline", im, 8, 24, 255, 0, 255);
        chk_png("outline", im, 16, 16, 255, 0, 255);
        chk_png("outline", im, 1, 16, 255, 0, 255);
        chk_png("outline", im, 8, 9, 255, 0, 255);
    } else CHECK(0, "box net: the PNG is %dx%d", im.w, im.h);
    free_image(im);
    free(out);
    free(err);
    {   // a two-image list with mosaic 1 and the default gains: the rows are normalised, the files exist and differ
        int k, bad = 0;
        char *a, *b;
        size_t la, lb;
        remove(D "ayout/sample_0000.png");
        remove(D "ayout/sample_0001.png");
        remove(D "ayout/sample_0002.png");
        st = sample(D "d2.data " D "mask.cfg 3 " D "ayout -seed 3 -nogpu", &out, &err);
        CHECK(st == 0, "mosaic list: exit status %d, stderr: %.300s", st, err);
        CHECK(line_count(out, "sample ") == 3 && strstr(out, "wrote 3 samples to obj/aycli/ayout\n") != 0, "mosaic list: stdout:\n%s", out);
        CHECK(line_count(out, "sample ") == 3 && strstr(out, "mosaic=1") != 0, "mosaic list: no sample reports mosaic=1:\n%s", out);
        {   // every row line: J CLASS X Y W H with X Y W H in [0,1]
            const char *s = out;
            while (*s) {
                int j, c;
                double x, y, w, h;
                if (strncmp(s, "  ", 2) == 0 && sscanf(s, "  %d %d %lf %lf %lf %lf", &j, &c, &x, &y, &w, &h) == 6) {
                    if (!(c >= 0 && c < 3 && x > 0 && x < 1 && y > 0 && y < 1 && w > 0 && w <= 1 && h > 0 && h <= 1 && x - w / 2 >= -1e-6 && x + w / 2 <= 1 + 1e-6 && y - h / 2 >= -1e-6 && y + h / 2 <= 1 + 1e-6)) ++bad;
                }
                s = strchr(s, '\n');
                if (!s) break;
                ++s;
            }
        }
        CHECK(bad == 0, "mosaic list: %d row lines are not normalised boxes inside the net", bad);
        for (k = 0; k < 3; ++k) {
            char path[128];
            snprintf(path, sizeof path, D "ayout/sample_%04d.png", k);
            CHECK(access(path, R_OK) == 0, "%s was not written", path);
        }
        a = slurp(D "ayout/sample_0000.png", &la);
        b = slurp(D "ayout/sample_0001.png", &lb);
        CHECK(a && b && (la != lb || memcmp(a, b, la) != 0), "mosaic list: the PNGs of samples 0 and 1 are the same");
        free(a);
        free(b);
        {   // another seed: other samples (a loader that ignored -seed would repeat them)
            char *out2, *err2;
            int st2 = sample(D "d2.data " D "mask.cfg 3 " D "ayout -seed 4 -nogpu", &out2, &err2);
            CHECK(st2 == 0 && strcmp(out, out2) != 0, "-seed 4 gives the same rows as -seed 3 on the mosaic list (exit %d)", st2);
            free(out2);
            free(err2);
        }
        free(out);
        free(err);
    }
}

// ---------------------------------------------------------------- 33
// the message is the LAST line of stderr: parse_network_cfg prints the layer table to stderr before the checks that follow it
static int ends_with_line(const char *s, const char *want)
{
    size_t ls = strlen(s), lw = strlen(want);
    return ls >= lw && strcmp(s + ls - lw, want) == 0 && (ls == lw || s[ls - lw - 1] == '\n');
}

static void expect_refusal(const char *what, const char *args, int want_status, const char *want_err)
{
    char *out, *err;
    int st = sample(args, &out, &err);
    CHECK(st == want_status, "%s: exit status %d, want %d (stderr: %.200s)", what, st, want_status, err);
    CHECK(ends_with_line(err, want_err), "%s: stderr \"%s\", want it to end with \"%s\"", what, err, want_err);
    CHECK(out[0] == 0, "%s: stdout is not empty: %.200s", what, out);
    free(out);
    free(err);
}

static void expect_refusal_prefix(const char *what, const char *args, const char *prefix)
{
    char *out, *err;
    int st = sample(args, &out, &err);
    CHECK(st == 1, "%s: exit status %d, want 1 (stderr: %.200s)", what, st, err);
    {   // the last line of stderr starts with the prefix
        size_t le = strlen(err);
        const char *last = err;
        const char *q;
        for (q = err; q + 1 < err + le; ++q)
            if (*q == '\n') last = q + 1;
        CHECK(strncmp(last, prefix, strlen(prefix)) == 0, "%s: the last line of stderr \"%s\" does not start with \"%s\"", what, last, prefix);
    }
    CHECK(out[0] == 0, "%s: stdout is not empty: %.200s", what, out);
    free(out);
    free(err);
}

static void st_sample_refused(void)
{
    char want[1024], args[2048], longdir[400];
    char *out, *err;
    int st, i;
    cur = "sample_refused";
    // usage: a wrong positional count
    snprintf(want, sizeof want, "usage: %s detector sample <data cfg> <net cfg> <n> <out dir> [-seed S]\n", bin());
    expect_refusal("usage: 3 positionals", D "d1.data " D "mask.cfg 2 -nogpu", 2, want);
    expect_refusal("usage: no positional", "-nogpu", 2, want);
    expect_refusal("usage: 5 positionals", D "d1.data " D "mask.cfg 2 " D "ayout extra -nogpu", 2, want);
    // missing files
    snprintf(want, sizeof want, "sample: cannot open %s\n", D "nodata.data");
    expect_refusal("a missing data cfg", D "nodata.data " D "mask.cfg 1 " D "ayout -nogpu", 1, want);
    snprintf(want, sizeof want, "sample: cannot open %s\n", D "nonet.cfg");
    expect_refusal("a missing net cfg", D "d1.data " D "nonet.cfg 1 " D "ayout -nogpu", 1, want);
    write_data(D "dnolist.data", D "nolist.list", D "t1.ayl", 3, gains_off);
    snprintf(want, sizeof want, "sample: cannot open %s\n", D "nolist.list");
    expect_refusal("a missing list", D "dnolist.data " D "mask.cfg 1 " D "ayout -nogpu", 1, want);
    write_data(D "dnopacked.data", D "l1.list", D "nopacked.ayl", 3, gains_off);
    snprintf(want, sizeof want, "sample: cannot open %s\n", D "nopacked.ayl");
    expect_refusal("a missing packed file", D "dnopacked.data " D "mask.cfg 1 " D "ayout -nogpu", 1, want);
    // keys
    put(D "dnotrain.data", "classes = 3\npacked = " D "t1.ayl\n");
    expect_refusal("no key train", D "dnotrain.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: obj/aycli/dnotrain.data has no key train\n");
    put(D "dnopackedkey.data", "classes = 3\ntrain = " D "l1.list\n");
    expect_refusal("no key packed", D "dnopackedkey.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: obj/aycli/dnopackedkey.data has no key packed\n");
    put(D "dnoclasses.data", "train = " D "l1.list\npacked = " D "t1.ayl\n");
    expect_refusal("no key classes", D "dnoclasses.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: obj/aycli/dnoclasses.data has no key classes\n");
    // a packed file the reader refuses
    write_data(D "dbad.data", D "l1.list", D "bad.ayl", 3, gains_off);
    expect_refusal("a packed file the reader refuses", D "dbad.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: obj/aycli/bad.ayl: line 1: bad header\n");
    // n
    expect_refusal("n 0", D "d1.data " D "mask.cfg 0 " D "ayout -nogpu", 1, "sample: n must be 1 to 10000\n");
    expect_refusal("n 10001", D "d1.data " D "mask.cfg 10001 " D "ayout -nogpu", 1, "sample: n must be 1 to 10000\n");
    expect_refusal("n abc", D "d1.data " D "mask.cfg abc " D "ayout -nogpu", 1, "sample: n must be 1 to 10000\n");
    expect_refusal("n 5x", D "d1.data " D "mask.cfg 5x " D "ayout -nogpu", 1, "sample: n must be 1 to 10000\n");
    expect_refusal("n -3", D "d1.data " D "mask.cfg -3 " D "ayout -nogpu", 1, "sample: n must be 1 to 10000\n");
    // the out dir: missing, a file, over 200 bytes
    expect_refusal("a missing out dir", D "d1.data " D "mask.cfg 1 " D "nodir -nogpu", 1, "sample: obj/aycli/nodir is not a directory\n");
    expect_refusal("an out dir that is a file", D "d1.data " D "mask.cfg 1 " D "t1.ayl -nogpu", 1, "sample: obj/aycli/t1.ayl is not a directory\n");
    memset(longdir, 'd', 210);
    longdir[210] = 0;
    snprintf(want, sizeof want, "%s%s", D, longdir);
    mkdir(want, 0777);
    snprintf(args, sizeof args, D "d1.data " D "mask.cfg 1 %s -nogpu", want);
    expect_refusal_prefix("an out dir over 200 bytes", args, "sample: ");
    rmdir(want);
    // classes of the data cfg, the packed file and the net
    write_data(D "dcls.data", D "l1.list", D "t1.ayl", 4, gains_off);
    expect_refusal("classes differ", D "dcls.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: classes: data 4, packed file 3, net 3\n");
    // a net with [proto] and a file without polygons
    write_data(D "dnp.data", D "l1.list", D "t1np.ayl", 3, gains_off);
    expect_refusal("a plane net over a file without polygons", D "dnp.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: the net has a plane, the packed file has no polygons\n");
    // a last layer that is not [detect]
    expect_refusal("the last layer is not a [detect] head", D "d1.data " D "conv.cfg 1 " D "ayout -nogpu", 1, "sample: the last layer is not a [detect] head\n");
    // a list path that is not in the packed file; an empty list
    write_data(D "dnot.data", D "lnot.list", D "t1.ayl", 3, gains_off);
    expect_refusal("a list path not in the packed file", D "dnot.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: obj/aycli/zzz.ppm is not in the packed file\n");
    write_data(D "dempty.data", D "lempty.list", D "t1.ayl", 3, gains_off);
    expect_refusal_prefix("an empty list", D "dempty.data " D "mask.cfg 1 " D "ayout -nogpu", "sample: ");
    // an image of another size than the file's: the first sample
    write_data(D "dbig.data", D "l1.list", D "t1big.ayl", 3, gains_off);
    expect_refusal("an image of another size", D "dbig.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: image obj/aycli/a.ppm is 64x32, the packed file says 65x32\n");
    // mosaic = 2
    write_data(D "dm2.data", D "l1.list", D "t1.ayl", 3, "mosaic = 2\n");
    expect_refusal("mosaic = 2", D "dm2.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: mosaic must be from 0 to 1\n");
    write_data(D "dm3.data", D "l1.list", D "t1.ayl", 3, "mosaic = abc\n");
    expect_refusal("mosaic = abc", D "dm3.data " D "mask.cfg 1 " D "ayout -nogpu", 1, "sample: mosaic is not a number: abc\n");
    // -seed
    expect_refusal("-seed abc", D "d1.data " D "mask.cfg 1 " D "ayout -seed abc -nogpu", 1, "sample: -seed must be a non-negative integer\n");
    expect_refusal("-seed -1", D "d1.data " D "mask.cfg 1 " D "ayout -seed -1 -nogpu", 1, "sample: -seed must be a non-negative integer\n");
    expect_refusal("-seed 1x", D "d1.data " D "mask.cfg 1 " D "ayout -seed 1x -nogpu", 1, "sample: -seed must be a non-negative integer\n");
    // a missing image: the list [a.ppm, gone.ppm] (gone.ppm is in the packed file, no file on disk), mosaic 0: the first sample that draws
    // position 1 fails, after the lines of the samples before it (the test computes k with the library's own draws: p0 = below(state, 2))
    write_data(D "dgone.data", D "lgone.list", D "t3.ayl", 3, gains_off);
    {
        int k = 0;
        st = sample(D "dgone.data " D "mask.cfg 40 " D "ayout -nogpu", &out, &err);
        CHECK(st == 1, "a missing image: exit status %d, want 1", st);
        CHECK(ends_with_line(err, "sample: cannot open obj/aycli/gone.ppm\n"), "a missing image: stderr \"%s\"", err);
        k = line_count(out, "sample ");
        CHECK(strstr(out, "wrote") == 0, "a missing image: the summary line was written");
        {   // the failing sample is the first with p0 = 1: the lines before it were written (k of them, each followed by its rows)
            int j, first_bad = -1;
            for (j = 0; j < 40 && first_bad < 0; ++j) {
                uint64_t s2;
                s2 = ayolo_state(1, (uint64_t)j);
                if (ayolo_below(&s2, 2) == 1) first_bad = j;
            }
            CHECK(first_bad >= 0 && k == first_bad, "a missing image: %d sample lines before the failure, the first draw of position 1 is sample %d", k, first_bad);
        }
        free(out);
        free(err);
    }
    // -nogpu and -seed before the positional arguments (main deletes them and leaves NULLs in argv)
    remove(D "ayout/sample_0000.png");
    st = sample("-nogpu -seed 7 " D "d1.data " D "mask.cfg 1 " D "ayout", &out, &err);
    CHECK(st == 0 && strstr(out, "wrote 1 samples to obj/aycli/ayout\n") != 0, "flags before the positionals: exit %d, stdout:\n%s\nstderr: %.300s", st, out, err);
    CHECK(access(D "ayout/sample_0000.png", R_OK) == 0, "flags before the positionals: the PNG was not written");
    free(out);
    free(err);
    (void)i;
}

// ---------------------------------------------------------------- 34
static void st_sample_square(void)
{
    char *out, *err;
    int st;
    image im;
    cur = "sample_square";
    st = sample(D "dwide1.data " D "wide.cfg 1 " D "ayout -nogpu", &out, &err);
    CHECK(st == 1 && ends_with_line(err, "sample: mosaic needs a square net of even side, this one is 32x16\n") && out[0] == 0, "a 32x16 net with mosaic 1: exit %d, stderr \"%s\", stdout \"%s\"", st, err, out);
    free(out);
    free(err);
    remove(D "ayout/sample_0000.png");
    st = sample(D "dwide0.data " D "wide.cfg 1 " D "ayout -nogpu", &out, &err);
    // the 64x32 image fills the 32x16 net (tile 32x16, pad 0); the box (0,0,32,32) is (0,0,16,16): x 8/32, y 8/16, w 16/32, h 16/16
    CHECK(st == 0, "a 32x16 net with mosaic 0: exit %d, stderr %.300s", st, err);
    CHECK(strcmp(out, "sample 0 a.ppm mosaic=0 rows=1 objects=1 outside=0 filtered=0 cut=0\n  0 2 0.250000 0.500000 0.500000 1.000000\nwrote 1 samples to obj/aycli/ayout\n") == 0, "a 32x16 net: stdout:\n%s", out);
    im = load_png(D "ayout/sample_0000.png");
    CHECK(im.w == 32 && im.h == 16, "the PNG is %dx%d, want 32x16", im.w, im.h);
    if (im.w == 32 && im.h == 16) {
        chk_png("square net image", im, 24, 8, 200, 100, 50);
        chk_png("square net outline", im, 0, 0, 255, 0, 255);
        chk_png("square net outline", im, 16, 8, 255, 0, 255);
    }
    free_image(im);
    free(out);
    free(err);
}

int main(void)
{
    atexit(bail);
    fixture();
    st_sample_masks();
    st_sample_box();
    st_sample_refused();
    st_sample_square();
    finished = 1;
    if (fails) {
        printf("aycli: FAILED %d of %d checks\n", fails, checks);
        return 1;
    }
    printf("aycli: PASS (%d checks)\n", checks);
    return 0;
}
