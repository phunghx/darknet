// Instance masks through the command line: `darknet detector map` with iou_type = segm, run through system() with the output in obj/.
// Run from the repository root; the program is ./darknet (the environment variable MAP_DARKNET names another one: the mutant runs use it).
// Spec: .planmcp/spec-m2c2-proto-masks.md, statements 27 to 31.
//
//   27 map_segm   a forced net on 3 images: `map` exits 0, the JSON reads back with map_dets_read_ex(..., MAP_SEGM), its keys are
//                 image_id, category_id, bbox, segmentation {size, counts}, score in that order, size = [h, w], every counts string
//                 decodes to the expected mask, and the 12 lines are `mapjson ... segm`'s and a hand-derived AP
//   28 cap        mask_maxdets = 3: at most 3 lines per (image, class), the 3 largest scores; 0 refused before the TSV is read
//   29 refused    iou_type = segm with a version 1 TSV, with a box-only net, iou_type = foo: exit 1, the message, nothing on stdout
//   30 bbox_same  iou_type = bbox (and no key) on the mask net writes no segmentation; `valid` writes the same bytes
//   31 gpu        (GPU build) `map` with and without -nogpu writes the same JSON bytes
//
// The net (32 x 32 x 3, 8 x 8 grid, one 8 x 8 prototype plane, NM 1, 80 classes) is forced: layer 0 is the identity, the prototype
// convolution reads the blue channel (P = 10 (B - .5), stride 4: the plane sample (py, px) is the pixel (4 py, 4 px)), the head
// convolution (stride 4) gives every cell the box 12 x 12 pixels centred on the cell, the coefficient 1, class 0 the logit
// 40 (R - .75) and class 1 the logit 40 (G - .75) (the red and green channels at the pixel (4 j, 4 i) of the cell (i, j)), every other class
// -30. So each image holds its detections as marker pixels and its prototype as the blue samples, and the images are the ground
// truth of the test: a PPM per image. Image 3 is 32 x 24: letterboxed into the net with a pad of 4 rows on each side.
//
// Hand-derived AP (spec 27). Each image holds one ground-truth triangle (class 0) and one true detection of it, whose mask is the
// bilinear upsample of a blue pattern cut by the box; the masks have IoU .824 (image 1), .777 (image 2), .515 (image 3) with their
// triangles (checked from the decoded JSON, every IoU at least .01 from the 10 thresholds .50, .55 .. .95). The scores order the
// detections 1, 2, 3; image 1 holds 5 more detections of class 0 (empty masks, IoU 0) and 4 of class 1 (a category without ground
// truth), all with lower scores than the three, and one that NMS suppresses. The marker bytes are chosen so that no printed score
// (6 decimals) lies within 2e-7 of a rounding boundary: the GPU's sigmoid and the CPU's differ in the last bits of a float. Threshold t: detection k is a true positive iff IoU_k >= t.
//   t = .50                  all 3: precision 1 at recall 1/3, 2/3, 1: the 101 recall thresholds 0 .. 1 all see 1: AP 101/101
//   t = .55 .60 .65 .70 .75  detections 1 and 2: recall 2/3, precision 1: the thresholds 0 .. .66 (67 of them) see 1: AP 67/101
//   t = .80                  detection 1: recall 1/3: the thresholds 0 .. .33 (34): AP 34/101
//   t = .85 .90 .95          none: AP 0
// AP = (101 + 5 * 67 + 34) / 1010 = 470/1010 = .465347, AP50 = 1, AP75 = 67/101 = .663366, and the same for the small area range (every
// ground truth has area 72 and every detection box 144 or less: both below 32^2), -1 for medium and large (no ground truth). Recall: 1 at
// t = .5, 2/3 at five thresholds, 1/3 at one, 0 at three: AR = (1 + 10/3 + 1/3) / 10 = 14/30 = .466667 for maxDets 1, 10 and 100 (each
// image's best detection is its true one) and for small.
#include "map.h"
#include "proto_layer.h"
#include "rle.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

static int mc_checks, mc_fails;

#define MC_CHECK(cond, ...)                \
    do {                                   \
        ++mc_checks;                       \
        if (!(cond)) {                     \
            ++mc_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

static const char *mc_bin(void)
{
    const char *e = getenv("MAP_DARKNET");
    return e && e[0] ? e : "./darknet";
}

static char *mc_slurp(const char *path, size_t *len)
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

static int mc_write(const char *path, const char *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite(data, 1, n, f);
    fclose(f);
    return 0;
}

static int mc_run_flags(const char *args, const char *flags, const char *out, const char *err)
{
    char cmd[2048];
    int st;
    snprintf(cmd, sizeof cmd, "%s detector %s %s > %s 2> %s", mc_bin(), args, flags, out, err);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static int mc_run(const char *args, const char *out, const char *err)
{
    return mc_run_flags(args, "-nogpu", out, err);
}

// ---------------------------------------------------------------- the images
typedef struct {
    int w, h, pad;            // pad: rows of the net above the image (the net is 32 x 32)
    double tri[6];            // the ground-truth triangle, pixels of the image
    double box[4];            // the ground-truth box x, y, w, h
    int table[8][8];          // the blue bytes at the pixels (4 px, 4 py - pad); a row outside the image is the letterbox pad (.5: P = 0)
} mc_img;

static const mc_img mc_imgs[3] = {
    {32, 32, 0, {12, 12, 24, 12, 12, 24}, {12, 12, 12, 12},
     {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 77, 77, 77, 77, 77, 51}, {0, 0, 77, 205, 205, 141, 51, 0}, {0, 0, 77, 205, 141, 51, 0, 0}, {0, 0, 77, 141, 51, 0, 0, 0},
      {0, 0, 77, 51, 0, 0, 0, 0}, {0, 0, 51, 0, 0, 0, 0, 0}}},
    {32, 32, 0, {4, 4, 16, 4, 4, 16}, {4, 4, 12, 12},
     {{101, 101, 101, 101, 101, 75, 0, 0}, {101, 229, 229, 165, 75, 0, 0, 0}, {101, 229, 165, 75, 0, 0, 0, 0}, {101, 165, 75, 0, 0, 0, 0, 0}, {101, 75, 0, 0, 0, 0, 0, 0}, {75, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}}},
    {32, 24, 4, {8, 4, 20, 4, 8, 16}, {8, 4, 12, 12},
     {{-1, -1, -1, -1, -1, -1, -1, -1}, {0, 48, 48, 48, 48, 48, 21, 0}, {0, 48, 175, 175, 112, 21, 0, 0}, {0, 48, 175, 112, 21, 0, 0, 0}, {0, 48, 112, 21, 0, 0, 0, 0}, {0, 48, 21, 0, 0, 0, 0, 0},
      {0, 21, 0, 0, 0, 0, 0, 0}, {-1, -1, -1, -1, -1, -1, -1, -1}}},
};

// a detection: image, class (0 or 1), the cell (cx, cy) of the 8 x 8 grid, and the byte of the red (class 0) or green (class 1) marker
typedef struct {
    int image, cls, cx, cy, byte;
} mc_det;

// image 1: the true detection (cell 4, 4: the box [12, 24]^2), 5 false ones of class 0 and 4 of class 1; one true detection in each of images 2 and 3
static const mc_det mc_dets[] = {
    {0, 0, 4, 4, 254}, {0, 0, 0, 0, 241}, {0, 0, 3, 0, 235}, {0, 0, 6, 0, 225}, {0, 0, 0, 3, 215}, {0, 0, 0, 6, 207},
    {0, 1, 6, 3, 238}, {0, 1, 6, 6, 220}, {0, 1, 3, 6, 220}, {0, 1, 7, 7, 220},
    {1, 0, 2, 2, 251},
    {2, 0, 3, 3, 248},
};
#define MC_NDET ((int)(sizeof mc_dets / sizeof mc_dets[0]))

// a detection that NMS suppresses (the box [12, 24] x [16, 28] against the true detection's [12, 24]^2: IoU .5 > .45, and a lower score): no
// line of the JSON is it, and its mask is never made
static const mc_det mc_sup = {0, 0, 4, 5, 245};

// the PPM of an image: the markers and the blue samples; everything else 0
static void mc_image_bytes(int k, unsigned char *rgb)
{
    const mc_img *im = &mc_imgs[k];
    int d, px, py;
    memset(rgb, 0, (size_t)im->w * im->h * 3);
    for (py = 0; py < 8; ++py) {
        for (px = 0; px < 8; ++px) {
            int y = 4 * py - im->pad;
            if (y >= 0 && y < im->h && im->table[py][px] >= 0) rgb[((size_t)y * im->w + (size_t)4 * px) * 3 + 2] = (unsigned char)im->table[py][px];
        }
    }
    for (d = 0; d <= MC_NDET; ++d) {
        int y;
        const mc_det *m = d < MC_NDET ? &mc_dets[d] : &mc_sup;
        if (m->image != k) continue;
        y = 4 * m->cy - im->pad;
        rgb[((size_t)y * im->w + (size_t)4 * m->cx) * 3 + (m->cls == 0 ? 0 : 1)] = (unsigned char)m->byte;
    }
}

static void mc_write_ppm(int k, const char *path)
{
    const mc_img *im = &mc_imgs[k];
    char head[64];
    size_t n = (size_t)im->w * im->h * 3;
    unsigned char *rgb = malloc(n);
    FILE *f = fopen(path, "wb");
    int hl = snprintf(head, sizeof head, "P6\n%d %d\n255\n", im->w, im->h);
    mc_image_bytes(k, rgb);
    if (!f) {
        printf("  cannot write %s\n", path);
        exit(2);
    }
    fwrite(head, 1, (size_t)hl, f);
    fwrite(rgb, 1, n, f);
    fclose(f);
    free(rgb);
}

// ---------------------------------------------------------------- the expected mask of a detection (an oracle with no code of src/ in it)
// The prototype plane of image k: P(py, px) = 10 (byte / 255 - .5), 0 on the pad rows
static double mc_proto(const mc_img *im, int py, int px)
{
    int b = im->table[py][px];
    return b < 0 ? 0.0 : 10.0 * (b / 255.0 - 0.5);
}

static double mc_lerp(double a, double b, double t)
{
    return a + (b - a) * t;
}

// the mask of image k cut by the box [bx1, bx2) x [by1, by2) (pixels of the image): the plane at the sample point of each pixel, the net being
// 32 x 32 and the image 32 wide (no scale in x) and h tall (no scale in y) with a pad of `pad` rows
static void mc_expected(int k, double bx1, double bx2, double by1, double by2, uint8_t *out)
{
    const mc_img *im = &mc_imgs[k];
    int u, v;
    for (u = 0; u < im->w; ++u) {
        for (v = 0; v < im->h; ++v) {
            double sx = ((u + 0.5) + 0.0) / 4 - 0.5, sy = ((v + 0.5) + im->pad) / 4 - 0.5, fx, fy, z, row[2];
            int x0, y0, r, c;
            out[u * im->h + v] = 0;
            if (!(u + 0.5 >= bx1 && u + 0.5 < bx2 && v + 0.5 >= by1 && v + 0.5 < by2)) continue;
            if (sx < 0) sx = 0;
            if (sy < 0) sy = 0;
            x0 = (int)floor(sx);
            y0 = (int)floor(sy);
            fx = sx - x0;
            fy = sy - y0;
            for (r = 0; r < 2; ++r) {
                int yy = y0 + r > 7 ? 7 : y0 + r;
                double a, b;
                c = x0 > 7 ? 7 : x0;
                a = mc_proto(im, yy, c);
                c = x0 + 1 > 7 ? 7 : x0 + 1;
                b = mc_proto(im, yy, c);
                row[r] = mc_lerp(a, b, fx);
            }
            z = mc_lerp(row[0], row[1], fy);
            out[u * im->h + v] = z > 0;
        }
    }
}

// the box of a detection in pixels of its image (not clipped): 12 x 12 centred on the cell (cell centre 4 c + 2 in the net)
static void mc_det_box(const mc_det *d, double *x1, double *x2, double *y1, double *y2)
{
    const mc_img *im = &mc_imgs[d->image];
    *x1 = 4.0 * d->cx + 2 - 6;
    *x2 = 4.0 * d->cx + 2 + 6;
    *y1 = 4.0 * d->cy + 2 - 6 - im->pad;
    *y2 = 4.0 * d->cy + 2 + 6 - im->pad;
}

// the score of a marker byte: sigmoid(40 (byte / 255 - .75))
static double mc_score(int byte)
{
    return 1.0 / (1.0 + exp(-40.0 * (byte / 255.0 - 0.75)));
}

static double mc_iou(const uint8_t *a, const uint8_t *b, int n)
{
    int k, in = 0, un = 0;
    for (k = 0; k < n; ++k) {
        in += a[k] && b[k];
        un += a[k] || b[k];
    }
    return un ? (double)in / un : 0.0;
}

// ---------------------------------------------------------------- the files
static const char mc_mask_cfg[] =
    "[net]\nbatch=1\nwidth=32\nheight=32\nchannels=3\n\n"
    "[convolutional]\nfilters=3\nsize=1\nstride=1\npad=0\nactivation=linear\n\n"
    "[convolutional]\nfilters=1\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
    "[proto]\ntruth_block=1\n\n[route]\nlayers=0\n\n"
    "[convolutional]\nfilters=85\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
    "[detect]\nclasses=80\nmax=1\nmask=1\nproto=2\ntruth_block=0\n";

static const char mc_box_cfg[] =
    "[net]\nbatch=1\nwidth=32\nheight=32\nchannels=3\n\n"
    "[convolutional]\nfilters=84\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
    "[detect]\nclasses=80\nmax=1\n";

// parse the cfg, set the weights of the forced net, save them
static int mc_make_net(void)
{
    network *net;
    layer *c0, *c1, *hd;
    int f, k;
    mc_write("obj/maskcli.cfg", mc_mask_cfg, sizeof mc_mask_cfg - 1);
    gpu_index = -1;
    net = parse_network_cfg("obj/maskcli.cfg");
    c0 = &net->layers[0];
    c1 = &net->layers[1];
    hd = &net->layers[4];
    if (net->n != 6 || c0->nweights != 9 || c1->nweights != 3 || hd->nweights != 85 * 3) {
        printf("  the forced net has an unexpected shape (%d layers, %d, %d, %d weights)\n", net->n, c0->nweights, c1->nweights, hd->nweights);
        return -1;
    }
    memset(c0->weights, 0, 9 * sizeof(float));
    memset(c0->biases, 0, 3 * sizeof(float));
    for (k = 0; k < 3; ++k) c0->weights[k * 3 + k] = 1.f;
    memset(c1->weights, 0, 3 * sizeof(float));
    c1->weights[2] = 10.f;     // blue
    c1->biases[0] = -5.f;
    memset(hd->weights, 0, (size_t)hd->nweights * sizeof(float));
    for (f = 0; f < 85; ++f) hd->biases[f] = f < 2 ? 0.f : (f < 4 ? (float)log(3.0) : (f == 84 ? 1.f : -30.f));
    hd->weights[4 * 3 + 0] = 40.f;   // class 0: red
    hd->weights[5 * 3 + 1] = 40.f;   // class 1: green
    hd->biases[4] = hd->biases[5] = -30.f;
    save_weights(net, "obj/maskcli.weights");
    free_network(net);
    return 0;
}

static void mc_write_files(void)
{
    char tsv[2048], json[2048], list[256];
    int len = 0, d;
    // the list and the images
    mc_write_ppm(0, "obj/maskcli_img_1.ppm");
    mc_write_ppm(1, "obj/maskcli_img_2.ppm");
    mc_write_ppm(2, "obj/maskcli_img_3.ppm");
    len = snprintf(list, sizeof list, "obj/maskcli_img_1.ppm\nobj/maskcli_img_2.ppm\nobj/maskcli_img_3.ppm\n");
    mc_write("obj/maskcli_list.txt", list, (size_t)len);
    // the ground truth: MAPGT version 2 (3 images, 2 categories, 3 annotations), and the same as a COCO json
    len = snprintf(tsv, sizeof tsv, "MAPGT\t2\t3\t2\t3\n1\t32\t32\n2\t32\t32\n3\t32\t24\n1\n2\n");
    for (d = 0; d < 3; ++d) {
        const mc_img *im = &mc_imgs[d];
        len += snprintf(tsv + len, sizeof tsv - (size_t)len, "%d\t1\t%g\t%g\t%g\t%g\t72\t0\tP%g,%g,%g,%g,%g,%g\n", d + 1, im->box[0], im->box[1], im->box[2], im->box[3], im->tri[0], im->tri[1],
                        im->tri[2], im->tri[3], im->tri[4], im->tri[5]);
    }
    mc_write("obj/maskcli_gt.tsv", tsv, (size_t)len);
    len = snprintf(json, sizeof json,
                   "{\"images\":[{\"id\":1,\"width\":32,\"height\":32},{\"id\":2,\"width\":32,\"height\":32},{\"id\":3,\"width\":32,\"height\":24}],"
                   "\"categories\":[{\"id\":1,\"name\":\"a\"},{\"id\":2,\"name\":\"b\"}],\"annotations\":[");
    for (d = 0; d < 3; ++d) {
        const mc_img *im = &mc_imgs[d];
        len += snprintf(json + len, sizeof json - (size_t)len,
                        "%s{\"id\":%d,\"image_id\":%d,\"category_id\":1,\"bbox\":[%g,%g,%g,%g],\"area\":72,\"iscrowd\":0,\"segmentation\":[[%g,%g,%g,%g,%g,%g]]}", d ? "," : "", d + 1, d + 1, im->box[0],
                        im->box[1], im->box[2], im->box[3], im->tri[0], im->tri[1], im->tri[2], im->tri[3], im->tri[4], im->tri[5]);
    }
    len += snprintf(json + len, sizeof json - (size_t)len, "]}\n");
    mc_write("obj/maskcli_gt.json", json, (size_t)len);
    // the version 1 file of the same ground truth (statement 29)
    len = snprintf(tsv, sizeof tsv, "MAPGT\t1\t3\t2\t3\n1\t32\t32\n2\t32\t32\n3\t32\t24\n1\n2\n1\t1\t12\t12\t12\t12\t72\t0\n2\t1\t4\t4\t12\t12\t72\t0\n3\t1\t8\t4\t12\t12\t72\t0\n");
    mc_write("obj/maskcli_gt_v1.tsv", tsv, (size_t)len);
}

static void mc_write_data(const char *path, const char *iou_type, const char *extra, const char *gt)
{
    char buf[1024];
    int n = snprintf(buf, sizeof buf, "classes = 80\nvalid = obj/maskcli_list.txt\nnames = data/coco.names\neval = coco\nresults = obj\ngt = %s\n%s%s%s%s", gt, iou_type ? "iou_type = " : "", iou_type ? iou_type : "",
                     iou_type ? "\n" : "", extra);
    mc_write(path, buf, (size_t)n);
}

// ---------------------------------------------------------------- the lines of a JSON
typedef struct {
    int image, cat, h, w;
    double box[4], score;
    char *counts;           // the string with the escape undone
    int order_ok;           // the keys are in the order of the spec
    int det;                // the index in mc_dets of the detection this line is, -1 when none matches
} mc_line;

// the lines of the JSON written by `map` (one object per line, a comma at the end)
static int mc_lines(const char *path, mc_line **out)
{
    size_t n;
    char *text = mc_slurp(path, &n), *p, *save = 0;
    mc_line *L = 0;
    int cnt = 0;
    if (!text) return -1;
    for (p = strtok_r(text, "\n", &save); p; p = strtok_r(0, "\n", &save)) {
        mc_line l;
        char counts[4096];
        const char *k_img = strstr(p, "\"image_id\""), *k_cat = strstr(p, "\"category_id\""), *k_box = strstr(p, "\"bbox\""), *k_seg = strstr(p, "\"segmentation\""), *k_size = strstr(p, "\"size\""),
                   *k_cnt = strstr(p, "\"counts\""), *k_score = strstr(p, "\"score\"");
        if (p[0] != '{') continue;
        memset(&l, 0, sizeof l);
        l.order_ok = k_img && k_cat && k_box && k_seg && k_size && k_cnt && k_score && k_img < k_cat && k_cat < k_box && k_box < k_seg && k_seg < k_size && k_size < k_cnt && k_cnt < k_score;
        if (sscanf(p, "{\"image_id\":%d, \"category_id\":%d, \"bbox\":[%lf, %lf, %lf, %lf], \"segmentation\":{\"size\":[%d, %d], \"counts\":\"%4000[^\"]\"}, \"score\":%lf}", &l.image, &l.cat, &l.box[0], &l.box[1],
                   &l.box[2], &l.box[3], &l.h, &l.w, counts, &l.score) != 10) {
            l.order_ok = 0;
            counts[0] = 0;
        }
        {
            // undo the escape: every \\ is one backslash
            size_t i, o = 0, m = strlen(counts);
            l.counts = malloc(m + 1);
            for (i = 0; i < m; ++i) {
                if (counts[i] == '\\' && i + 1 < m && counts[i + 1] == '\\') ++i;
                l.counts[o++] = counts[i];
            }
            l.counts[o] = 0;
        }
        l.det = -1;
        L = realloc(L, (size_t)(cnt + 1) * sizeof *L);
        L[cnt++] = l;
    }
    free(text);
    *out = L;
    return cnt;
}

static void mc_free_lines(mc_line *L, int n)
{
    int k;
    for (k = 0; k < n; ++k) free(L[k].counts);
    free(L);
}

// the design detection a line is: the same image, the category of its class and the box (the print_cocos clip of the 12 x 12 box)
static int mc_match(const mc_line *l)
{
    int d;
    for (d = 0; d < MC_NDET; ++d) {
        double x1, x2, y1, y2, bx, by, bw, bh;
        const mc_img *im = &mc_imgs[mc_dets[d].image];
        if (mc_dets[d].image + 1 != l->image || mc_dets[d].cls + 1 != l->cat) continue;
        mc_det_box(&mc_dets[d], &x1, &x2, &y1, &y2);
        bx = x1 < 0 ? 0 : x1;
        by = y1 < 0 ? 0 : y1;
        bw = (x2 > im->w ? im->w : x2) - bx;
        bh = (y2 > im->h ? im->h : y2) - by;
        if (fabs(l->box[0] - bx) < 1e-3 && fabs(l->box[1] - by) < 1e-3 && fabs(l->box[2] - bw) < 1e-3 && fabs(l->box[3] - bh) < 1e-3) return d;
    }
    return -1;
}

// ---------------------------------------------------------------- 27
static void mc_map_segm(void)
{
    static const char extra[] = "";
    mc_line *L = 0;
    int n, k, rc, tp_ok = 0, lines = 0, p;
    char *out, *err, *want, *mj;
    size_t on, en;
    map_dets *d = 0;
    char e[512];
    double iou[3] = {0, 0, 0};
    mc_write_data("obj/maskcli_segm.data", "segm", extra, "obj/maskcli_gt.tsv");
    rc = mc_run("map obj/maskcli_segm.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_dets", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    MC_CHECK(rc == 0, "27 map: exit %d", rc);
    out = mc_slurp("obj/maskcli_stdout.txt", &on);
    err = mc_slurp("obj/maskcli_stderr.txt", &en);
    if (rc != 0) printf("%s\n", err ? err : "");
    // the JSON reads back
    MC_CHECK(map_dets_read_ex("obj/maskcli_dets.json", MAP_SEGM, &d, e, sizeof e) == 0, "27 the JSON is not read by map_dets_read_ex(..., MAP_SEGM): %s", e);
    MC_CHECK(d && map_dets_count(d) == MC_NDET, "27 the JSON holds %d detections, expected %d", d ? map_dets_count(d) : -1, MC_NDET);
    if (d) map_dets_free(d);
    n = mc_lines("obj/maskcli_dets.json", &L);
    MC_CHECK(n == MC_NDET, "27 %d lines in the JSON, expected %d", n, MC_NDET);
    for (k = 0; k < n; ++k) {
        mc_line *l = &L[k];
        uint8_t exp[1024], got[1024];
        rle_t r;
        memset(got, 0, sizeof got);
        int dd, ok_size, ok_mask = 0, ok_score = 0;
        double x1, x2, y1, y2;
        MC_CHECK(l->order_ok, "27 line %d: the keys are not image_id, category_id, bbox, segmentation {size, counts}, score in that order", k);
        l->det = mc_match(l);
        MC_CHECK(l->det >= 0, "27 line %d (image %d, category %d, box %g %g %g %g): no designed detection has that box", k, l->image, l->cat, l->box[0], l->box[1], l->box[2], l->box[3]);
        if (l->det < 0 || l->image < 1 || l->image > 3) continue;
        dd = l->det;
        ok_size = l->h == mc_imgs[l->image - 1].h && l->w == mc_imgs[l->image - 1].w;
        MC_CHECK(ok_size, "27 line %d: size [%d, %d], expected [%d, %d] (h, w)", k, l->h, l->w, mc_imgs[l->image - 1].h, mc_imgs[l->image - 1].w);
        if (!ok_size) continue;
        mc_det_box(&mc_dets[dd], &x1, &x2, &y1, &y2);
        mc_expected(l->image - 1, x1, x2, y1, y2, exp);
        if (rle_from_string(&r, l->counts, strlen(l->counts), (uint32_t)l->h, (uint32_t)l->w, 0, 0) == 0 && rle_decode(&r, got) == 0) {
            ok_mask = memcmp(exp, got, (size_t)l->h * l->w) == 0;
            rle_free(&r);
        }
        MC_CHECK(ok_mask, "27 line %d (image %d, class %d, cell %d %d): the mask is not the expected one", k, l->image, mc_dets[dd].cls, mc_dets[dd].cx, mc_dets[dd].cy);
        ok_score = fabs(l->score - mc_score(mc_dets[dd].byte)) < 2e-6;
        MC_CHECK(ok_score, "27 line %d: score %f, expected %f", k, l->score, mc_score(mc_dets[dd].byte));
        // the true detections: IoU with the ground-truth triangle
        if (mc_dets[dd].cls == 0 && ((mc_dets[dd].image == 0 && dd == 0) || (mc_dets[dd].image == 1) || (mc_dets[dd].image == 2))) {
            const mc_img *im = &mc_imgs[mc_dets[dd].image];
            uint8_t truth[1024];
            rle_t t;
            const char *why = "";
            if (rle_from_poly(&t, im->tri, 3, (uint32_t)im->h, (uint32_t)im->w, &why) == 0 && rle_decode(&t, truth) == 0) {
                iou[mc_dets[dd].image] = mc_iou(got, truth, im->w * im->h);
                rle_free(&t);
                ++tp_ok;
            }
        }
    }
    MC_CHECK(tp_ok == 3, "27 %d of the 3 true detections found", tp_ok);
    // the IoUs are in the bands the derivation needs, each at least .01 from the thresholds
    {
        static const double lo[3] = {0.80, 0.75, 0.50}, hi[3] = {0.85, 0.80, 0.55};
        for (k = 0; k < 3; ++k) {
            int t;
            double worst = 1;
            MC_CHECK(iou[k] >= lo[k] + 0.01 && iou[k] < hi[k] - 0.01, "27 image %d: mask IoU %.4f, expected in [%.2f, %.2f) with a margin of .01", k + 1, iou[k], lo[k], hi[k]);
            for (t = 0; t < 10; ++t) {
                double dist = fabs(iou[k] - (0.5 + 0.05 * t));
                if (dist < worst) worst = dist;
            }
            MC_CHECK(worst >= 0.01, "27 image %d: mask IoU %.4f is %.4f from a threshold", k + 1, iou[k], worst);
        }
        printf("  mask IoU of the true detections: %.4f %.4f %.4f\n", iou[0], iou[1], iou[2]);
    }
    mc_free_lines(L, n);
    // the 12 lines: the evaluator's on the same file, and the hand-derived ones
    for (p = 0; out && p < (int)on; ++p) lines += out[p] == '\n';
    MC_CHECK(out && lines == 12, "27 stdout has %d lines", lines);
    rc = mc_run("mapjson obj/maskcli_gt.tsv obj/maskcli_dets.json segm", "obj/maskcli_stdout2.txt", "obj/maskcli_stderr2.txt");
    mj = mc_slurp("obj/maskcli_stdout2.txt", 0);
    MC_CHECK(rc == 0 && out && mj && strcmp(out, mj) == 0, "27 map and mapjson ... segm print different lines");
    {
        map_params pr;
        double stats[12] = {470.0 / 1010, 1.0, 67.0 / 101, 470.0 / 1010, -1, -1, 14.0 / 30, 14.0 / 30, 14.0 / 30, 14.0 / 30, -1, -1};
        FILE *f = fopen("obj/maskcli_hand.txt", "w");
        map_params_default(&pr);
        pr.iou_type = MAP_SEGM;
        map_print_summary(f, &pr, stats);
        fclose(f);
        want = mc_slurp("obj/maskcli_hand.txt", 0);
        MC_CHECK(out && want && strcmp(out, want) == 0, "27 the 12 lines differ from the hand-derived AP\n--- got\n%s--- hand (AP 470/1010, AP50 1, AP75 67/101, AR 14/30)\n%s", out ? out : "(none)", want ? want : "(none)");
        free(want);
    }
    free(out);
    free(err);
    free(mj);
}

// ---------------------------------------------------------------- 28
// the lines of a JSON per (image, category): their number and their scores, largest first
static void mc_per_group(const mc_line *L, int n, int image, int cat, double *scores, int *cnt)
{
    int k, i, m = 0;
    for (k = 0; k < n; ++k) {
        if (L[k].image == image && L[k].cat == cat) scores[m++] = L[k].score;
    }
    for (i = 1; i < m; ++i) {
        double v = scores[i];
        int j = i - 1;
        while (j >= 0 && scores[j] < v) {
            scores[j + 1] = scores[j];
            --j;
        }
        scores[j + 1] = v;
    }
    *cnt = m;
}

static void mc_cap(void)
{
    mc_line *L = 0, *L3 = 0;
    int n, n3, rc, g, k;
    double s[64];
    int cnt;
    char *out3, *out100;
    // the default (100): every detection has a line
    n = mc_lines("obj/maskcli_dets.json", &L);
    mc_per_group(L, n, 1, 1, s, &cnt);
    MC_CHECK(cnt == 6, "28 the default keeps %d lines of image 1, class 0 (6 expected)", cnt);
    mc_per_group(L, n, 1, 2, s, &cnt);
    MC_CHECK(cnt == 4, "28 the default keeps %d lines of image 1, class 1 (4 expected)", cnt);
    mc_free_lines(L, n);
    out100 = mc_slurp("obj/maskcli_stdout.txt", 0);
    // mask_maxdets = 3
    mc_write_data("obj/maskcli_cap.data", "segm", "mask_maxdets = 3\n", "obj/maskcli_gt.tsv");
    rc = mc_run("map obj/maskcli_cap.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_cap", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    MC_CHECK(rc == 0, "28 map with mask_maxdets = 3: exit %d", rc);
    n3 = mc_lines("obj/maskcli_cap.json", &L3);
    MC_CHECK(n3 == 8, "28 %d lines with mask_maxdets = 3, expected 8 (3 + 3 + 1 + 1)", n3);
    {
        // image 1, class 0: the scores of the bytes 254, 241, 235 (the 3 largest of 254 241 235 225 215 207); class 1: 238, 220, 220 (of 238, 220, 220, 220)
        static const int want0[3] = {254, 241, 235}, want1[3] = {238, 220, 220};
        for (g = 0; g < 2; ++g) {
            mc_per_group(L3, n3, 1, g + 1, s, &cnt);
            MC_CHECK(cnt == 3, "28 image 1, class %d: %d lines, expected 3", g, cnt);
            for (k = 0; k < cnt && k < 3; ++k) MC_CHECK(fabs(s[k] - mc_score(g ? want1[k] : want0[k])) < 2e-6, "28 image 1, class %d: the %d-th largest score kept is %f, expected %f", g, k, s[k], mc_score(g ? want1[k] : want0[k]));
        }
        mc_per_group(L3, n3, 2, 1, s, &cnt);
        MC_CHECK(cnt == 1, "28 image 2: %d lines", cnt);
        mc_per_group(L3, n3, 3, 1, s, &cnt);
        MC_CHECK(cnt == 1, "28 image 3: %d lines", cnt);
    }
    // the cap changes no metric here: the true detections are the largest scores
    out3 = mc_slurp("obj/maskcli_stdout.txt", 0);
    MC_CHECK(out3 && out100 && strcmp(out3, out100) == 0, "28 the 12 lines with mask_maxdets = 3 differ from those of the default");
    free(out3);
    free(out100);
    mc_free_lines(L3, n3);
    // mask_maxdets = 0: refused before the TSV (which does not exist) or the cfg (which does not exist) is read
    mc_write_data("obj/maskcli_cap0.data", "segm", "mask_maxdets = 0\n", "obj/maskcli_nothere.tsv");
    rc = mc_run("map obj/maskcli_cap0.data obj/maskcli_no_such.cfg", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    {
        char *e = mc_slurp("obj/maskcli_stderr.txt", 0), *o = mc_slurp("obj/maskcli_stdout.txt", 0);
        MC_CHECK(rc == 1, "28 mask_maxdets = 0: exit %d, expected 1", rc);
        MC_CHECK(e && strstr(e, "map: mask_maxdets must be at least 1") && !strstr(e, "maskcli_nothere") && !strstr(e, "maskcli_no_such"), "28 mask_maxdets = 0: stderr '%s'", e ? e : "(none)");
        MC_CHECK(o && o[0] == 0, "28 mask_maxdets = 0: stdout is not empty");
        free(e);
        free(o);
    }
    // iou_type = bbox ignores the key
    mc_write_data("obj/maskcli_cap0b.data", "bbox", "mask_maxdets = 0\n", "obj/maskcli_nothere.tsv");
    rc = mc_run("map obj/maskcli_cap0b.data obj/maskcli_no_such.cfg", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    {
        char *e = mc_slurp("obj/maskcli_stderr.txt", 0);
        MC_CHECK(rc == 1 && e && strstr(e, "maskcli_nothere.tsv") && !strstr(e, "mask_maxdets"), "28 iou_type = bbox with mask_maxdets = 0: exit %d, stderr '%s'", rc, e ? e : "(none)");
        free(e);
    }
}

// ---------------------------------------------------------------- 29
static void mc_refused_case(const char *what, const char *args, const char *needle, const char *not_needle)
{
    char *out, *err;
    size_t on, en;
    int rc = mc_run(args, "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    out = mc_slurp("obj/maskcli_stdout.txt", &on);
    err = mc_slurp("obj/maskcli_stderr.txt", &en);
    MC_CHECK(rc == 1, "%s: exit %d, expected 1", what, rc);
    MC_CHECK(out && on == 0, "%s: stdout is not empty: '%s'", what, out ? out : "(none)");
    MC_CHECK(err && strstr(err, needle), "%s: stderr '%s' lacks '%s'", what, err ? err : "(none)", needle);
    if (not_needle) MC_CHECK(err && !strstr(err, not_needle), "%s: stderr '%s' holds '%s': something was read before the check", what, err ? err : "(none)", not_needle);
    free(out);
    free(err);
}

static void mc_refused(void)
{
    // a version 1 TSV: refused before the net (the cfg does not exist)
    mc_write_data("obj/maskcli_v1.data", "segm", "", "obj/maskcli_gt_v1.tsv");
    mc_refused_case("29 segm with a version 1 TSV", "map obj/maskcli_v1.data obj/maskcli_no_such.cfg", "map: iou_type segm needs a version 2 ground truth (tools/coco2tsv.py --segm)", "maskcli_no_such");
    // a box-only net (no weights: the refusal comes before inference)
    mc_write("obj/maskcli_box.cfg", mc_box_cfg, sizeof mc_box_cfg - 1);
    mc_refused_case("29 segm with a box-only net", "map obj/maskcli_segm.data obj/maskcli_box.cfg", "map: iou_type segm needs a network with mask heads", 0);
    // iou_type = foo
    mc_write_data("obj/maskcli_foo.data", "foo", "", "obj/maskcli_gt.tsv");
    mc_refused_case("29 iou_type = foo", "map obj/maskcli_foo.data obj/maskcli_no_such.cfg", "map: iou_type foo must be bbox or segm", "maskcli_no_such");
}

// ---------------------------------------------------------------- 30
static void mc_bbox_same(void)
{
    char *mapj, *valj, *out;
    size_t mn, vn;
    int rc, k, lines = 0;
    mc_write_data("obj/maskcli_bbox.data", "bbox", "", "obj/maskcli_gt.tsv");
    rc = mc_run("map obj/maskcli_bbox.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_bbox", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    MC_CHECK(rc == 0, "30 map iou_type = bbox on the mask net: exit %d", rc);
    mapj = mc_slurp("obj/maskcli_bbox.json", &mn);
    out = mc_slurp("obj/maskcli_stdout.txt", 0);
    for (k = 0; out && out[k]; ++k) lines += out[k] == '\n';
    MC_CHECK(mapj && mn > 0 && !strstr(mapj, "segmentation"), "30 iou_type = bbox writes a segmentation");
    {
        // the box lines are print_cocos': one per (detection, class), 12 of them, with a score and a box and no mask
        int objs = 0;
        const char *q;
        for (q = mapj; q && (q = strstr(q, "{\"image_id\"")) != 0; ++q) ++objs;
        MC_CHECK(objs == MC_NDET, "30 iou_type = bbox writes %d lines, expected %d", objs, MC_NDET);
    }
    MC_CHECK(lines == 12, "30 map iou_type = bbox prints %d lines", lines);
    free(out);
    // no key: the same
    mc_write_data("obj/maskcli_nokey.data", 0, "", "obj/maskcli_gt.tsv");
    rc = mc_run("map obj/maskcli_nokey.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_nokey", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    {
        char *nk = mc_slurp("obj/maskcli_nokey.json", &vn);
        MC_CHECK(rc == 0 && nk && mapj && vn == mn && memcmp(nk, mapj, mn) == 0, "30 no iou_type key: exit %d, the JSON differs from iou_type = bbox", rc);
        free(nk);
    }
    // valid writes the same bytes
    rc = mc_run("valid obj/maskcli_bbox.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_valid", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    valj = mc_slurp("obj/maskcli_valid.json", &vn);
    MC_CHECK(rc == 0 && valj && mapj && vn == mn && memcmp(valj, mapj, mn) == 0, "30 valid: exit %d, the JSON differs from map's (%zu and %zu bytes)", rc, vn, mn);
    free(valj);
    free(mapj);
}

// ---------------------------------------------------------------- 31
static void mc_gpu(void)
{
#ifdef GPU
    char *cpu, *gpu;
    size_t cn, gn;
    int rc1, rc2;
    rc1 = mc_run("map obj/maskcli_segm.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_cpu", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    rc2 = mc_run_flags("map obj/maskcli_segm.data obj/maskcli.cfg obj/maskcli.weights -out maskcli_gpu", "", "obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt");
    cpu = mc_slurp("obj/maskcli_cpu.json", &cn);
    gpu = mc_slurp("obj/maskcli_gpu.json", &gn);
    MC_CHECK(rc1 == 0 && rc2 == 0 && cpu && gpu && cn == gn && memcmp(cpu, gpu, cn) == 0, "31 map with and without -nogpu (exit %d, %d): the JSON differs (%zu and %zu bytes)", rc1, rc2, cn, gn);
    free(cpu);
    free(gpu);
#else
    printf("  SKIP 31: built without GPU\n");
#endif
}

int main(void)
{
    static const char *tmp[] = {"obj/maskcli_stdout.txt", "obj/maskcli_stderr.txt", "obj/maskcli_stdout2.txt", "obj/maskcli_stderr2.txt", "obj/maskcli_hand.txt", "obj/maskcli_list.txt",
                                "obj/maskcli_img_1.ppm", "obj/maskcli_img_2.ppm", "obj/maskcli_img_3.ppm", "obj/maskcli_segm.data", "obj/maskcli_cap.data", "obj/maskcli_cap0.data",
                                "obj/maskcli_cap0b.data", "obj/maskcli_v1.data", "obj/maskcli_foo.data", "obj/maskcli_bbox.data", "obj/maskcli_nokey.data", "obj/maskcli_box.cfg",
                                "obj/maskcli_gt_v1.tsv", "obj/maskcli_cap.json", "obj/maskcli_bbox.json", "obj/maskcli_nokey.json", "obj/maskcli_valid.json", "obj/maskcli.cfg",
                                "obj/maskcli.weights"};
    FILE *f = fopen(mc_bin(), "rb");
    int k;
    if (!f) {
        printf("maskcli: FAIL (%s does not exist: run make first)\n", mc_bin());
        return 1;
    }
    fclose(f);
    if (mc_make_net() != 0) return 1;
    mc_write_files();
    printf("27 map_segm\n");
    mc_map_segm();
    printf("28 cap\n");
    mc_cap();
    printf("29 refused\n");
    mc_refused();
    printf("30 bbox_same\n");
    mc_bbox_same();
    printf("31 gpu\n");
    mc_gpu();
    // obj/maskcli_gt.tsv, maskcli_gt.json and maskcli_dets.json stay: tools/check_mask_json.py reads them (spec 32); so do maskcli_cpu.json and
    // maskcli_gpu.json of a GPU build (a difference between them is looked at with diff)
    for (k = 0; k < (int)(sizeof tmp / sizeof tmp[0]); ++k) remove(tmp[k]);
    if (mc_fails) {
        printf("maskcli: FAIL (%d of %d checks)\n", mc_fails, mc_checks);
        return 1;
    }
    printf("maskcli: PASS (%d checks)\n", mc_checks);
    return 0;
}
