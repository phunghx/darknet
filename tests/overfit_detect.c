// End-to-end test of the [detect] head: a small conv net (tests/overfit_detect.cfg,
// 32 x 32 x 3, 8 x 8 grid, 2 classes, max=4) memorises one synthetic image with two
// class-coded rectangles. After at most 500 train_network steps
//   - the mean of the last 10 losses is at most 0.25 of the first loss, and
//   - get_network_boxes (thresh .3) and do_nms_sort (.45) leave, for each rectangle, a
//     detection of its class whose IoU with the rectangle is at least .5.
// The CPU net runs first; in a GPU build the same on the GPU.
#include "darknet.h"
#include "convolutional_layer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define OD_STEPS 500
#define OD_RATIO 0.25f
#define OD_IOU 0.5f

// the rectangles, in pixels of the 32 x 32 image: x0, y0, x1, y1, class
static const int od_rect[2][5] = {{4, 8, 16, 20, 0}, {18, 4, 30, 14, 1}};

static void od_image(float *im)
{
    int c, x, y, r;
    for (c = 0; c < 3; ++c) {
        for (y = 0; y < 32; ++y) {
            for (x = 0; x < 32; ++x) im[(c * 32 + y) * 32 + x] = 0.35f + 0.05f * (float)((x * 7 + y * 13 + c * 5) % 5) / 4.0f;
        }
    }
    for (r = 0; r < 2; ++r) {
        for (y = od_rect[r][1]; y < od_rect[r][3]; ++y) {
            for (x = od_rect[r][0]; x < od_rect[r][2]; ++x) {
                im[(0 * 32 + y) * 32 + x] = od_rect[r][4] == 0 ? 0.95f : 0.1f;   // class 0: red
                im[(1 * 32 + y) * 32 + x] = od_rect[r][4] == 1 ? 0.95f : 0.1f;   // class 1: green
                im[(2 * 32 + y) * 32 + x] = 0.1f;
            }
        }
    }
}

static box od_box(int r)
{
    box b;
    b.x = (od_rect[r][0] + od_rect[r][2]) / 64.0f;
    b.y = (od_rect[r][1] + od_rect[r][3]) / 64.0f;
    b.w = (od_rect[r][2] - od_rect[r][0]) / 32.0f;
    b.h = (od_rect[r][3] - od_rect[r][1]) / 32.0f;
    return b;
}

// one training run; returns 0 on success
static int od_run(int gpu)
{
    const char *tag = gpu < 0 ? "cpu" : "gpu";
    network *net;
    data d = {0};
    int i, r, k, n = 0, fail = 0, found[2] = {0, 0};
    float first = 0, last = 0, ratio, best_iou[2] = {0, 0};
    detection *dets;
    gpu_index = gpu;
    srand(1234);
    net = load_network("tests/overfit_detect.cfg", 0, 0);
    // The head starts small: with the weights of the last convolution at their default scale the raw
    // values (and so the first boxes) are far from one cell, a ground truth can have no candidate
    // with CIoU > 0, and then it has no positive and the class loss alone drives every score to 0
    // (seen on about 1 seed in 5 at the default scale). A tenth of the scale keeps the first boxes
    // near one cell: all 100 seeds 1..100 of this net passed on the Mac CPU.
    {
        layer *head = &net->layers[net->n - 2];
        int q;
        for (q = 0; q < head->nweights; ++q) head->weights[q] *= 0.1f;
#ifdef GPU
        if (gpu >= 0) push_convolutional_layer(*head);
#endif
    }
    d.X = make_matrix(1, net->inputs);
    d.y = make_matrix(1, net->truths);
    od_image(d.X.vals[0]);
    for (r = 0; r < 2; ++r) {
        box b = od_box(r);
        d.y.vals[0][5 * r + 0] = b.x;
        d.y.vals[0][5 * r + 1] = b.y;
        d.y.vals[0][5 * r + 2] = b.w;
        d.y.vals[0][5 * r + 3] = b.h;
        d.y.vals[0][5 * r + 4] = (float)od_rect[r][4];
    }
    for (i = 0; i < OD_STEPS; ++i) {
        float loss = train_network(net, d);
        if (i == 0) first = loss;
        if (i >= OD_STEPS - 10) last += loss / 10;
        if (i % 50 == 0) printf("  %s step %3d loss %f\n", tag, i, loss);
    }
    ratio = last / first;
    printf("%s: first %f last10avg %f ratio %f (bound %.2f)\n", tag, first, last, ratio, OD_RATIO);
    if (!(ratio <= OD_RATIO)) {
        printf("FAIL: the mean of the last 10 losses is %.3f of the first, the bound is %.2f\n", ratio, OD_RATIO);
        fail = 1;
    }
    network_predict(net, d.X.vals[0]);
    dets = get_network_boxes(net, 32, 32, 0.3f, 0.5f, 0, 1, &n);
    do_nms_sort(dets, n, 2, 0.45f);
    for (r = 0; r < 2; ++r) {
        box g = od_box(r);
        for (k = 0; k < n; ++k) {
            float iou;
            if (!(dets[k].prob[od_rect[r][4]] > 0)) continue;
            iou = box_iou(dets[k].bbox, g);
            if (iou > best_iou[r]) best_iou[r] = iou;
            if (iou >= OD_IOU) found[r] = 1;
        }
        printf("%s: rectangle %d (class %d): best IoU %.3f among %d detections after nms\n", tag, r, od_rect[r][4], best_iou[r], n);
        if (!found[r]) {
            printf("FAIL: no detection of class %d with IoU >= %.2f for rectangle %d\n", od_rect[r][4], OD_IOU, r);
            fail = 1;
        }
    }
    free_detections(dets, n);
    free_matrix(d.X);
    free_matrix(d.y);
    free_network(net);
    return fail;
}

int main(void)
{
    int fail = od_run(-1);
#ifdef GPU
    fail |= od_run(0);
#endif
    if (fail) return 1;
    printf("PASS\n");
    return 0;
}
