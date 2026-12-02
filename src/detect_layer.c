#include "detect_layer.h"
#include "activations.h"
#include "blas.h"
#include "box.h"
#include "cuda.h"
#include "proto_layer.h"
#include "utils.h"
#include "yolo_layer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// [detect]: an anchor-free head with task-aligned assignment.
//
// Per image the input holds (4 + classes) planes of h x w: 0 tx, 1 ty, 2 tw, 3 th,
// 4 + k the class k, cell (i, j) of plane p at b*outputs + p*w*h + j*w + i. The output
// has the sigmoid on planes 0, 1 and 4.. and the raw tw, th. A cell (i, j) predicts the
// box (relative to the net input)
//   x = (i + 2 sigmoid(tx) - .5)/w     w = exp(clamp(tw, -tmax, tmax))/w
//   y = (j + 2 sigmoid(ty) - .5)/h     h = exp(clamp(th, -tmax, tmax))/h
// (a raw 0 is a box of one cell) and the score sigmoid(c_k) for class k.
//
// Loss, per image, with the ground truths read from net.truth (rows of x, y, w, h, class
// relative to the net input; x == 0 ends the list; a row outside 0 < w, h <= 1, 0 <= x, y <= 1,
// 0 <= class < classes is skipped):
//  - a ground truth is eligible when min_side <= max(w*net.w, h*net.h) < max_side
//  - its candidates are the cells whose centre is strictly inside it, else the cell of its centre
//  - metric m = s^alpha u^beta, s the score of its class at the cell, u = max(CIoU, 0) of the
//    decoded box and the ground truth; the topk largest m > 0 are positives
//  - a cell that several ground truths kept stays with the one of the largest u (the lower
//    index at a tie); per ground truth t = m / max(m of its cells) * max(u of its cells)
//  - T = sum of t over the image, norm = max(T, 1)
//  - loss = (box_gain sum t (1 - CIoU) + cls_gain sum BCE(p, y)) / norm, y = t for the ground
//    truth's class at a positive cell and 0 elsewhere, p clamped to [1e-7, 1 - 1e-7]
//  - l.delta = minus the gradient with respect to the raw values, assignment, t, T and alpha of
//    the CIoU held fixed; the delta of one image is never divided by the batch (darknet's update
//    sums over the batch)
// *l.cost is the sum of the losses of the images. l.loss_parts accumulates its parts over the training forwards (see detect_layer.h);
// box + cls + mask of an image is exactly what detect_image returns, so *l.cost and every delta are what they were without the parts.
//
// With mask=NM the input has NM more planes after the classes, raw coefficients (never activated). The mask
// loss of the positives (cell, ground-truth row, t > 0) of the image is added to its loss and its delta is
// added to the coefficient planes and to the delta of the [proto] layer: see proto_layer.h.
//
// Known limit (task-aligned assignment as specified, M2a review): a ground truth whose candidate
// cells all decode to a box with CIoU <= 0 has no positive. No box delta then pulls any box toward
// it, and the class loss alone drives the scores of its class to 0 (a stuck state that the loss
// ratio does not show: the loss falls while nothing is detected). A head that starts from random
// weights collapsed this way on about 1 seed in 5 in tests/overfit_detect.c. Start a head with a
// small last convolution (weights x0.1) so that its raw values are near 0, a box of one cell, and
// look at the detections as well as the loss. tmax is meant to be small (default 6): exp(tmax)
// overflows a float above about 88, and a box that big has no usable CIoU.

layer make_detect_layer(int batch, int w, int h, int classes, int max_boxes)
{
    return make_detect_layer_ext(batch, w, h, classes, max_boxes, 0);
}

layer make_detect_layer_ext(int batch, int w, int h, int classes, int max_boxes, int nm)
{
    layer l = {0};
    l.type = DETECT;

    l.batch = batch;
    l.h = h;
    l.w = w;
    l.c = 4 + classes + nm;
    l.out_w = l.w;
    l.out_h = l.h;
    l.out_c = l.c;
    l.classes = classes;
    l.max_boxes = max_boxes;
    l.jitter = .2;
    l.random = 0;
    l.topk = 10;
    l.tal_alpha = .5;
    l.tal_beta = 6;
    l.box_gain = 7.5;
    l.cls_gain = .5;
    l.tmax = 6;
    l.min_side = 0;
    l.max_side = 1e9;
    l.mask_n = nm;
    l.mask_gain = 2.5;
    l.coords = nm ? 4 + nm : 0;   // make_network_boxes gives every detection coords - 4 floats of mask
    l.cost = calloc(1, sizeof(float));
    l.loss_parts = calloc(DETECT_PARTS, sizeof(double));
    l.outputs = l.c*l.w*l.h;
    l.inputs = l.outputs;
    l.truths = 5*max_boxes;
    l.truth_stride = l.truths;   // a layer built outside the parser reads its own row; layout_truth sets the block layout
    l.delta = calloc(batch*l.outputs, sizeof(float));
    l.output = calloc(batch*l.outputs, sizeof(float));

    l.forward = forward_detect_layer;
    l.backward = backward_detect_layer;
#ifdef GPU
    l.forward_gpu = forward_detect_layer_gpu;
    l.backward_gpu = backward_detect_layer_gpu;
    l.output_gpu = cuda_make_array(l.output, batch*l.outputs);
    l.delta_gpu = cuda_make_array(l.delta, batch*l.outputs);
#endif

    fprintf(stderr, "detect\n");
    return l;
}

void resize_detect_layer(layer *l, int w, int h)
{
    l->w = w;
    l->h = h;
    l->out_w = w;
    l->out_h = h;

    l->outputs = l->c*w*h;
    l->inputs = l->outputs;

    l->output = realloc(l->output, l->batch*l->outputs*sizeof(float));
    l->delta = realloc(l->delta, l->batch*l->outputs*sizeof(float));

#ifdef GPU
    cuda_free(l->delta_gpu);
    cuda_free(l->output_gpu);

    l->delta_gpu =     cuda_make_array(l->delta, l->batch*l->outputs);
    l->output_gpu =    cuda_make_array(l->output, l->batch*l->outputs);
#endif
}

// The box of cell (i, j) from the planes of one image (out points at its plane 0).
static box detect_box(const float *out, int i, int j, int w, int h, float tmax)
{
    int hw = w*h, loc = j*w + i;
    float tw = out[2*hw + loc], th = out[3*hw + loc];
    box b;
    if(tw < -tmax) tw = -tmax;
    if(tw > tmax) tw = tmax;
    if(th < -tmax) th = -tmax;
    if(th > tmax) th = tmax;
    b.x = (i + 2*out[loc] - .5f) / w;
    b.y = (j + 2*out[hw + loc] - .5f) / h;
    b.w = exp(tw) / w;
    b.h = exp(th) / h;
    return b;
}

typedef struct {
    box b;
    int cls;
    int row;   // its row in the truth block (the plane of a mask loss holds row + 1)
} detect_gt;

typedef struct {
    int cell;
    double m, u;
    float ciou;
} detect_cand;

// larger metric first, the lower cell first at a tie
static int detect_cand_cmp(const void *pa, const void *pb)
{
    const detect_cand *a = pa, *b = pb;
    if(a->m > b->m) return -1;
    if(a->m < b->m) return 1;
    return a->cell - b->cell;
}

// Loss and delta of image b; returns its loss.
static double detect_image(const layer l, network net, int b)
{
    int W = l.w, H = l.h, hw = W*H, C = l.classes;
    float *out = l.output + b*l.outputs;
    float *delta = l.delta + b*l.outputs;
    const float *truth = net.truth + b*l.truth_stride + l.truth_offset;
    detect_gt *gts = calloc(l.max_boxes, sizeof(detect_gt));
    int ngt = 0, t, g, i, j, q, k;

    // the ground truths of the image that this level trains
    for(t = 0; t < l.max_boxes; ++t){
        const float *row = truth + t*5;
        float x = row[0], y = row[1], w = row[2], h = row[3], cls = row[4];
        float side;
        if(!x) break;
        if(!(w > 0 && w <= 1 && h > 0 && h <= 1 && x >= 0 && x <= 1 && y >= 0 && y <= 1 && cls >= 0 && cls < C)) continue;
        side = w*net.w > h*net.h ? w*net.w : h*net.h;
        if(!(side >= l.min_side && side < l.max_side)) continue;
        gts[ngt].b.x = x;
        gts[ngt].b.y = y;
        gts[ngt].b.w = w;
        gts[ngt].b.h = h;
        gts[ngt].cls = (int)cls;
        gts[ngt].row = t;
        ++ngt;
    }

    int kmax = l.topk < hw ? l.topk : hw;
    detect_cand *kept = calloc((size_t)(ngt ? ngt : 1)*kmax, sizeof(detect_cand));   // the topk of each ground truth
    int *nkept = calloc(ngt ? ngt : 1, sizeof(int));
    detect_cand *cand = calloc(hw, sizeof(detect_cand));
    int *owner = malloc(hw*sizeof(int));
    double *owner_u = calloc(hw, sizeof(double));
    double *tcell = calloc(hw, sizeof(double));
    double T = 0, box_loss = 0, cls_loss = 0;
    for(i = 0; i < hw; ++i) owner[i] = -1;

    for(g = 0; g < ngt; ++g){
        box gb = gts[g].b;
        float left = gb.x - gb.w/2, right = gb.x + gb.w/2;
        float top = gb.y - gb.h/2, bottom = gb.y + gb.h/2;
        int ncand = 0;
        int ncell = 0;
        // cells whose centre is strictly inside; the cell of the centre of the ground truth if there is none
        int *list = malloc(hw*sizeof(int));
        for(j = 0; j < H; ++j){
            float cy = (j + .5f)/H;
            if(!(cy > top && cy < bottom)) continue;
            for(i = 0; i < W; ++i){
                float cx = (i + .5f)/W;
                if(!(cx > left && cx < right)) continue;
                list[ncell++] = j*W + i;
            }
        }
        if(ncell == 0){
            int ci = (int)floor(gb.x*W), cj = (int)floor(gb.y*H);
            if(ci < 0) ci = 0;
            if(ci > W - 1) ci = W - 1;
            if(cj < 0) cj = 0;
            if(cj > H - 1) cj = H - 1;
            list[ncell++] = cj*W + ci;
        }
        for(q = 0; q < ncell; ++q){
            int cell = list[q];
            box pred = detect_box(out, cell % W, cell / W, W, H, l.tmax);
            float ciou = box_ciou(pred, gb);
            double u = ciou > 0 ? ciou : 0;
            double s = out[(4 + gts[g].cls)*hw + cell];
            double m = pow(s, l.tal_alpha) * pow(u, l.tal_beta);
            if(!(m > 0)) continue;
            cand[ncand].cell = cell;
            cand[ncand].m = m;
            cand[ncand].u = u;
            cand[ncand].ciou = ciou;
            ++ncand;
        }
        free(list);
        qsort(cand, ncand, sizeof(detect_cand), detect_cand_cmp);
        nkept[g] = ncand < kmax ? ncand : kmax;
        memcpy(kept + (size_t)g*kmax, cand, nkept[g]*sizeof(detect_cand));
    }

    // a cell kept by several ground truths stays with the largest u, the lower index at a tie
    for(g = 0; g < ngt; ++g){
        for(q = 0; q < nkept[g]; ++q){
            detect_cand *c = kept + (size_t)g*kmax + q;
            if(owner[c->cell] < 0 || c->u > owner_u[c->cell]){
                owner[c->cell] = g;
                owner_u[c->cell] = c->u;
            }
        }
    }

    // t = m / max m of the remaining positives * max u of them
    for(g = 0; g < ngt; ++g){
        double mmax = 0, umax = 0;
        for(q = 0; q < nkept[g]; ++q){
            detect_cand *c = kept + (size_t)g*kmax + q;
            if(owner[c->cell] != g) continue;
            if(c->m > mmax) mmax = c->m;
            if(c->u > umax) umax = c->u;
        }
        for(q = 0; q < nkept[g]; ++q){
            detect_cand *c = kept + (size_t)g*kmax + q;
            if(owner[c->cell] != g) continue;
            tcell[c->cell] = c->m / mmax * umax;
            T += tcell[c->cell];
        }
    }
    double norm = T > 1 ? T : 1;

    // class loss and delta over every cell and class, box loss and delta at the positives
    for(j = 0; j < hw; ++j){
        int og = owner[j];
        for(k = 0; k < C; ++k){
            double p = out[(4 + k)*hw + j];
            double y = (og >= 0 && gts[og].cls == k) ? tcell[j] : 0;
            double pc = p < 1e-7 ? 1e-7 : (p > 1 - 1e-7 ? 1 - 1e-7 : p);
            cls_loss -= y*log(pc) + (1 - y)*log(1 - pc);
            delta[(4 + k)*hw + j] = l.cls_gain / norm * (y - p);
        }
    }
    for(g = 0; g < ngt; ++g){
        for(q = 0; q < nkept[g]; ++q){
            detect_cand *c = kept + (size_t)g*kmax + q;
            int cell = c->cell, ci = cell % W, cj = cell / W;
            double w, px, py;
            box pred;
            dbox d;
            if(owner[cell] != g) continue;
            pred = detect_box(out, ci, cj, W, H, l.tmax);
            d = dciou(pred, gts[g].b);
            w = l.box_gain * tcell[cell] / norm;
            px = out[cell];
            py = out[hw + cell];
            box_loss += tcell[cell] * (1 - c->ciou);
            delta[cell] = w * d.dx * (2.f/W) * px * (1 - px);
            delta[hw + cell] = w * d.dy * (2.f/H) * py * (1 - py);
            delta[2*hw + cell] = (out[2*hw + cell] < -l.tmax || out[2*hw + cell] > l.tmax) ? 0 : w * d.dw * pred.w;
            delta[3*hw + cell] = (out[3*hw + cell] < -l.tmax || out[3*hw + cell] > l.tmax) ? 0 : w * d.dh * pred.h;
        }
    }

    double result = (l.box_gain*box_loss + l.cls_gain*cls_loss) / norm;
    // the parts of the loss: the box and class terms of `result`, the mask term below, the positives (owner and t > 0), the eligible
    // ground truths, one image
    {
        double npos = 0;
        for(i = 0; i < hw; ++i) if(owner[i] >= 0 && tcell[i] > 0) npos += 1;
        l.loss_parts[0] += l.box_gain*box_loss/norm;
        l.loss_parts[1] += l.cls_gain*cls_loss/norm;
        l.loss_parts[3] += npos;
        l.loss_parts[4] += ngt;
        l.loss_parts[5] += 1;
    }

    // the positives that train a mask: kept by the assignment, with a weight t > 0
    if(l.mask_n){
        int npos = 0;
        int *pcell = malloc(hw*sizeof(int));
        int *prow = malloc(hw*sizeof(int));
        for(i = 0; i < hw; ++i){
            if(owner[i] < 0 || !(tcell[i] > 0)) continue;
            pcell[npos] = i;
            prow[npos] = gts[owner[i]].row;
            ++npos;
        }
        double mloss = detect_mask_loss(l, net, b, npos, pcell, prow, norm);
        result += mloss;
        l.loss_parts[2] += mloss;
        free(pcell);
        free(prow);
    }

    free(gts);
    free(kept);
    free(nkept);
    free(cand);
    free(owner);
    free(owner_u);
    free(tcell);
    return result;
}

// l.output holds the activated values: zero the delta, then, when training, build the loss
static void detect_loss(const layer l, network net)
{
    int b;
    double cost = 0, t0;
    memset(l.delta, 0, l.outputs * l.batch * sizeof(float));
    if(!net.train) return;
    t0 = what_time_is_it_now();
    for(b = 0; b < l.batch; ++b){
        cost += detect_image(l, net, b);
    }
    *(l.cost) = cost;
    l.loss_parts[6] += what_time_is_it_now() - t0;
}

void network_loss_parts(const network *net, double out[DETECT_PARTS])
{
    int i, k;
    for(k = 0; k < DETECT_PARTS; ++k) out[k] = 0;
    for(i = 0; i < net->n; ++i){
        const layer *l = &net->layers[i];
        if(l->type != DETECT || !l->loss_parts) continue;
        for(k = 0; k < DETECT_PARTS; ++k) out[k] += l->loss_parts[k];
    }
}

void network_loss_parts_reset(network *net)
{
    int i, k;
    for(i = 0; i < net->n; ++i){
        layer *l = &net->layers[i];
        if(l->type != DETECT || !l->loss_parts) continue;
        for(k = 0; k < DETECT_PARTS; ++k) l->loss_parts[k] = 0;
    }
}

void forward_detect_layer(const layer l, network net)
{
    int b, hw = l.w*l.h;
    memcpy(l.output, net.input, l.outputs*l.batch*sizeof(float));
    for(b = 0; b < l.batch; ++b){
        activate_array(l.output + b*l.outputs, 2*hw, LOGISTIC);
        activate_array(l.output + b*l.outputs + 4*hw, l.classes*hw, LOGISTIC);
    }
    detect_loss(l, net);
}

void backward_detect_layer(const layer l, network net)
{
    axpy_cpu(l.batch*l.inputs, 1, l.delta, 1, net.delta, 1);
}

// the largest class score of a cell of batch item 0
static float detect_best(layer l, int loc)
{
    int hw = l.w*l.h, k;
    float best = l.output[4*hw + loc];
    for(k = 1; k < l.classes; ++k){
        float p = l.output[(4 + k)*hw + loc];
        if(p > best) best = p;
    }
    return best;
}

int detect_num_detections(layer l, float thresh)
{
    int i, count = 0;
    for(i = 0; i < l.w*l.h; ++i){
        if(detect_best(l, i) > thresh) ++count;
    }
    return count;
}

int get_detect_detections(layer l, int w, int h, int netw, int neth, float thresh, int *map, int relative, detection *dets)
{
    int i, k, hw = l.w*l.h;
    int count = 0;
    (void)map;
    for(i = 0; i < hw; ++i){
        float best = detect_best(l, i);
        if(best <= thresh) continue;
        dets[count].bbox = detect_box(l.output, i % l.w, i / l.w, l.w, l.h, l.tmax);
        dets[count].objectness = best;
        dets[count].classes = l.classes;
        if(l.mask_n && dets[count].mask){
            for(k = 0; k < l.mask_n; ++k) dets[count].mask[k] = l.output[(4 + l.classes + k)*hw + i];
        }
        for(k = 0; k < l.classes; ++k){
            float p = l.output[(4 + k)*hw + i];
            dets[count].prob[k] = (p > thresh) ? p : 0;
        }
        ++count;
    }
    correct_yolo_boxes(dets, count, w, h, netw, neth, relative);
    return count;
}

#ifdef GPU

void forward_detect_layer_gpu(const layer l, network net)
{
    int b, hw = l.w*l.h;
    copy_gpu(l.batch*l.inputs, net.input_gpu, 1, l.output_gpu, 1);
    for(b = 0; b < l.batch; ++b){
        activate_array_gpu(l.output_gpu + b*l.outputs, 2*hw, LOGISTIC);
        activate_array_gpu(l.output_gpu + b*l.outputs + 4*hw, l.classes*hw, LOGISTIC);
    }
    cuda_pull_array(l.output_gpu, l.output, l.batch*l.outputs);
    fill_gpu(l.batch*l.outputs, 0, l.delta_gpu, 1);
    detect_loss(l, net);
    if(!net.train) return;
    cuda_push_array(l.delta_gpu, l.delta, l.batch*l.outputs);
    if(l.mask_n){
        // the host delta of the [proto] layer holds the total of the heads so far: the last head leaves the whole sum
        layer proto = net.layers[l.proto_layer];
        cuda_push_array(proto.delta_gpu, proto.delta, proto.batch*proto.outputs);
    }
}

void backward_detect_layer_gpu(const layer l, network net)
{
    axpy_gpu(l.batch*l.inputs, 1, l.delta_gpu, 1, net.delta_gpu, 1);
}

#endif

