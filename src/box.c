#include "box.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

int nms_comparator(const void *pa, const void *pb)
{
    detection a = *(detection *)pa;
    detection b = *(detection *)pb;
    float diff = 0;
    if(b.sort_class >= 0){
        diff = a.prob[b.sort_class] - b.prob[b.sort_class];
    } else {
        diff = a.objectness - b.objectness;
    }
    if(diff < 0) return 1;
    else if(diff > 0) return -1;
    return 0;
}

void do_nms_obj(detection *dets, int total, int classes, float thresh)
{
    int i, j, k;
    k = total-1;
    for(i = 0; i <= k; ++i){
        if(dets[i].objectness == 0){
            detection swap = dets[i];
            dets[i] = dets[k];
            dets[k] = swap;
            --k;
            --i;
        }
    }
    total = k+1;

    for(i = 0; i < total; ++i){
        dets[i].sort_class = -1;
    }

    qsort(dets, total, sizeof(detection), nms_comparator);
    for(i = 0; i < total; ++i){
        if(dets[i].objectness == 0) continue;
        box a = dets[i].bbox;
        for(j = i+1; j < total; ++j){
            if(dets[j].objectness == 0) continue;
            box b = dets[j].bbox;
            if (box_iou(a, b) > thresh){
                dets[j].objectness = 0;
                for(k = 0; k < classes; ++k){
                    dets[j].prob[k] = 0;
                }
            }
        }
    }
}


void do_nms_sort(detection *dets, int total, int classes, float thresh)
{
    int i, j, k;
    k = total-1;
    for(i = 0; i <= k; ++i){
        if(dets[i].objectness == 0){
            detection swap = dets[i];
            dets[i] = dets[k];
            dets[k] = swap;
            --k;
            --i;
        }
    }
    total = k+1;

    for(k = 0; k < classes; ++k){
        for(i = 0; i < total; ++i){
            dets[i].sort_class = k;
        }
        qsort(dets, total, sizeof(detection), nms_comparator);
        for(i = 0; i < total; ++i){
            if(dets[i].prob[k] == 0) continue;
            box a = dets[i].bbox;
            for(j = i+1; j < total; ++j){
                box b = dets[j].bbox;
                if (box_iou(a, b) > thresh){
                    dets[j].prob[k] = 0;
                }
            }
        }
    }
}

box float_to_box(float *f, int stride)
{
    box b = {0};
    b.x = f[0];
    b.y = f[1*stride];
    b.w = f[2*stride];
    b.h = f[3*stride];
    return b;
}

dbox derivative(box a, box b)
{
    dbox d;
    d.dx = 0;
    d.dw = 0;
    float l1 = a.x - a.w/2;
    float l2 = b.x - b.w/2;
    if (l1 > l2){
        d.dx -= 1;
        d.dw += .5;
    }
    float r1 = a.x + a.w/2;
    float r2 = b.x + b.w/2;
    if(r1 < r2){
        d.dx += 1;
        d.dw += .5;
    }
    if (l1 > r2) {
        d.dx = -1;
        d.dw = 0;
    }
    if (r1 < l2){
        d.dx = 1;
        d.dw = 0;
    }

    d.dy = 0;
    d.dh = 0;
    float t1 = a.y - a.h/2;
    float t2 = b.y - b.h/2;
    if (t1 > t2){
        d.dy -= 1;
        d.dh += .5;
    }
    float b1 = a.y + a.h/2;
    float b2 = b.y + b.h/2;
    if(b1 < b2){
        d.dy += 1;
        d.dh += .5;
    }
    if (t1 > b2) {
        d.dy = -1;
        d.dh = 0;
    }
    if (b1 < t2){
        d.dy = 1;
        d.dh = 0;
    }
    return d;
}

float overlap(float x1, float w1, float x2, float w2)
{
    float l1 = x1 - w1/2;
    float l2 = x2 - w2/2;
    float left = l1 > l2 ? l1 : l2;
    float r1 = x1 + w1/2;
    float r2 = x2 + w2/2;
    float right = r1 < r2 ? r1 : r2;
    return right - left;
}

float box_intersection(box a, box b)
{
    float w = overlap(a.x, a.w, b.x, b.w);
    float h = overlap(a.y, a.h, b.y, b.h);
    if(w < 0 || h < 0) return 0;
    float area = w*h;
    return area;
}

float box_union(box a, box b)
{
    float i = box_intersection(a, b);
    float u = a.w*a.h + b.w*b.h - i;
    return u;
}

float box_iou(box a, box b)
{
    return box_intersection(a, b)/box_union(a, b);
}

float box_rmse(box a, box b)
{
    return sqrt(pow(a.x-b.x, 2) + 
                pow(a.y-b.y, 2) + 
                pow(a.w-b.w, 2) + 
                pow(a.h-b.h, 2));
}

dbox dintersect(box a, box b)
{
    float w = overlap(a.x, a.w, b.x, b.w);
    float h = overlap(a.y, a.h, b.y, b.h);
    dbox dover = derivative(a, b);
    dbox di;

    di.dw = dover.dw*h;
    di.dx = dover.dx*h;
    di.dh = dover.dh*w;
    di.dy = dover.dy*w;

    return di;
}

dbox dunion(box a, box b)
{
    dbox du;

    dbox di = dintersect(a, b);
    du.dw = a.h - di.dw;
    du.dh = a.w - di.dh;
    du.dx = -di.dx;
    du.dy = -di.dy;

    return du;
}


void test_dunion()
{
    box a = {0, 0, 1, 1};
    box dxa= {0+.0001, 0, 1, 1};
    box dya= {0, 0+.0001, 1, 1};
    box dwa= {0, 0, 1+.0001, 1};
    box dha= {0, 0, 1, 1+.0001};

    box b = {.5, .5, .2, .2};
    dbox di = dunion(a,b);
    printf("Union: %f %f %f %f\n", di.dx, di.dy, di.dw, di.dh);
    float inter =  box_union(a, b);
    float xinter = box_union(dxa, b);
    float yinter = box_union(dya, b);
    float winter = box_union(dwa, b);
    float hinter = box_union(dha, b);
    xinter = (xinter - inter)/(.0001);
    yinter = (yinter - inter)/(.0001);
    winter = (winter - inter)/(.0001);
    hinter = (hinter - inter)/(.0001);
    printf("Union Manual %f %f %f %f\n", xinter, yinter, winter, hinter);
}
void test_dintersect()
{
    box a = {0, 0, 1, 1};
    box dxa= {0+.0001, 0, 1, 1};
    box dya= {0, 0+.0001, 1, 1};
    box dwa= {0, 0, 1+.0001, 1};
    box dha= {0, 0, 1, 1+.0001};

    box b = {.5, .5, .2, .2};
    dbox di = dintersect(a,b);
    printf("Inter: %f %f %f %f\n", di.dx, di.dy, di.dw, di.dh);
    float inter =  box_intersection(a, b);
    float xinter = box_intersection(dxa, b);
    float yinter = box_intersection(dya, b);
    float winter = box_intersection(dwa, b);
    float hinter = box_intersection(dha, b);
    xinter = (xinter - inter)/(.0001);
    yinter = (yinter - inter)/(.0001);
    winter = (winter - inter)/(.0001);
    hinter = (hinter - inter)/(.0001);
    printf("Inter Manual %f %f %f %f\n", xinter, yinter, winter, hinter);
}

void test_box()
{
    test_dintersect();
    test_dunion();
    box a = {0, 0, 1, 1};
    box dxa= {0+.00001, 0, 1, 1};
    box dya= {0, 0+.00001, 1, 1};
    box dwa= {0, 0, 1+.00001, 1};
    box dha= {0, 0, 1, 1+.00001};

    box b = {.5, 0, .2, .2};

    float iou = box_iou(a,b);
    iou = (1-iou)*(1-iou);
    printf("%f\n", iou);
    dbox d = diou(a, b);
    printf("%f %f %f %f\n", d.dx, d.dy, d.dw, d.dh);

    float xiou = box_iou(dxa, b);
    float yiou = box_iou(dya, b);
    float wiou = box_iou(dwa, b);
    float hiou = box_iou(dha, b);
    xiou = ((1-xiou)*(1-xiou) - iou)/(.00001);
    yiou = ((1-yiou)*(1-yiou) - iou)/(.00001);
    wiou = ((1-wiou)*(1-wiou) - iou)/(.00001);
    hiou = ((1-hiou)*(1-hiou) - iou)/(.00001);
    printf("manual %f %f %f %f\n", xiou, yiou, wiou, hiou);
}

dbox diou(box a, box b)
{
    float u = box_union(a,b);
    float i = box_intersection(a,b);
    dbox di = dintersect(a,b);
    dbox du = dunion(a,b);
    dbox dd = {0,0,0,0};

    if(i <= 0 || 1) {
        dd.dx = b.x - a.x;
        dd.dy = b.y - a.y;
        dd.dw = b.w - a.w;
        dd.dh = b.h - a.h;
        return dd;
    }

    dd.dx = 2*pow((1-(i/u)),1)*(di.dx*u - du.dx*i)/(u*u);
    dd.dy = 2*pow((1-(i/u)),1)*(di.dy*u - du.dy*i)/(u*u);
    dd.dw = 2*pow((1-(i/u)),1)*(di.dw*u - du.dw*i)/(u*u);
    dd.dh = 2*pow((1-(i/u)),1)*(di.dh*u - du.dh*i)/(u*u);
    return dd;
}


// CIoU = IoU - rho^2/c^2 - alpha v. l = x - w/2, r = x + w/2 (y, h alike).
//   I     iw*ih when both overlaps are positive, else 0
//   IoU   I/(U + eps), U = area a + area b - I
//   c^2   squared diagonal of the box enclosing both, + eps
//   rho^2 squared distance of the centres
//   v     4/pi^2 (atan2(wb, hb) - atan2(wa, ha))^2
//   alpha v/(1 - IoU + v + eps)
// Computed in double; g, when given, receives the gradient with respect to a's
// x, y, w, h with alpha frozen. A min or max of two edges follows a when a is
// strictly the smaller (larger), so at a tie the derivative is the one of b's edge.
#define CIOU_EPS 1e-9
#define CIOU_PI 3.14159265358979323846

static double ciou_core(box a, box b, dbox *g)
{
    double al = (double)a.x - (double)a.w/2, ar = (double)a.x + (double)a.w/2;
    double at = (double)a.y - (double)a.h/2, ab = (double)a.y + (double)a.h/2;
    double bl = (double)b.x - (double)b.w/2, br = (double)b.x + (double)b.w/2;
    double bt = (double)b.y - (double)b.h/2, bb = (double)b.y + (double)b.h/2;

    // which edge of a bounds the overlap (s*) and the enclosing box (e*)
    double sr = ar < br, sl = al > bl, st = ab < bb, su = at > bt;
    double er = ar > br, el = al < bl, et = ab > bb, eu = at < bt;
    double iw = (sr ? ar : br) - (sl ? al : bl);
    double ih = (st ? ab : bb) - (su ? at : bt);
    int inside = iw > 0 && ih > 0;
    double inter = inside ? iw*ih : 0;
    double area = (double)a.w*a.h;
    double uni = area + (double)b.w*b.h - inter + CIOU_EPS;
    double iou = inter/uni;

    double cw = (er ? ar : br) - (el ? al : bl);
    double ch = (et ? ab : bb) - (eu ? at : bt);
    double c2 = cw*cw + ch*ch + CIOU_EPS;
    double rho2 = ((double)a.x - b.x)*((double)a.x - b.x) + ((double)a.y - b.y)*((double)a.y - b.y);

    double ta = atan2((double)a.w, (double)a.h), tb = atan2((double)b.w, (double)b.h);
    double v = 4/(CIOU_PI*CIOU_PI)*(tb - ta)*(tb - ta);
    double alpha = v/(1 - iou + v + CIOU_EPS);

    if(g){
        // d iw/dx = sr - sl, d iw/dw = (sr + sl)/2; d ih/dy = st - su, d ih/dh = (st + su)/2
        double di_x = inside ? (sr - sl)*ih : 0;
        double di_w = inside ? .5*(sr + sl)*ih : 0;
        double di_y = inside ? iw*(st - su) : 0;
        double di_h = inside ? iw*.5*(st + su) : 0;
        // dU = d(area a) - dI
        double du_x = -di_x, du_y = -di_y, du_w = (double)a.h - di_w, du_h = (double)a.w - di_h;
        double diou_x = (di_x*uni - inter*du_x)/(uni*uni);
        double diou_y = (di_y*uni - inter*du_y)/(uni*uni);
        double diou_w = (di_w*uni - inter*du_w)/(uni*uni);
        double diou_h = (di_h*uni - inter*du_h)/(uni*uni);

        double drho_x = 2*((double)a.x - b.x), drho_y = 2*((double)a.y - b.y);
        double dc_x = 2*cw*(er - el), dc_w = 2*cw*.5*(er + el);
        double dc_y = 2*ch*(et - eu), dc_h = 2*ch*.5*(et + eu);
        double drc_x = (drho_x*c2 - rho2*dc_x)/(c2*c2);
        double drc_y = (drho_y*c2 - rho2*dc_y)/(c2*c2);
        double drc_w = (0 - rho2*dc_w)/(c2*c2);
        double drc_h = (0 - rho2*dc_h)/(c2*c2);

        double den = (double)a.w*a.w + (double)a.h*a.h;
        double dv_w = den > 0 ? -8/(CIOU_PI*CIOU_PI)*(tb - ta)*a.h/den : 0;
        double dv_h = den > 0 ? 8/(CIOU_PI*CIOU_PI)*(tb - ta)*a.w/den : 0;

        g->dx = (float)(diou_x - drc_x);
        g->dy = (float)(diou_y - drc_y);
        g->dw = (float)(diou_w - drc_w - alpha*dv_w);
        g->dh = (float)(diou_h - drc_h - alpha*dv_h);
    }
    return iou - rho2/c2 - alpha*v;
}

float box_ciou(box a, box b)
{
    return (float)ciou_core(a, b, 0);
}

dbox dciou(box a, box b)
{
    dbox d;
    ciou_core(a, b, &d);
    return d;
}

void do_nms(box *boxes, float **probs, int total, int classes, float thresh)
{
    int i, j, k;
    for(i = 0; i < total; ++i){
        int any = 0;
        for(k = 0; k < classes; ++k) any = any || (probs[i][k] > 0);
        if(!any) {
            continue;
        }
        for(j = i+1; j < total; ++j){
            if (box_iou(boxes[i], boxes[j]) > thresh){
                for(k = 0; k < classes; ++k){
                    if (probs[i][k] < probs[j][k]) probs[i][k] = 0;
                    else probs[j][k] = 0;
                }
            }
        }
    }
}

box encode_box(box b, box anchor)
{
    box encode;
    encode.x = (b.x - anchor.x) / anchor.w;
    encode.y = (b.y - anchor.y) / anchor.h;
    encode.w = log2(b.w / anchor.w);
    encode.h = log2(b.h / anchor.h);
    return encode;
}

box decode_box(box b, box anchor)
{
    box decode;
    decode.x = b.x * anchor.w + anchor.x;
    decode.y = b.y * anchor.h + anchor.y;
    decode.w = pow(2., b.w) * anchor.w;
    decode.h = pow(2., b.h) * anchor.h;
    return decode;
}
