#ifndef BOX_H
#define BOX_H
#include "darknet.h"

typedef struct{
    float dx, dy, dw, dh;
} dbox;

float box_rmse(box a, box b);
dbox diou(box a, box b);
// Gradient of box_ciou(a, b) with respect to a.x, a.y, a.w, a.h, alpha held
// constant (as the CIoU paper and Ultralytics do). Unlike diou it does not use
// dintersect or dunion: for disjoint boxes the IoU term has no gradient and the
// centre and enclosing-box terms carry it. Finite for every input, also for
// boxes of zero width or height; at a tie of two edges one of the one-sided
// derivatives is returned.
dbox dciou(box a, box b);
box decode_box(box b, box anchor);
box encode_box(box b, box anchor);

#endif
