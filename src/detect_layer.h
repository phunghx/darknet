#ifndef DETECT_LAYER_H
#define DETECT_LAYER_H

#include "darknet.h"
#include "layer.h"
#include "network.h"

// [detect]: an anchor-free head. One layer per pyramid level; its input is
// (4 + classes) planes of h x w, the raw values tx, ty, tw, th, c_1 .. c_C of
// every cell (see detect_layer.c for the contract). Every field the detector
// programs read (max_boxes, jitter, random, classes, truths) is set here.
layer make_detect_layer(int batch, int w, int h, int classes, int max_boxes);
void forward_detect_layer(const layer l, network net);
void backward_detect_layer(const layer l, network net);
void resize_detect_layer(layer *l, int w, int h);

// the cells of batch item 0 whose largest class score is above thresh
int detect_num_detections(layer l, float thresh);
// fills them in row-major order; returns how many
int get_detect_detections(layer l, int w, int h, int netw, int neth, float thresh, int *map, int relative, detection *dets);

#ifdef GPU
void forward_detect_layer_gpu(const layer l, network net);
void backward_detect_layer_gpu(const layer l, network net);
#endif

#endif
