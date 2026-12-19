#include <stdio.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <assert.h>

#include "activation_layer.h"
#include "logistic_layer.h"
#include "l2norm_layer.h"
#include "layernorm_layer.h"
#include "activations.h"
#include "avgpool_layer.h"
#include "batchnorm_layer.h"
#include "blas.h"
#include "connected_layer.h"
#include "deconvolutional_layer.h"
#include "convolutional_layer.h"
#include "cost_layer.h"
#include "crnn_layer.h"
#include "crop_layer.h"
#include "detection_layer.h"
#include "dropout_layer.h"
#include "embedding_layer.h"
#include "attention_layer.h"
#include "xent_layer.h"
#include "gru_layer.h"
#include "list.h"
#include "local_layer.h"
#include "maxpool_layer.h"
#include "normalization_layer.h"
#include "option_list.h"
#include "parser.h"
#include "region_layer.h"
#include "yolo_layer.h"
#include "detect_layer.h"
#include "proto_layer.h"
#include "iseg_layer.h"
#include "reorg_layer.h"
#include "rnn_layer.h"
#include "route_layer.h"
#include "upsample_layer.h"
#include "shortcut_layer.h"
#include "softmax_layer.h"
#include "lstm_layer.h"
#include "optimizer.h"
#include "utils.h"

typedef struct{
    char *type;
    list *options;
}section;

list *read_cfg(char *filename);

LAYER_TYPE string_to_layer_type(char * type)
{

    if (strcmp(type, "[shortcut]")==0) return SHORTCUT;
    if (strcmp(type, "[crop]")==0) return CROP;
    if (strcmp(type, "[cost]")==0) return COST;
    if (strcmp(type, "[detection]")==0) return DETECTION;
    if (strcmp(type, "[region]")==0) return REGION;
    if (strcmp(type, "[yolo]")==0) return YOLO;
    if (strcmp(type, "[detect]")==0) return DETECT;
    if (strcmp(type, "[proto]")==0) return PROTO;
    if (strcmp(type, "[iseg]")==0) return ISEG;
    if (strcmp(type, "[local]")==0) return LOCAL;
    if (strcmp(type, "[conv]")==0
            || strcmp(type, "[convolutional]")==0) return CONVOLUTIONAL;
    if (strcmp(type, "[deconv]")==0
            || strcmp(type, "[deconvolutional]")==0) return DECONVOLUTIONAL;
    if (strcmp(type, "[activation]")==0) return ACTIVE;
    if (strcmp(type, "[logistic]")==0) return LOGXENT;
    if (strcmp(type, "[l2norm]")==0) return L2NORM;
    if (strcmp(type, "[net]")==0
            || strcmp(type, "[network]")==0) return NETWORK;
    if (strcmp(type, "[crnn]")==0) return CRNN;
    if (strcmp(type, "[gru]")==0) return GRU;
    if (strcmp(type, "[lstm]") == 0) return LSTM;
    if (strcmp(type, "[rnn]")==0) return RNN;
    if (strcmp(type, "[conn]")==0
            || strcmp(type, "[connected]")==0) return CONNECTED;
    if (strcmp(type, "[max]")==0
            || strcmp(type, "[maxpool]")==0) return MAXPOOL;
    if (strcmp(type, "[reorg]")==0) return REORG;
    if (strcmp(type, "[avg]")==0
            || strcmp(type, "[avgpool]")==0) return AVGPOOL;
    if (strcmp(type, "[dropout]")==0) return DROPOUT;
    if (strcmp(type, "[lrn]")==0
            || strcmp(type, "[normalization]")==0) return NORMALIZATION;
    if (strcmp(type, "[batchnorm]")==0) return BATCHNORM;
    if (strcmp(type, "[layernorm]")==0) return LAYERNORM;
    if (strcmp(type, "[soft]")==0
            || strcmp(type, "[softmax]")==0) return SOFTMAX;
    if (strcmp(type, "[route]")==0) return ROUTE;
    if (strcmp(type, "[upsample]")==0) return UPSAMPLE;
    if (strcmp(type, "[embedding]")==0) return EMBED;
    if (strcmp(type, "[attention]")==0) return ATTENTION;
    if (strcmp(type, "[xent]")==0) return XENT;
    return BLANK;
}

void free_section(section *s)
{
    free(s->type);
    node *n = s->options->front;
    while(n){
        kvp *pair = (kvp *)n->val;
        free(pair->key);
        free(pair);
        node *next = n->next;
        free(n);
        n = next;
    }
    free(s->options);
    free(s);
}

void parse_data(char *data, float *a, int n)
{
    int i;
    if(!data) return;
    char *curr = data;
    char *next = data;
    int done = 0;
    for(i = 0; i < n && !done; ++i){
        while(*++next !='\0' && *next != ',');
        if(*next == '\0') done = 1;
        *next = '\0';
        sscanf(curr, "%g", &a[i]);
        curr = next+1;
    }
}

typedef struct size_params{
    int batch;
    int inputs;
    int h;
    int w;
    int c;
    int index;
    int time_steps;
    network *net;
} size_params;

local_layer parse_local(list *options, size_params params)
{
    int n = option_find_int(options, "filters",1);
    int size = option_find_int(options, "size",1);
    int stride = option_find_int(options, "stride",1);
    int pad = option_find_int(options, "pad",0);
    char *activation_s = option_find_str(options, "activation", "logistic");
    ACTIVATION activation = get_activation(activation_s);

    int batch,h,w,c;
    h = params.h;
    w = params.w;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before local layer must output image.");

    local_layer layer = make_local_layer(batch,h,w,c,n,size,stride,pad,activation);

    return layer;
}

layer parse_deconvolutional(list *options, size_params params)
{
    int n = option_find_int(options, "filters",1);
    int size = option_find_int(options, "size",1);
    int stride = option_find_int(options, "stride",1);

    char *activation_s = option_find_str(options, "activation", "logistic");
    ACTIVATION activation = get_activation(activation_s);

    int batch,h,w,c;
    h = params.h;
    w = params.w;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before deconvolutional layer must output image.");
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);
    int pad = option_find_int_quiet(options, "pad",0);
    int padding = option_find_int_quiet(options, "padding",0);
    if(pad) padding = size/2;

    layer l = make_deconvolutional_layer(batch,h,w,c,n,size,stride,padding, activation, batch_normalize, params.net->adam || params.net->adamw);

    return l;
}


// One axis of a convolution must have a positive output size. The C division
// of a negative numerator truncates towards zero and would give 1.
// Largest size, stride, dilation or padding of one axis; a bound well above any
// real kernel that keeps every product in the checks below inside an int.
#define CONV_AXIS_MAX 65536

static void check_convolutional_axis(char *axis, int in, int size, int stride, int pad, int dilation)
{
    char buff[256];
    if(size < 1 || stride < 1 || dilation < 1){
        snprintf(buff, sizeof(buff), "convolutional layer: size_%s %d, stride_%s %d and dilation_%s %d must be at least 1", axis, size, axis, stride, axis, dilation);
        error(buff);
    }
    if(pad < 0){
        snprintf(buff, sizeof(buff), "convolutional layer: padding_%s %d must be at least 0 (size, stride and dilation must be at least 1)", axis, pad);
        error(buff);
    }
    if(size > CONV_AXIS_MAX || stride > CONV_AXIS_MAX || dilation > CONV_AXIS_MAX || pad > CONV_AXIS_MAX){
        snprintf(buff, sizeof(buff), "convolutional layer: size_%s %d, stride_%s %d, dilation_%s %d or padding_%s %d is too large (limit %d)", axis, size, axis, stride, axis, dilation, axis, pad, CONV_AXIS_MAX);
        error(buff);
    }
    // long long: with the keys bounded above this cannot overflow, and an int
    // product such as dilation*(size-1) could wrap negative and pass.
    if((long long)in + 2LL*pad - (long long)dilation*(size - 1) - 1 < 0){
        snprintf(buff, sizeof(buff), "convolutional layer: non-positive output size along %s (input %d, size %d, dilation %d, padding %d)", axis, in, size, dilation, pad);
        error(buff);
    }
}

convolutional_layer parse_convolutional(list *options, size_params params)
{
    int n = option_find_int(options, "filters",1);
    int size = option_find_int(options, "size",1);
    int stride = option_find_int(options, "stride",1);
    int pad = option_find_int_quiet(options, "pad",0);
    int padding = option_find_int_quiet(options, "padding",0);
    int groups = option_find_int_quiet(options, "groups", 1);
    int dilation = option_find_int_quiet(options, "dilation", 1);
    // A per-axis key beats the square one. pad=1 pads each axis by
    // dilation*(size/2), which is size/2 when dilation is 1, unless
    // padding_h or padding_w is given.
    int size_h = option_find_int_quiet(options, "size_h", size);
    int size_w = option_find_int_quiet(options, "size_w", size);
    int stride_h = option_find_int_quiet(options, "stride_h", stride);
    int stride_w = option_find_int_quiet(options, "stride_w", stride);
    int dilation_h = option_find_int_quiet(options, "dilation_h", dilation);
    int dilation_w = option_find_int_quiet(options, "dilation_w", dilation);
    int pad_h = pad ? dilation_h*(size_h/2) : padding;
    int pad_w = pad ? dilation_w*(size_w/2) : padding;
    pad_h = option_find_int_quiet(options, "padding_h", pad_h);
    pad_w = option_find_int_quiet(options, "padding_w", pad_w);

    char *activation_s = option_find_str(options, "activation", "logistic");
    ACTIVATION activation = get_activation(activation_s);

    int batch,h,w,c;
    h = params.h;
    w = params.w;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before convolutional layer must output image.");
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);
    int binary = option_find_int_quiet(options, "binary", 0);
    int xnor = option_find_int_quiet(options, "xnor", 0);

    check_convolutional_axis("h", h, size_h, stride_h, pad_h, dilation_h);
    check_convolutional_axis("w", w, size_w, stride_w, pad_w, dilation_w);
    if((binary || xnor) && (size_h != size_w || stride_h != stride_w || dilation_h != 1 || dilation_w != 1)){
        error("binary and xnor need a square kernel, equal strides and no dilation");
    }

    // init_scale (M2d2 spec D6): the random weights of this layer times a finite positive number, after the draw (the RNG sequence of the
    // layers behind it does not change). Absent: nothing happens, bit for bit.
    char *init_scale_s = option_find(options, "init_scale");
    double init_scale = 1;
    if(init_scale_s){
        char *end = 0;
        int bad = init_scale_s[0] == 0 || strspn(init_scale_s, "0123456789.eE+-") != strlen(init_scale_s);   // no inf, nan, hex
        errno = 0;
        init_scale = bad ? 0 : strtod(init_scale_s, &end);
        // -Ofast lets the compiler assume that strtod's result is finite and fold a test on the value or on its bits: the text is
        // screened above and an overflow shows in errno
        if(bad || end == init_scale_s || *end || errno == ERANGE || !(init_scale > 0)) error("[convolutional]: init_scale must be positive");
    }

    // init_bias (M2d2 amendment after the smoke runs): every bias of this layer starts at this finite number, e.g. the log odds of the
    // class prior of the class-out convolution (YOLOv8's cls bias): without it every class starts at p = 0.5 and the first hundreds of
    // steps only undo that. Absent: nothing happens, bit for bit.
    char *init_bias_s = option_find(options, "init_bias");
    double init_bias = 0;
    if(init_bias_s){
        char *end = 0;
        int bad = init_bias_s[0] == 0 || strspn(init_bias_s, "0123456789.eE+-") != strlen(init_bias_s);   // no inf, nan, hex
        errno = 0;
        init_bias = bad ? 0 : strtod(init_bias_s, &end);
        // the same screening as init_scale: -Ofast may fold a finiteness test on the value
        if(bad || end == init_bias_s || *end || errno == ERANGE) error("[convolutional]: init_bias must be a finite number");
    }

    convolutional_layer layer = make_convolutional_layer_ext(batch,h,w,c,n,groups,size_h,size_w,stride_h,stride_w,pad_h,pad_w,dilation_h,dilation_w,activation, batch_normalize, binary, xnor, params.net->adam || params.net->adamw);
    layer.flipped = option_find_int_quiet(options, "flipped", 0);
    layer.dot = option_find_float_quiet(options, "dot", 0);
    if(init_bias_s){
        int i;
        for(i = 0; i < layer.n; ++i) layer.biases[i] = (float)init_bias;
#ifdef GPU
        if(gpu_index >= 0) cuda_push_array(layer.biases_gpu, layer.biases, layer.n);
#endif
    }
    if(init_scale_s){
        int i;
        for(i = 0; i < layer.nweights; ++i) layer.weights[i] *= (float)init_scale;
#ifdef GPU
        // make_convolutional_layer_ext pushed the unscaled weights: push them again, before the first forward
        if(gpu_index >= 0) cuda_push_array(layer.weights_gpu, layer.weights, layer.nweights);
#endif
    }

    return layer;
}

layer parse_crnn(list *options, size_params params)
{
    int output_filters = option_find_int(options, "output_filters",1);
    int hidden_filters = option_find_int(options, "hidden_filters",1);
    char *activation_s = option_find_str(options, "activation", "logistic");
    ACTIVATION activation = get_activation(activation_s);
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);

    layer l = make_crnn_layer(params.batch, params.w, params.h, params.c, hidden_filters, output_filters, params.time_steps, activation, batch_normalize);

    l.shortcut = option_find_int_quiet(options, "shortcut", 0);

    return l;
}

layer parse_rnn(list *options, size_params params)
{
    int output = option_find_int(options, "output",1);
    char *activation_s = option_find_str(options, "activation", "logistic");
    ACTIVATION activation = get_activation(activation_s);
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);

    layer l = make_rnn_layer(params.batch, params.inputs, output, params.time_steps, activation, batch_normalize, params.net->adam || params.net->adamw);

    l.shortcut = option_find_int_quiet(options, "shortcut", 0);

    return l;
}

layer parse_gru(list *options, size_params params)
{
    int output = option_find_int(options, "output",1);
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);

    layer l = make_gru_layer(params.batch, params.inputs, output, params.time_steps, batch_normalize, params.net->adam || params.net->adamw);
    l.tanh = option_find_int_quiet(options, "tanh", 0);

    return l;
}

layer parse_lstm(list *options, size_params params)
{
    int output = option_find_int(options, "output", 1);
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);

    layer l = make_lstm_layer(params.batch, params.inputs, output, params.time_steps, batch_normalize, params.net->adam || params.net->adamw);

    return l;
}

layer parse_connected(list *options, size_params params)
{
    int output = option_find_int(options, "output",1);
    char *activation_s = option_find_str(options, "activation", "logistic");
    ACTIVATION activation = get_activation(activation_s);
    int batch_normalize = option_find_int_quiet(options, "batch_normalize", 0);

    layer l = make_connected_layer(params.batch, params.inputs, output, activation, batch_normalize, params.net->adam || params.net->adamw);
    return l;
}

// A strict integer (spec M3a): the whole string must be an optionally signed run
// of decimal digits that fits in an int. "2.5", "nan", "inf", "" and "12x" are
// not integers, and neither is a value outside the int range.
static int strict_int(char *s, int *out)
{
    if(!s) return 0;
    char *end = s;
    errno = 0;
    long v = strtol(s, &end, 10);
    if(end == s || *end != '\0') return 0;
    if(errno || v < INT_MIN || v > INT_MAX) return 0;
    *out = (int)v;
    return 1;
}

// A required positive integer key (spec M3a D4): present, all digits, > 0.
// "<type>: <key> must be a positive integer" otherwise.
static int option_find_pos_int(list *options, char *key, char *type)
{
    char buff[256];
    char *s = option_find(options, key);
    int v = 0;
    if(!strict_int(s, &v) || v < 1){
        snprintf(buff, sizeof buff, "%s: %s must be a positive integer", type, key);
        error(buff);
    }
    return v;
}

// [embedding]: embed, vocab and seq are required positive integers (D4); seq must
// equal the net input row (the [net] inputs key, which the [net] section sized);
// ignore defaults to -1.
layer parse_embedding(list *options, size_params params)
{
    int embed = option_find_pos_int(options, "embed", "[embedding]");
    int vocab = option_find_pos_int(options, "vocab", "[embedding]");
    int seq = option_find_pos_int(options, "seq", "[embedding]");
    int ignore = option_find_int_quiet(options, "ignore", -1);
    char buff[256];
    if(seq != params.inputs){
        snprintf(buff, sizeof buff, "[embedding]: seq %d does not match the net input row %d", seq, params.inputs);
        error(buff);
    }
    return make_embedding_layer(params.batch, seq, vocab, embed, ignore, params.net->adam || params.net->adamw);
}

// [attention]: the input must be a sequence row (h = 1, D5); head is a required
// positive integer dividing the embed; causal defaults 1, rope 1, cache 0; from=
// names an EARLIER layer whose out_c is the embed (cross-attention, D9); cache=1
// with from= is refused (D7); rope needs an even head dimension (D8).
layer parse_attention(list *options, size_params params, network *net)
{
    char buff[256];
    if(params.h != 1) error("[attention]: the input must be a sequence row (h = 1)");
    int embed = params.c;
    int seq = params.w;
    int heads = option_find_pos_int(options, "head", "[attention]");
    if(embed % heads){
        snprintf(buff, sizeof buff, "[attention]: head %d does not divide embed %d", heads, embed);
        error(buff);
    }
    int causal = option_find_int_quiet(options, "causal", 1);
    int rope = option_find_int_quiet(options, "rope", 1);
    int cache = option_find_int_quiet(options, "cache", 0);
    int from = -1;
    char *f = option_find(options, "from");
    if(f){
        int index = 0;
        if(!strict_int(f, &index)) error("[attention]: from must be an integer");
        if(index < 0) index = params.index + index;
        if(index < 0 || index >= net->n){
            snprintf(buff, sizeof buff, "[attention]: from=%d names a layer that does not exist", index);
            error(buff);
        }
        if(index >= params.index){
            snprintf(buff, sizeof buff, "[attention]: from=%d names a later layer", index);
            error(buff);
        }
        if(net->layers[index].out_c != embed){
            snprintf(buff, sizeof buff, "[attention]: from=%d output channels %d do not match embed %d", index, net->layers[index].out_c, embed);
            error(buff);
        }
        from = index;
    }
    if(cache && from >= 0) error("[attention]: cache with from= is not supported");
    if(rope && (embed/heads) % 2){
        snprintf(buff, sizeof buff, "[attention]: rope=1 needs an even head dimension (embed %d head %d)", embed, heads);
        error(buff);
    }
    return make_attention_layer(params.batch, embed, heads, seq, causal, rope, cache, from, params.net->adam || params.net->adamw);
}

// [xent]: the input row is (B, V, S) -- vocab = the input's channels, seq = the
// input's width, h must be 1 (D5). make_xent_layer sets l.truths = seq and owns
// its output buffers (D3); the ignore target index defaults to -1.
layer parse_xent(list *options, size_params params)
{
    if(params.h != 1) error("[xent]: the input must be a sequence row (h = 1)");
    int ignore = option_find_int_quiet(options, "ignore", -1);
    return make_xent_layer(params.batch, params.c, params.w, ignore);
}

layer parse_softmax(list *options, size_params params)
{
    int groups = option_find_int_quiet(options, "groups",1);
    layer l = make_softmax_layer(params.batch, params.inputs, groups);
    l.temperature = option_find_float_quiet(options, "temperature", 1);
    char *tree_file = option_find_str(options, "tree", 0);
    if (tree_file) l.softmax_tree = read_tree(tree_file);
    l.w = params.w;
    l.h = params.h;
    l.c = params.c;
    l.spatial = option_find_float_quiet(options, "spatial", 0);
    l.noloss =  option_find_int_quiet(options, "noloss", 0);
    return l;
}

int *parse_yolo_mask(char *a, int *num)
{
    int *mask = 0;
    if(a){
        int len = strlen(a);
        int n = 1;
        int i;
        for(i = 0; i < len; ++i){
            if (a[i] == ',') ++n;
        }
        mask = calloc(n, sizeof(int));
        for(i = 0; i < n; ++i){
            int val = atoi(a);
            mask[i] = val;
            a = strchr(a, ',')+1;
        }
        *num = n;
    }
    return mask;
}

layer parse_yolo(list *options, size_params params)
{
    int classes = option_find_int(options, "classes", 20);
    int total = option_find_int(options, "num", 1);
    int num = total;

    char *a = option_find_str(options, "mask", 0);
    int *mask = parse_yolo_mask(a, &num);
    layer l = make_yolo_layer(params.batch, params.w, params.h, num, total, mask, classes);
    assert(l.outputs == params.inputs);

    l.max_boxes = option_find_int_quiet(options, "max",90);
    l.jitter = option_find_float(options, "jitter", .2);

    l.ignore_thresh = option_find_float(options, "ignore_thresh", .5);
    l.truth_thresh = option_find_float(options, "truth_thresh", 1);
    l.random = option_find_int_quiet(options, "random", 0);

    char *map_file = option_find_str(options, "map", 0);
    if (map_file) l.map = read_map(map_file);

    a = option_find_str(options, "anchors", 0);
    if(a){
        int len = strlen(a);
        int n = 1;
        int i;
        for(i = 0; i < len; ++i){
            if (a[i] == ',') ++n;
        }
        for(i = 0; i < n; ++i){
            float bias = atof(a);
            l.biases[i] = bias;
            a = strchr(a, ',')+1;
        }
    }
    return l;
}

// [detect]: see detect_layer.c. The input must be (4 + classes) channels of the image the layer
// in front of it makes (4 + classes + mask with mask=NM); every head of a net must have the same classes
// and the same mask and proto (make_network_boxes sizes the probabilities and the masks of all
// detections by the last layer).
layer parse_detect(list *options, size_params params)
{
    int classes = option_find_int(options, "classes", 80);
    int max = option_find_int_quiet(options, "max", 90);
    int topk = option_find_int_quiet(options, "topk", 10);
    float tal_alpha = option_find_float_quiet(options, "tal_alpha", .5);
    float tal_beta = option_find_float_quiet(options, "tal_beta", 6);
    float box_gain = option_find_float_quiet(options, "box_gain", 7.5);
    float cls_gain = option_find_float_quiet(options, "cls_gain", .5);
    float tmax = option_find_float_quiet(options, "tmax", 6);
    float min_side = option_find_float_quiet(options, "min_side", 0);
    float max_side = option_find_float_quiet(options, "max_side", 1e9);
    int mask = option_find_int_quiet(options, "mask", 0);
    char *proto_key = option_find(options, "proto");
    char *gain_key = option_find(options, "mask_gain");
    float mask_gain = option_find_float_quiet(options, "mask_gain", 2.5);
    long proto_raw = 0;   // the layer number as written
    int proto;
    int i;
    if(proto_key){
        char *end = 0;
        proto_raw = strtol(proto_key, &end, 10);
        if(end == proto_key || *end || proto_raw < -1000000 || proto_raw > 1000000) error("[detect]: proto must be a layer number");
    }
    proto = (int)proto_raw;
    if(classes <= 0) error("[detect]: classes must be positive");
    if(max <= 0) error("[detect]: max must be positive");
    if(topk <= 0) error("[detect]: topk must be positive");
    if(!(tmax > 0)) error("[detect]: tmax must be positive");
    if(!(box_gain >= 0 && cls_gain >= 0 && tal_alpha >= 0 && tal_beta >= 0)) error("[detect]: gains and tal exponents must not be negative");
    if(!(max_side > min_side)) error("[detect]: max_side must exceed min_side");
    if(mask < 0 || mask > MASK_MAX) error("[detect]: mask must be 0 to 64");
    if(mask == 0 && (proto_key || gain_key)) error("[detect]: proto and mask_gain need mask > 0");
    if(mask > 0 && !proto_key) error("[detect]: mask needs proto=<layer>");
    if(mask > 0 && !(mask_gain > 0)) error("[detect]: mask_gain must be positive");
    if(mask > 0){
        char buff[256];
        if(proto < 0) proto = params.index + proto;   // as [route]: a negative index counts back from this layer
        if(proto < 0 || proto >= params.index || params.net->layers[proto].type != PROTO){
            snprintf(buff, sizeof(buff), "[detect]: proto layer %ld is not an earlier [proto] layer", proto < 0 ? proto_raw : (long)proto);   // as written when it counts back past the first layer
            error(buff);
        }
        if(params.net->layers[proto].out_c != mask){
            snprintf(buff, sizeof(buff), "[detect]: proto layer has %d channels, mask is %d", params.net->layers[proto].out_c, mask);
            error(buff);
        }
    }
    if(!(params.h && params.w) || params.c != 4 + classes + mask || params.inputs != params.h*params.w*params.c){
        if(mask > 0) error("[detect]: input must have 4 + classes + mask channels");
        error("[detect]: input must have 4 + classes channels");
    }
    for(i = 0; i < params.index; ++i){
        layer *o = params.net->layers + i;
        if(o->type == DETECT && o->classes != classes) error("[detect]: layers disagree on classes");
        if(o->type == DETECT && (o->mask_n != mask || (mask > 0 && o->proto_layer != proto))) error("[detect]: layers disagree on mask");
    }
    layer l = make_detect_layer_ext(params.batch, params.w, params.h, classes, max, mask);
    l.proto_layer = mask > 0 ? proto : 0;
    l.mask_gain = mask_gain;
    l.jitter = option_find_float(options, "jitter", .2);
    l.random = option_find_int_quiet(options, "random", 0);
    l.topk = topk;
    l.tal_alpha = tal_alpha;
    l.tal_beta = tal_beta;
    l.box_gain = box_gain;
    l.cls_gain = cls_gain;
    l.tmax = tmax;
    l.min_side = min_side;
    l.max_side = max_side;
    return l;
}

// [proto]: see proto_layer.h. The input is the NM prototype planes of the net input / 4 (the size is checked by
// check_mask_net, once the net is known).
layer parse_proto(list *options, size_params params)
{
    (void)options;
    if(params.c < 1 || params.c > MASK_MAX) error("[proto]: channels must be 1 to 64");
    if(!(params.h && params.w) || params.inputs != params.h*params.w*params.c) error("[proto]: the input must be a picture");
    return make_proto_layer(params.batch, params.w, params.h, params.c);
}

layer parse_iseg(list *options, size_params params)
{
    int classes = option_find_int(options, "classes", 20);
    int ids = option_find_int(options, "ids", 32);
    layer l = make_iseg_layer(params.batch, params.w, params.h, classes, ids);
    assert(l.outputs == params.inputs);
    return l;
}

layer parse_region(list *options, size_params params)
{
    int coords = option_find_int(options, "coords", 4);
    int classes = option_find_int(options, "classes", 20);
    int num = option_find_int(options, "num", 1);

    layer l = make_region_layer(params.batch, params.w, params.h, num, classes, coords);
    assert(l.outputs == params.inputs);

    l.log = option_find_int_quiet(options, "log", 0);
    l.sqrt = option_find_int_quiet(options, "sqrt", 0);

    l.softmax = option_find_int(options, "softmax", 0);
    l.background = option_find_int_quiet(options, "background", 0);
    l.max_boxes = option_find_int_quiet(options, "max",30);
    l.jitter = option_find_float(options, "jitter", .2);
    l.rescore = option_find_int_quiet(options, "rescore",0);

    l.thresh = option_find_float(options, "thresh", .5);
    l.classfix = option_find_int_quiet(options, "classfix", 0);
    l.absolute = option_find_int_quiet(options, "absolute", 0);
    l.random = option_find_int_quiet(options, "random", 0);

    l.coord_scale = option_find_float(options, "coord_scale", 1);
    l.object_scale = option_find_float(options, "object_scale", 1);
    l.noobject_scale = option_find_float(options, "noobject_scale", 1);
    l.mask_scale = option_find_float(options, "mask_scale", 1);
    l.class_scale = option_find_float(options, "class_scale", 1);
    l.bias_match = option_find_int_quiet(options, "bias_match",0);

    char *tree_file = option_find_str(options, "tree", 0);
    if (tree_file) l.softmax_tree = read_tree(tree_file);
    char *map_file = option_find_str(options, "map", 0);
    if (map_file) l.map = read_map(map_file);

    char *a = option_find_str(options, "anchors", 0);
    if(a){
        int len = strlen(a);
        int n = 1;
        int i;
        for(i = 0; i < len; ++i){
            if (a[i] == ',') ++n;
        }
        for(i = 0; i < n; ++i){
            float bias = atof(a);
            l.biases[i] = bias;
            a = strchr(a, ',')+1;
        }
    }
    return l;
}

detection_layer parse_detection(list *options, size_params params)
{
    int coords = option_find_int(options, "coords", 1);
    int classes = option_find_int(options, "classes", 1);
    int rescore = option_find_int(options, "rescore", 0);
    int num = option_find_int(options, "num", 1);
    int side = option_find_int(options, "side", 7);
    detection_layer layer = make_detection_layer(params.batch, params.inputs, num, side, classes, coords, rescore);

    layer.softmax = option_find_int(options, "softmax", 0);
    layer.sqrt = option_find_int(options, "sqrt", 0);

    layer.max_boxes = option_find_int_quiet(options, "max",90);
    layer.coord_scale = option_find_float(options, "coord_scale", 1);
    layer.forced = option_find_int(options, "forced", 0);
    layer.object_scale = option_find_float(options, "object_scale", 1);
    layer.noobject_scale = option_find_float(options, "noobject_scale", 1);
    layer.class_scale = option_find_float(options, "class_scale", 1);
    layer.jitter = option_find_float(options, "jitter", .2);
    layer.random = option_find_int_quiet(options, "random", 0);
    layer.reorg = option_find_int_quiet(options, "reorg", 0);
    return layer;
}

cost_layer parse_cost(list *options, size_params params)
{
    char *type_s = option_find_str(options, "type", "sse");
    COST_TYPE type = get_cost_type(type_s);
    float scale = option_find_float_quiet(options, "scale",1);
    cost_layer layer = make_cost_layer(params.batch, params.inputs, type, scale);
    layer.ratio =  option_find_float_quiet(options, "ratio",0);
    layer.noobject_scale =  option_find_float_quiet(options, "noobj", 1);
    layer.thresh =  option_find_float_quiet(options, "thresh",0);
    return layer;
}

crop_layer parse_crop(list *options, size_params params)
{
    int crop_height = option_find_int(options, "crop_height",1);
    int crop_width = option_find_int(options, "crop_width",1);
    int flip = option_find_int(options, "flip",0);
    float angle = option_find_float(options, "angle",0);
    float saturation = option_find_float(options, "saturation",1);
    float exposure = option_find_float(options, "exposure",1);

    int batch,h,w,c;
    h = params.h;
    w = params.w;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before crop layer must output image.");

    int noadjust = option_find_int_quiet(options, "noadjust",0);

    crop_layer l = make_crop_layer(batch,h,w,c,crop_height,crop_width,flip, angle, saturation, exposure);
    l.shift = option_find_float(options, "shift", 0);
    l.noadjust = noadjust;
    return l;
}

layer parse_reorg(list *options, size_params params)
{
    int stride = option_find_int(options, "stride",1);
    int reverse = option_find_int_quiet(options, "reverse",0);
    int flatten = option_find_int_quiet(options, "flatten",0);
    int extra = option_find_int_quiet(options, "extra",0);

    int batch,h,w,c;
    h = params.h;
    w = params.w;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before reorg layer must output image.");

    layer layer = make_reorg_layer(batch,w,h,c,stride,reverse, flatten, extra);
    return layer;
}

maxpool_layer parse_maxpool(list *options, size_params params)
{
    int stride = option_find_int(options, "stride",1);
    int size = option_find_int(options, "size",stride);
    int padding = option_find_int_quiet(options, "padding", size-1);

    int batch,h,w,c;
    h = params.h;
    w = params.w;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before maxpool layer must output image.");

    maxpool_layer layer = make_maxpool_layer(batch,h,w,c,size,stride,padding);
    return layer;
}

avgpool_layer parse_avgpool(list *options, size_params params)
{
    int batch,w,h,c;
    w = params.w;
    h = params.h;
    c = params.c;
    batch=params.batch;
    if(!(h && w && c)) error("Layer before avgpool layer must output image.");

    avgpool_layer layer = make_avgpool_layer(batch,w,h,c);
    return layer;
}

dropout_layer parse_dropout(list *options, size_params params)
{
    float probability = option_find_float(options, "probability", .5);
    dropout_layer layer = make_dropout_layer(params.batch, params.inputs, probability);
    layer.out_w = params.w;
    layer.out_h = params.h;
    layer.out_c = params.c;
    return layer;
}

layer parse_normalization(list *options, size_params params)
{
    float alpha = option_find_float(options, "alpha", .0001);
    float beta =  option_find_float(options, "beta" , .75);
    float kappa = option_find_float(options, "kappa", 1);
    int size = option_find_int(options, "size", 5);
    layer l = make_normalization_layer(params.batch, params.w, params.h, params.c, size, alpha, beta, kappa);
    return l;
}

layer parse_batchnorm(list *options, size_params params)
{
    layer l = make_batchnorm_layer(params.batch, params.w, params.h, params.c, params.net->adam || params.net->adamw);
    return l;
}

layer parse_layernorm(list *options, size_params params)
{
    float eps = option_find_float_quiet(options, "eps", .00001);
    int rms = option_find_int_quiet(options, "rms", 0);
    if(!(params.h && params.w && params.c)) error("Layer before layernorm layer must output image.");
    if(!(eps > 0)) error("layernorm layer: eps must be positive");
    layer l = make_layernorm_layer(params.batch, params.w, params.h, params.c, eps, rms, params.net->adam || params.net->adamw);
    return l;
}

layer parse_shortcut(list *options, size_params params, network *net)
{
    char *l = option_find(options, "from");
    int index = atoi(l);
    if(index < 0) index = params.index + index;

    int batch = params.batch;
    layer from = net->layers[index];

    layer s = make_shortcut_layer(batch, index, params.w, params.h, params.c, from.out_w, from.out_h, from.out_c);

    char *activation_s = option_find_str(options, "activation", "linear");
    ACTIVATION activation = get_activation(activation_s);
    s.activation = activation;
    activation_alloc_preact(&s);
    s.alpha = option_find_float_quiet(options, "alpha", 1);
    s.beta = option_find_float_quiet(options, "beta", 1);
    return s;
}


layer parse_l2norm(list *options, size_params params)
{
    layer l = make_l2norm_layer(params.batch, params.inputs);
    l.h = l.out_h = params.h;
    l.w = l.out_w = params.w;
    l.c = l.out_c = params.c;
    return l;
}


layer parse_logistic(list *options, size_params params)
{
    layer l = make_logistic_layer(params.batch, params.inputs);
    l.h = l.out_h = params.h;
    l.w = l.out_w = params.w;
    l.c = l.out_c = params.c;
    return l;
}

layer parse_activation(list *options, size_params params)
{
    char *activation_s = option_find_str(options, "activation", "linear");
    ACTIVATION activation = get_activation(activation_s);

    layer l = make_activation_layer(params.batch, params.inputs, activation);

    l.h = l.out_h = params.h;
    l.w = l.out_w = params.w;
    l.c = l.out_c = params.c;

    return l;
}

layer parse_upsample(list *options, size_params params, network *net)
{

    int stride = option_find_int(options, "stride",2);
    layer l = make_upsample_layer(params.batch, params.w, params.h, params.c, stride);
    l.scale = option_find_float_quiet(options, "scale", 1);
    return l;
}

route_layer parse_route(list *options, size_params params, network *net)
{
    char *l = option_find(options, "layers");
    int len = strlen(l);
    if(!l) error("Route Layer must specify input layers");
    int n = 1;
    int i;
    for(i = 0; i < len; ++i){
        if (l[i] == ',') ++n;
    }

    int *layers = calloc(n, sizeof(int));
    int *sizes = calloc(n, sizeof(int));
    for(i = 0; i < n; ++i){
        int index = atoi(l);
        l = strchr(l, ',')+1;
        if(index < 0) index = params.index + index;
        layers[i] = index;
        sizes[i] = net->layers[index].outputs;
    }
    int batch = params.batch;

    route_layer layer = make_route_layer(batch, n, layers, sizes);

    convolutional_layer first = net->layers[layers[0]];
    layer.out_w = first.out_w;
    layer.out_h = first.out_h;
    layer.out_c = first.out_c;
    for(i = 1; i < n; ++i){
        int index = layers[i];
        convolutional_layer next = net->layers[index];
        if(next.out_w == first.out_w && next.out_h == first.out_h){
            layer.out_c += next.out_c;
        }else{
            layer.out_h = layer.out_w = layer.out_c = 0;
        }
    }

    return layer;
}

learning_rate_policy get_policy(char *s)
{
    if (strcmp(s, "random")==0) return RANDOM;
    if (strcmp(s, "poly")==0) return POLY;
    if (strcmp(s, "constant")==0) return CONSTANT;
    if (strcmp(s, "step")==0) return STEP;
    if (strcmp(s, "exp")==0) return EXP;
    if (strcmp(s, "sigmoid")==0) return SIG;
    if (strcmp(s, "steps")==0) return STEPS;
    if (strcmp(s, "cosine")==0) return COSINE;
    fprintf(stderr, "Couldn't find policy %s, going with constant\n", s);
    return CONSTANT;
}

void parse_net_options(list *options, network *net)
{
    net->batch = option_find_int(options, "batch",1);
    net->learning_rate = option_find_float(options, "learning_rate", .001);
    net->momentum = option_find_float(options, "momentum", .9);
    net->decay = option_find_float(options, "decay", .0001);
    int subdivs = option_find_int(options, "subdivisions",1);
    net->time_steps = option_find_int_quiet(options, "time_steps",1);
    net->notruth = option_find_int_quiet(options, "notruth",0);
    net->batch /= subdivs;
    net->batch *= net->time_steps;
    net->subdivisions = subdivs;
    net->random = option_find_int_quiet(options, "random", 0);

    net->adam = option_find_int_quiet(options, "adam", 0);
    net->adamw = option_find_int_quiet(options, "adamw", 0);
    net->grad_norm_clip = option_find_float_quiet(options, "grad_norm_clip", 0);
    net->ema = option_find_float_quiet(options, "ema", 0);
    net->min_lr = option_find_float_quiet(options, "min_lr", 0);
    if(net->adam || net->adamw){
        net->B1 = option_find_float(options, "B1", .9);
        net->B2 = option_find_float(options, "B2", .999);
        net->eps = option_find_float(options, "eps", .0000001);
    }

    net->h = option_find_int_quiet(options, "height",0);
    net->w = option_find_int_quiet(options, "width",0);
    net->c = option_find_int_quiet(options, "channels",0);
    net->inputs = option_find_int_quiet(options, "inputs", net->h * net->w * net->c);
    net->max_crop = option_find_int_quiet(options, "max_crop",net->w*2);
    net->min_crop = option_find_int_quiet(options, "min_crop",net->w);
    net->max_ratio = option_find_float_quiet(options, "max_ratio", (float) net->max_crop / net->w);
    net->min_ratio = option_find_float_quiet(options, "min_ratio", (float) net->min_crop / net->w);
    net->center = option_find_int_quiet(options, "center",0);
    net->clip = option_find_float_quiet(options, "clip", 0);

    net->angle = option_find_float_quiet(options, "angle", 0);
    net->aspect = option_find_float_quiet(options, "aspect", 1);
    net->saturation = option_find_float_quiet(options, "saturation", 1);
    net->exposure = option_find_float_quiet(options, "exposure", 1);
    net->hue = option_find_float_quiet(options, "hue", 0);

    if(!net->inputs && !(net->h && net->w && net->c)) error("No input parameters supplied");

    char *policy_s = option_find_str(options, "policy", "constant");
    net->policy = get_policy(policy_s);
    net->burn_in = option_find_int_quiet(options, "burn_in", 0);
    net->power = option_find_float_quiet(options, "power", 4);
    if(net->policy == STEP){
        net->step = option_find_int(options, "step", 1);
        net->scale = option_find_float(options, "scale", 1);
    } else if (net->policy == STEPS){
        char *l = option_find(options, "steps");
        char *p = option_find(options, "scales");
        if(!l || !p) error("STEPS policy must have steps and scales in cfg file");

        int len = strlen(l);
        int n = 1;
        int i;
        for(i = 0; i < len; ++i){
            if (l[i] == ',') ++n;
        }
        int *steps = calloc(n, sizeof(int));
        float *scales = calloc(n, sizeof(float));
        for(i = 0; i < n; ++i){
            int step    = atoi(l);
            float scale = atof(p);
            l = strchr(l, ',')+1;
            p = strchr(p, ',')+1;
            steps[i] = step;
            scales[i] = scale;
        }
        net->scales = scales;
        net->steps = steps;
        net->num_steps = n;
    } else if (net->policy == EXP){
        net->gamma = option_find_float(options, "gamma", 1);
    } else if (net->policy == SIG){
        net->gamma = option_find_float(options, "gamma", 1);
        net->step = option_find_int(options, "step", 1);
    } else if (net->policy == POLY || net->policy == RANDOM){
    }
    net->max_batches = option_find_int(options, "max_batches", 0);
}

int is_network(section *s)
{
    return (strcmp(s->type, "[net]")==0
            || strcmp(s->type, "[network]")==0);
}

// 1 when an activation option names one whose gradient needs the pre-activation.
static int names_preact_activation(const char *s)
{
    ACTIVATION a;
    if(strcmp(s, "swish") == 0) return 1;
    for(a = GELU; a <= MISH; ++a){
        if(strcmp(s, get_activation_string(a)) == 0) return 1;
    }
    return 0;
}

// Only [convolutional], [connected], [shortcut] and [activation] keep the
// pre-activation those gradients need: every other section naming one is
// refused, before any layer is built. The option is only looked at, not marked
// as used, so an older activation there is still reported as an unused field.
static void check_activation_support(list *sections)
{
    node *n;
    for(n = sections->front; n; n = n->next){
        section *s = (section *)n->val;
        LAYER_TYPE lt = string_to_layer_type(s->type);
        if(lt == CONVOLUTIONAL || lt == CONNECTED || lt == SHORTCUT || lt == ACTIVE) continue;
        node *o;
        for(o = s->options->front; o; o = o->next){
            kvp *pair = (kvp *)o->val;
            if(strcmp(pair->key, "activation") != 0) continue;
            if(pair->val && names_preact_activation(pair->val)){
                char buff[256];
                snprintf(buff, sizeof(buff), "%s: does not support activation %s", s->type, pair->val);
                error(buff);
            }
            break;   // the first one is the one the parse functions read
        }
    }
}

// An optimiser that a layer cannot honour is refused here, before any layer is
// built, and so are keys that make no sense. [local] has no moments and no GPU
// adam, [crnn] builds its convolutions without them.
static void check_optimizer_support(list *sections, network *net)
{
    node *n;
    char buff[256];
    if(net->adam || net->adamw){
        for(n = sections->front; n; n = n->next){
            section *s = (section *)n->val;
            LAYER_TYPE lt = string_to_layer_type(s->type);
            if(lt == LOCAL || lt == CRNN){
                snprintf(buff, sizeof(buff), "%s: does not support adam or adamw", s->type);
                error(buff);
            }
        }
    }
    if(net->adam && net->adamw) error("adam and adamw are exclusive");
    // 1 - B^t is the divisor of the bias correction: B = 1 gives NaN weights
    if((net->adam || net->adamw) && !(net->B1 >= 0 && net->B1 < 1 && net->B2 >= 0 && net->B2 < 1)) error("B1 and B2 must be in [0, 1)");
    if((net->adam || net->adamw) && !(net->eps >= 0)) error("eps must not be negative");
    if(net->grad_norm_clip < 0) error("grad_norm_clip must not be negative");
    // with SGD momentum the update buffers hold the momentum of the previous
    // steps, not the gradient of this one
    if(net->grad_norm_clip > 0 && !(net->adam || net->adamw || net->momentum == 0)) error("grad_norm_clip needs momentum=0, adam=1 or adamw=1");
    if(net->policy == COSINE && !(net->max_batches > net->burn_in)) error("cosine needs max_batches > burn_in");
    if(!(net->min_lr >= 0 && net->min_lr <= net->learning_rate)) error("min_lr must be in [0, learning_rate]");
    if(!(net->ema >= 0 && net->ema < 1)) error("ema must be in [0, 1)");
}

// 1 when a section of this type reads net->truth: the loss layers, [softmax]
// unless it has noloss=1. The options are only looked at, not marked as used.
static int section_reads_truth(LAYER_TYPE lt, list *options)
{
    node *o;
    switch(lt){
        case YOLO: case REGION: case DETECTION: case DETECT: case PROTO: case ISEG: case LOGXENT: case COST: case XENT:
            return 1;
        case SOFTMAX:
            for(o = options->front; o; o = o->next){
                kvp *pair = (kvp *)o->val;
                if(strcmp(pair->key, "noloss") == 0) return !(pair->val && atoi(pair->val));
            }
            return 1;
        default:
            return 0;
    }
}

// truth_block puts a layer in a block of the truth row (layout_truth). It only
// makes sense on a layer that reads truth, it cannot be negative, and a net with
// a truth=1 layer, which feeds the layers behind it its own output as truth, keeps
// the layout it always had. All refused here, before any layer is built.
static void check_truth_blocks(list *sections)
{
    node *n;
    int keyed = 0, truth1 = 0;
    char buff[256];
    for(n = sections->front; n; n = n->next){
        section *s = (section *)n->val;
        LAYER_TYPE lt = string_to_layer_type(s->type);
        node *o;
        for(o = s->options->front; o; o = o->next){
            kvp *pair = (kvp *)o->val;
            if(strcmp(pair->key, "truth_block") != 0) continue;
            if(!section_reads_truth(lt, s->options)){
                snprintf(buff, sizeof(buff), "%s: reads no truth, truth_block not allowed", s->type);
                error(buff);
            }
            if(pair->val && atoi(pair->val) < 0) error("truth_block must not be negative");
            keyed = 1;
            break;   // the first one is the one the parse reads
        }
        if(n == sections->front) continue;   // [net]
        for(o = s->options->front; o; o = o->next){
            kvp *pair = (kvp *)o->val;
            if(strcmp(pair->key, "truth") != 0) continue;
            if(pair->val && atoi(pair->val)) truth1 = 1;
            break;
        }
    }
    if(keyed && truth1) error("truth_block cannot be combined with truth=1");
}

static int layer_reads_truth(const layer *l)
{
    switch(l->type){
        case YOLO: case REGION: case DETECTION: case DETECT: case PROTO: case ISEG: case LOGXENT: case COST: case XENT:
            return 1;
        case SOFTMAX:
            return !l->noloss;
        default:
            return 0;
    }
}

// The rules of a net with masks that only the whole net can check: the net input is a multiple of 4 on both
// axes, every [proto] layer is exactly 1/4 of it, [proto] reads its own truth block (the plane of the
// ground-truth masks), not that of a [detect] head, and the heads with masks share one block (their rows
// are the index space of the plane). Called by parse_network_cfg and resize_network, before layout_truth.
void check_mask_net(network *net)
{
    int i, masks = 0, block = -1;
    char buff[256];
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        if(l->type == PROTO || (l->type == DETECT && l->mask_n > 0)) masks = 1;
    }
    if(!masks) return;
    if(net->w <= 0 || net->h <= 0 || net->w % MASK_STRIDE || net->h % MASK_STRIDE) error("masks need a net width and height that are multiples of 4");
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        if(l->type == PROTO && (l->w*MASK_STRIDE != net->w || l->h*MASK_STRIDE != net->h)){
            snprintf(buff, sizeof(buff), "[proto]: size %dx%d is not 1/4 of the net input %dx%d", l->w, l->h, net->w, net->h);
            error(buff);
        }
    }
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        int j;
        if(l->type != PROTO) continue;
        for(j = 0; j < net->n; ++j){
            layer *o = net->layers + j;
            if(o->type == DETECT && o->truth_block == l->truth_block){
                snprintf(buff, sizeof(buff), "[proto]: truth_block %d is also the block of a [detect] head", l->truth_block);
                error(buff);
            }
        }
    }
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        if(l->type != DETECT || l->mask_n <= 0) continue;
        if(block >= 0 && l->truth_block != block) error("[detect]: heads with masks must share one truth_block");
        block = l->truth_block;
    }
}

// Where each loss layer finds its target in net->truth, one row of net->truths
// floats per sample. The layers that read truth form blocks by truth_block number;
// a block is as big as the layers in it, which must agree (truths if the layer has
// it, else inputs). The blocks are laid out in increasing number, truth_offset being
// the sum of the sizes of the blocks before the layer's own.
//  - one block or none: every layer reads its own block from the start of the row,
//    truth_stride is its size and net->truths what it always was, so the loss code
//    indexes b*truth_stride + truth_offset exactly as it did b*truths or b*inputs
//  - several blocks: truth_stride = net->truths = the sum of the sizes
// A net with a truth=1 layer gets the layout of one block and no size check.
// [softmax], [logistic] and [cost] read net->truth as one flat array of
// batch*inputs floats, so a flat layer whose rows are not that array reads a copy:
// truth_view gathers it into the scratch allocated here. Used by parse_network_cfg
// and resize_network (a block can depend on the size of the net).
void layout_truth(network *net)
{
    int i, j, nb = 0, total = 0, truth1 = 0;
    int *num = calloc(net->n + 1, sizeof(int));    // the block numbers in use, ascending
    int *size = calloc(net->n + 1, sizeof(int));   // and their sizes
    char buff[256];
    for(i = 0; i < net->n; ++i){
        if(net->layers[i].truth) truth1 = 1;
    }
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        int s = l->truths ? l->truths : l->inputs;
        if(!layer_reads_truth(l)) continue;
        for(j = 0; j < nb && num[j] < l->truth_block; ++j);
        if(j < nb && num[j] == l->truth_block){
            if(size[j] != s && !truth1){
                snprintf(buff, sizeof(buff), "truth_block %d: layers differ in size", l->truth_block);
                error(buff);
            }
            continue;
        }
        memmove(num + j + 1, num + j, (nb - j)*sizeof(int));
        memmove(size + j + 1, size + j, (nb - j)*sizeof(int));
        num[j] = l->truth_block;
        size[j] = s;
        ++nb;
    }
    for(j = 0; j < nb; ++j) total += size[j];

    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        l->truth_offset = 0;
        l->truth_stride = 0;
        if(!layer_reads_truth(l)) continue;
        if(nb > 1){
            for(j = 0; num[j] != l->truth_block; ++j) l->truth_offset += size[j];
            l->truth_stride = total;
        } else {
            l->truth_stride = l->truths ? l->truths : l->inputs;
        }
    }
    net->truth_blocks = nb;
    if(nb > 1){
        net->truths = total;
    } else {
        layer out = get_network_output_layer(net);
        net->truths = out.outputs;
        if(net->layers[net->n-1].truths) net->truths = net->layers[net->n-1].truths;
    }

    free(net->truth_gather);
    net->truth_gather = 0;
    net->truth_gather_n = 0;
#ifdef GPU
    if(net->truth_gather_gpu) cuda_free(net->truth_gather_gpu);
    net->truth_gather_gpu = 0;
#endif
    for(i = 0; i < net->n; ++i){
        layer *l = net->layers + i;
        int flat = l->type == SOFTMAX || l->type == LOGXENT || l->type == COST;
        if(!flat || !l->truth_stride) continue;
        if(l->truth_stride == l->inputs && l->truth_offset == 0) continue;
        if(l->batch*l->inputs > net->truth_gather_n) net->truth_gather_n = l->batch*l->inputs;
    }
    if(net->truth_gather_n){
        net->truth_gather = calloc(net->truth_gather_n, sizeof(float));
#ifdef GPU
        if(net->gpu_index >= 0) net->truth_gather_gpu = cuda_make_array(0, net->truth_gather_n);
#endif
    }
    free(num);
    free(size);
}

network *parse_network_cfg(char *filename)
{
    list *sections = read_cfg(filename);
    node *n = sections->front;
    if(!n) error("Config file has no sections");
    network *net = make_network(sections->size - 1);
    net->gpu_index = gpu_index;
    size_params params;

    section *s = (section *)n->val;
    list *options = s->options;
    if(!is_network(s)) error("First section must be [net] or [network]");
    check_activation_support(sections);
    check_truth_blocks(sections);
    parse_net_options(options, net);
    check_optimizer_support(sections, net);

    params.h = net->h;
    params.w = net->w;
    params.c = net->c;
    params.inputs = net->inputs;
    params.batch = net->batch;
    params.time_steps = net->time_steps;
    params.net = net;

    size_t workspace_size = 0;
    n = n->next;
    int count = 0;
    free_section(s);
    fprintf(stderr, "layer     filters    size              input                output\n");
    while(n){
        params.index = count;
        fprintf(stderr, "%5d ", count);
        s = (section *)n->val;
        options = s->options;
        layer l = {0};
        LAYER_TYPE lt = string_to_layer_type(s->type);
        if(lt == CONVOLUTIONAL){
            l = parse_convolutional(options, params);
        }else if(lt == DECONVOLUTIONAL){
            l = parse_deconvolutional(options, params);
        }else if(lt == LOCAL){
            l = parse_local(options, params);
        }else if(lt == ACTIVE){
            l = parse_activation(options, params);
        }else if(lt == LOGXENT){
            l = parse_logistic(options, params);
        }else if(lt == L2NORM){
            l = parse_l2norm(options, params);
        }else if(lt == RNN){
            l = parse_rnn(options, params);
        }else if(lt == GRU){
            l = parse_gru(options, params);
        }else if (lt == LSTM) {
            l = parse_lstm(options, params);
        }else if(lt == CRNN){
            l = parse_crnn(options, params);
        }else if(lt == CONNECTED){
            l = parse_connected(options, params);
        }else if(lt == CROP){
            l = parse_crop(options, params);
        }else if(lt == COST){
            l = parse_cost(options, params);
        }else if(lt == REGION){
            l = parse_region(options, params);
        }else if(lt == YOLO){
            l = parse_yolo(options, params);
        }else if(lt == DETECT){
            l = parse_detect(options, params);
        }else if(lt == PROTO){
            l = parse_proto(options, params);
        }else if(lt == ISEG){
            l = parse_iseg(options, params);
        }else if(lt == DETECTION){
            l = parse_detection(options, params);
        }else if(lt == SOFTMAX){
            l = parse_softmax(options, params);
            net->hierarchy = l.softmax_tree;
        }else if(lt == NORMALIZATION){
            l = parse_normalization(options, params);
        }else if(lt == BATCHNORM){
            l = parse_batchnorm(options, params);
        }else if(lt == LAYERNORM){
            l = parse_layernorm(options, params);
        }else if(lt == MAXPOOL){
            l = parse_maxpool(options, params);
        }else if(lt == REORG){
            l = parse_reorg(options, params);
        }else if(lt == AVGPOOL){
            l = parse_avgpool(options, params);
        }else if(lt == ROUTE){
            l = parse_route(options, params, net);
        }else if(lt == UPSAMPLE){
            l = parse_upsample(options, params, net);
        }else if(lt == SHORTCUT){
            l = parse_shortcut(options, params, net);
        }else if(lt == EMBED){
            l = parse_embedding(options, params);
        }else if(lt == ATTENTION){
            l = parse_attention(options, params, net);
        }else if(lt == XENT){
            l = parse_xent(options, params);
        }else if(lt == DROPOUT){
            l = parse_dropout(options, params);
            l.output = net->layers[count-1].output;
            l.delta = net->layers[count-1].delta;
#ifdef GPU
            l.output_gpu = net->layers[count-1].output_gpu;
            l.delta_gpu = net->layers[count-1].delta_gpu;
#endif
        }else{
            fprintf(stderr, "Type not recognized: %s\n", s->type);
        }
        l.clip = net->clip;
        l.truth = option_find_int_quiet(options, "truth", 0);
        l.truth_block = option_find_int_quiet(options, "truth_block", 0);
        l.onlyforward = option_find_int_quiet(options, "onlyforward", 0);
        l.stopbackward = option_find_int_quiet(options, "stopbackward", 0);
        l.dontsave = option_find_int_quiet(options, "dontsave", 0);
        l.dontload = option_find_int_quiet(options, "dontload", 0);
        l.numload = option_find_int_quiet(options, "numload", 0);
        l.dontloadscales = option_find_int_quiet(options, "dontloadscales", 0);
        l.learning_rate_scale = option_find_float_quiet(options, "learning_rate", 1);
        l.smooth = option_find_float_quiet(options, "smooth", 0);
        option_unused(options);
        net->layers[count] = l;
        if (l.workspace_size > workspace_size) workspace_size = l.workspace_size;
        free_section(s);
        n = n->next;
        ++count;
        if(n){
            params.h = l.out_h;
            params.w = l.out_w;
            params.c = l.out_c;
            params.inputs = l.outputs;
        }
    }
    free_list(sections);
    layer out = get_network_output_layer(net);
    net->outputs = out.outputs;
    check_mask_net(net);
    layout_truth(net);
    net->output = out.output;
    net->input = calloc(net->inputs*net->batch, sizeof(float));
    net->truth = calloc(net->truths*net->batch, sizeof(float));
#ifdef GPU
    net->output_gpu = out.output_gpu;
    // only a GPU net gets device buffers: allocating them for a gpu_index < 0 net
    // would initialise the CUDA context in the caller, and a fork() after that has
    // no usable context, so a child that parses a cfg would abort in cuda_make_array
    // (the M3a tests parse CPU nets and fork refusal/acceptance children in a GPU
    // build). A CPU net never reads input_gpu/truth_gpu, so NULL is correct here.
    if(gpu_index >= 0){
        net->input_gpu = cuda_make_array(net->input, net->inputs*net->batch);
        net->truth_gpu = cuda_make_array(net->truth, net->truths*net->batch);
    }
#endif
    if(workspace_size){
        //printf("%ld\n", workspace_size);
#ifdef GPU
        if(gpu_index >= 0){
            net->workspace = cuda_make_array(0, (workspace_size-1)/sizeof(float)+1);
        }else {
            net->workspace = calloc(1, workspace_size);
        }
#else
        net->workspace = calloc(1, workspace_size);
#endif
    }
    ema_reset(net);
    return net;
}

list *read_cfg(char *filename)
{
    FILE *file = fopen(filename, "r");
    if(file == 0) file_error(filename);
    char *line;
    int nu = 0;
    list *options = make_list();
    section *current = 0;
    while((line=fgetl(file)) != 0){
        ++ nu;
        strip(line);
        switch(line[0]){
            case '[':
                current = malloc(sizeof(section));
                list_insert(options, current);
                current->options = make_list();
                current->type = line;
                break;
            case '\0':
            case '#':
            case ';':
                free(line);
                break;
            default:
                if(!read_option(line, current->options)){
                    fprintf(stderr, "Config file error line %d, could parse: %s\n", nu, line);
                    free(line);
                }
                break;
        }
    }
    fclose(file);
    return options;
}

void save_convolutional_weights_binary(layer l, FILE *fp)
{
#ifdef GPU
    if(gpu_index >= 0){
        pull_convolutional_layer(l);
    }
#endif
    binarize_weights(l.weights, l.n, l.c*l.size_h*l.size_w, l.binary_weights);
    int size = l.c*l.size_h*l.size_w;
    int i, j, k;
    fwrite(l.biases, sizeof(float), l.n, fp);
    if (l.batch_normalize){
        fwrite(l.scales, sizeof(float), l.n, fp);
        fwrite(l.rolling_mean, sizeof(float), l.n, fp);
        fwrite(l.rolling_variance, sizeof(float), l.n, fp);
    }
    for(i = 0; i < l.n; ++i){
        float mean = l.binary_weights[i*size];
        if(mean < 0) mean = -mean;
        fwrite(&mean, sizeof(float), 1, fp);
        for(j = 0; j < size/8; ++j){
            int index = i*size + j*8;
            unsigned char c = 0;
            for(k = 0; k < 8; ++k){
                if (j*8 + k >= size) break;
                if (l.binary_weights[index + k] > 0) c = (c | 1<<k);
            }
            fwrite(&c, sizeof(char), 1, fp);
        }
    }
}

// The saved tensors of a layer, in the order layer_tensors lists them. On the
// GPU the device values come first (and the update buffers, which the layers
// have always pulled with their weights).
static void save_layer_weights(layer *l, FILE *fp)
{
    layer_tensor t[LAYER_TENSOR_MAX];
    int nt = layer_tensors(l, t, LAYER_TENSOR_MAX), k;
    for(k = 0; k < nt; ++k){
#ifdef GPU
        if(gpu_index >= 0){
            cuda_pull_array(t[k].p_gpu, t[k].p, t[k].n);
            if(t[k].g && t[k].g_gpu) cuda_pull_array(t[k].g_gpu, t[k].g, t[k].n);
        }
#endif
        fwrite(t[k].p, sizeof(float), t[k].n, fp);
    }
}

void save_weights_upto(network *net, char *filename, int cutoff)
{
#ifdef GPU
    if(net->gpu_index >= 0){
        cuda_set_device(net->gpu_index);
    }
#endif
    fprintf(stderr, "Saving weights to %s\n", filename);
    FILE *fp = fopen(filename, "wb");
    if(!fp) file_error(filename);

    int major = 0;
    int minor = 2;
    int revision = 0;
    fwrite(&major, sizeof(int), 1, fp);
    fwrite(&minor, sizeof(int), 1, fp);
    fwrite(&revision, sizeof(int), 1, fp);
    fwrite(net->seen, sizeof(size_t), 1, fp);

    int i;
    for(i = 0; i < net->n && i < cutoff; ++i){
        layer l = net->layers[i];
        if (l.dontsave) continue;
        save_layer_weights(&net->layers[i], fp);
    }
    fclose(fp);
}
void save_weights(network *net, char *filename)
{
    save_weights_upto(net, filename, net->n);
}

void transpose_matrix(float *a, int rows, int cols)
{
    float *transpose = calloc(rows*cols, sizeof(float));
    int x, y;
    for(x = 0; x < rows; ++x){
        for(y = 0; y < cols; ++y){
            transpose[y*rows + x] = a[x*cols + y];
        }
    }
    memcpy(a, transpose, rows*cols*sizeof(float));
    free(transpose);
}

void load_connected_weights(layer l, FILE *fp, int transpose)
{
    fread(l.biases, sizeof(float), l.outputs, fp);
    fread(l.weights, sizeof(float), l.outputs*l.inputs, fp);
    if(transpose){
        transpose_matrix(l.weights, l.inputs, l.outputs);
    }
    //printf("Biases: %f mean %f variance\n", mean_array(l.biases, l.outputs), variance_array(l.biases, l.outputs));
    //printf("Weights: %f mean %f variance\n", mean_array(l.weights, l.outputs*l.inputs), variance_array(l.weights, l.outputs*l.inputs));
    if (l.batch_normalize && (!l.dontloadscales)){
        fread(l.scales, sizeof(float), l.outputs, fp);
        fread(l.rolling_mean, sizeof(float), l.outputs, fp);
        fread(l.rolling_variance, sizeof(float), l.outputs, fp);
        //printf("Scales: %f mean %f variance\n", mean_array(l.scales, l.outputs), variance_array(l.scales, l.outputs));
        //printf("rolling_mean: %f mean %f variance\n", mean_array(l.rolling_mean, l.outputs), variance_array(l.rolling_mean, l.outputs));
        //printf("rolling_variance: %f mean %f variance\n", mean_array(l.rolling_variance, l.outputs), variance_array(l.rolling_variance, l.outputs));
    }
#ifdef GPU
    if(gpu_index >= 0){
        push_connected_layer(l);
    }
#endif
}

void load_batchnorm_weights(layer l, FILE *fp)
{
    fread(l.biases, sizeof(float), l.c, fp);
    fread(l.scales, sizeof(float), l.c, fp);
    fread(l.rolling_mean, sizeof(float), l.c, fp);
    fread(l.rolling_variance, sizeof(float), l.c, fp);
#ifdef GPU
    if(gpu_index >= 0){
        push_batchnorm_layer(l);
    }
#endif
}

void load_layernorm_weights(layer l, FILE *fp)
{
    fread(l.biases, sizeof(float), l.c, fp);
    fread(l.scales, sizeof(float), l.c, fp);
#ifdef GPU
    if(gpu_index >= 0){
        push_layernorm_layer(l);
    }
#endif
}

void load_convolutional_weights_binary(layer l, FILE *fp)
{
    fread(l.biases, sizeof(float), l.n, fp);
    if (l.batch_normalize && (!l.dontloadscales)){
        fread(l.scales, sizeof(float), l.n, fp);
        fread(l.rolling_mean, sizeof(float), l.n, fp);
        fread(l.rolling_variance, sizeof(float), l.n, fp);
    }
    int size = l.c*l.size_h*l.size_w;
    int i, j, k;
    for(i = 0; i < l.n; ++i){
        float mean = 0;
        fread(&mean, sizeof(float), 1, fp);
        for(j = 0; j < size/8; ++j){
            int index = i*size + j*8;
            unsigned char c = 0;
            fread(&c, sizeof(char), 1, fp);
            for(k = 0; k < 8; ++k){
                if (j*8 + k >= size) break;
                l.weights[index + k] = (c & 1<<k) ? mean : -mean;
            }
        }
    }
#ifdef GPU
    if(gpu_index >= 0){
        push_convolutional_layer(l);
    }
#endif
}

void load_convolutional_weights(layer l, FILE *fp)
{
    if(l.binary){
        //load_convolutional_weights_binary(l, fp);
        //return;
    }
    if(l.numload) l.n = l.numload;
    // a [deconvolutional] layer leaves groups, size_h and size_w at 0
    int num = l.type == DECONVOLUTIONAL ? l.nweights : l.c/l.groups*l.n*l.size_h*l.size_w;
    fread(l.biases, sizeof(float), l.n, fp);
    if (l.batch_normalize && (!l.dontloadscales)){
        fread(l.scales, sizeof(float), l.n, fp);
        fread(l.rolling_mean, sizeof(float), l.n, fp);
        fread(l.rolling_variance, sizeof(float), l.n, fp);
        if(0){
            int i;
            for(i = 0; i < l.n; ++i){
                printf("%g, ", l.rolling_mean[i]);
            }
            printf("\n");
            for(i = 0; i < l.n; ++i){
                printf("%g, ", l.rolling_variance[i]);
            }
            printf("\n");
        }
        if(0){
            fill_cpu(l.n, 0, l.rolling_mean, 1);
            fill_cpu(l.n, 0, l.rolling_variance, 1);
        }
        if(0){
            int i;
            for(i = 0; i < l.n; ++i){
                printf("%g, ", l.rolling_mean[i]);
            }
            printf("\n");
            for(i = 0; i < l.n; ++i){
                printf("%g, ", l.rolling_variance[i]);
            }
            printf("\n");
        }
    }
    fread(l.weights, sizeof(float), num, fp);
    //if(l.c == 3) scal_cpu(num, 1./256, l.weights, 1);
    if (l.flipped) {
        transpose_matrix(l.weights, l.c*l.size_h*l.size_w, l.n);
    }
    //if (l.binary) binarize_weights(l.weights, l.n, l.c*l.size*l.size, l.weights);
#ifdef GPU
    if(gpu_index >= 0){
        push_convolutional_layer(l);
    }
#endif
}


void load_weights_upto(network *net, char *filename, int start, int cutoff)
{
#ifdef GPU
    if(net->gpu_index >= 0){
        cuda_set_device(net->gpu_index);
    }
#endif
    fprintf(stderr, "Loading weights from %s...", filename);
    fflush(stdout);
    FILE *fp = fopen(filename, "rb");
    if(!fp) file_error(filename);

    int major;
    int minor;
    int revision;
    fread(&major, sizeof(int), 1, fp);
    fread(&minor, sizeof(int), 1, fp);
    fread(&revision, sizeof(int), 1, fp);
    if ((major*10 + minor) >= 2 && major < 1000 && minor < 1000){
        fread(net->seen, sizeof(size_t), 1, fp);
    } else {
        int iseen = 0;
        fread(&iseen, sizeof(int), 1, fp);
        *net->seen = iseen;
    }
    int transpose = (major > 1000) || (minor > 1000);

    int i;
    for(i = start; i < net->n && i < cutoff; ++i){
        layer l = net->layers[i];
        if (l.dontload) continue;
        if(l.type == CONVOLUTIONAL || l.type == DECONVOLUTIONAL){
            load_convolutional_weights(l, fp);
        }
        if(l.type == CONNECTED){
            load_connected_weights(l, fp, transpose);
        }
        if(l.type == BATCHNORM){
            load_batchnorm_weights(l, fp);
        }
        if(l.type == LAYERNORM){
            load_layernorm_weights(l, fp);
        }
        if(l.type == CRNN){
            load_convolutional_weights(*(l.input_layer), fp);
            load_convolutional_weights(*(l.self_layer), fp);
            load_convolutional_weights(*(l.output_layer), fp);
        }
        if(l.type == RNN){
            load_connected_weights(*(l.input_layer), fp, transpose);
            load_connected_weights(*(l.self_layer), fp, transpose);
            load_connected_weights(*(l.output_layer), fp, transpose);
        }
        if (l.type == LSTM) {
            load_connected_weights(*(l.wi), fp, transpose);
            load_connected_weights(*(l.wf), fp, transpose);
            load_connected_weights(*(l.wo), fp, transpose);
            load_connected_weights(*(l.wg), fp, transpose);
            load_connected_weights(*(l.ui), fp, transpose);
            load_connected_weights(*(l.uf), fp, transpose);
            load_connected_weights(*(l.uo), fp, transpose);
            load_connected_weights(*(l.ug), fp, transpose);
        }
        if (l.type == GRU) {
            if(1){
                load_connected_weights(*(l.wz), fp, transpose);
                load_connected_weights(*(l.wr), fp, transpose);
                load_connected_weights(*(l.wh), fp, transpose);
                load_connected_weights(*(l.uz), fp, transpose);
                load_connected_weights(*(l.ur), fp, transpose);
                load_connected_weights(*(l.uh), fp, transpose);
            }else{
                load_connected_weights(*(l.reset_layer), fp, transpose);
                load_connected_weights(*(l.update_layer), fp, transpose);
                load_connected_weights(*(l.state_layer), fp, transpose);
            }
        }
        if(l.type == LOCAL){
            int locations = l.out_w*l.out_h;
            int size = l.size*l.size*l.c*l.n*locations;
            fread(l.biases, sizeof(float), l.outputs, fp);
            fread(l.weights, sizeof(float), size, fp);
#ifdef GPU
            if(gpu_index >= 0){
                push_local_layer(l);
            }
#endif
        }
        if(l.type == EMBED){
            // one tensor (vocab x embed), the order layer_tensors lists it
            fread(l.weights, sizeof(float), l.nweights, fp);
#ifdef GPU
            if(gpu_index >= 0){
                push_embedding_layer(l);
            }
#endif
        }
        if(l.type == ATTENTION){
            // qkv weights then out weights, contiguous in l.weights
            fread(l.weights, sizeof(float), l.nweights, fp);
#ifdef GPU
            if(gpu_index >= 0){
                push_attention_layer(l);
            }
#endif
        }
    }
    fprintf(stderr, "Done!\n");
    fclose(fp);
    ema_reset(net);
}

void load_weights(network *net, char *filename)
{
    load_weights_upto(net, filename, 0, net->n);
}

