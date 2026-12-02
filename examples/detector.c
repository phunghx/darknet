#include "darknet.h"
#include "map.h"
#include "proto_layer.h"
#include "ayolo_data.h"
#include "ayolo_train.h"
#include "option_list.h"

#include <errno.h>
#include <stdarg.h>
#include <sys/stat.h>

static int coco_ids[] = {1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90};


void train_detector(char *datacfg, char *cfgfile, char *weightfile, int *gpus, int ngpus, int clear)
{
    list *options = read_data_cfg(datacfg);
    char *train_images = option_find_str(options, "train", "data/train.list");
    char *backup_directory = option_find_str(options, "backup", "/backup/");

    srand(time(0));
    char *base = basecfg(cfgfile);
    printf("%s\n", base);
    float avg_loss = -1;
    network **nets = calloc(ngpus, sizeof(network));

    srand(time(0));
    int seed = rand();
    int i;
    for(i = 0; i < ngpus; ++i){
        srand(seed);
#ifdef GPU
        cuda_set_device(gpus[i]);
#endif
        nets[i] = load_network(cfgfile, weightfile, clear);
        nets[i]->learning_rate *= ngpus;
    }
    srand(time(0));
    network *net = nets[0];

    int imgs = net->batch * net->subdivisions * ngpus;
    printf("Learning Rate: %g, Momentum: %g, Decay: %g\n", net->learning_rate, net->momentum, net->decay);
    data train, buffer;

    layer l = net->layers[net->n - 1];

    int classes = l.classes;
    float jitter = l.jitter;

    list *plist = get_paths(train_images);
    //int N = plist->size;
    char **paths = (char **)list_to_array(plist);

    load_args args = get_base_args(net);
    args.coords = l.coords;
    args.paths = paths;
    args.n = imgs;
    args.m = plist->size;
    args.classes = classes;
    args.jitter = jitter;
    args.num_boxes = l.max_boxes;
    args.d = &buffer;
    args.type = DETECTION_DATA;
    //args.type = INSTANCE_DATA;
    args.threads = 64;

    pthread_t load_thread = load_data(args);
    double time;
    int count = 0;
    //while(i*imgs < N*120){
    while(get_current_batch(net) < net->max_batches){
        if(l.random && count++%10 == 0){
            printf("Resizing\n");
            int dim = (rand() % 10 + 10) * 32;
            if (get_current_batch(net)+200 > net->max_batches) dim = 608;
            //int dim = (rand() % 4 + 16) * 32;
            printf("%d\n", dim);
            args.w = dim;
            args.h = dim;

            pthread_join(load_thread, 0);
            train = buffer;
            free_data(train);
            load_thread = load_data(args);

            #pragma omp parallel for
            for(i = 0; i < ngpus; ++i){
                resize_network(nets[i], dim, dim);
            }
            net = nets[0];
        }
        time=what_time_is_it_now();
        pthread_join(load_thread, 0);
        train = buffer;
        load_thread = load_data(args);

        /*
           int k;
           for(k = 0; k < l.max_boxes; ++k){
           box b = float_to_box(train.y.vals[10] + 1 + k*5);
           if(!b.x) break;
           printf("loaded: %f %f %f %f\n", b.x, b.y, b.w, b.h);
           }
         */
        /*
           int zz;
           for(zz = 0; zz < train.X.cols; ++zz){
           image im = float_to_image(net->w, net->h, 3, train.X.vals[zz]);
           int k;
           for(k = 0; k < l.max_boxes; ++k){
           box b = float_to_box(train.y.vals[zz] + k*5, 1);
           printf("%f %f %f %f\n", b.x, b.y, b.w, b.h);
           draw_bbox(im, b, 1, 1,0,0);
           }
           show_image(im, "truth11");
           cvWaitKey(0);
           save_image(im, "truth11");
           }
         */

        printf("Loaded: %lf seconds\n", what_time_is_it_now()-time);

        time=what_time_is_it_now();
        float loss = 0;
#ifdef GPU
        if(ngpus == 1){
            loss = train_network(net, train);
        } else {
            loss = train_networks(nets, ngpus, train, 4);
        }
#else
        loss = train_network(net, train);
#endif
        if (avg_loss < 0) avg_loss = loss;
        avg_loss = avg_loss*.9 + loss*.1;

        i = get_current_batch(net);
        printf("%ld: %f, %f avg, %f rate, %lf seconds, %d images\n", get_current_batch(net), loss, avg_loss, get_current_rate(net), what_time_is_it_now()-time, i*imgs);
        if(i%100==0){
#ifdef GPU
            if(ngpus != 1) sync_nets(nets, ngpus, 0);
#endif
            char buff[256];
            sprintf(buff, "%s/%s.backup", backup_directory, base);
            save_weights(net, buff);
        }
        if(i%10000==0 || (i < 1000 && i%100 == 0)){
#ifdef GPU
            if(ngpus != 1) sync_nets(nets, ngpus, 0);
#endif
            char buff[256];
            sprintf(buff, "%s/%s_%d.weights", backup_directory, base, i);
            save_weights(net, buff);
        }
        free_data(train);
    }
#ifdef GPU
    if(ngpus != 1) sync_nets(nets, ngpus, 0);
#endif
    char buff[256];
    sprintf(buff, "%s/%s_final.weights", backup_directory, base);
    save_weights(net, buff);
}


static void print_cocos(FILE *fp, char *image_path, detection *dets, int num_boxes, int classes, int w, int h)
{
    int i, j;
    int image_id = coco_image_id_from_path(image_path);
    for(i = 0; i < num_boxes; ++i){
        float xmin = dets[i].bbox.x - dets[i].bbox.w/2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w/2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h/2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h/2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        float bx = xmin;
        float by = ymin;
        float bw = xmax - xmin;
        float bh = ymax - ymin;

        for(j = 0; j < classes; ++j){
            if (dets[i].prob[j]) fprintf(fp, "{\"image_id\":%d, \"category_id\":%d, \"bbox\":[%f, %f, %f, %f], \"score\":%f},\n", image_id, coco_ids[j], bx, by, bw, bh, dets[i].prob[j]);
        }
    }
}

// The COCO lines of `map` with iou_type = segm: print_cocos with a "segmentation" {"size": [h, w], "counts": RLE}
// after the box. At most maxdets lines per (image, class), the largest scores (a tie: the lower detection): a
// threshold of .005 leaves thousands of detections whose masks the evaluator never reads (its last maxDets is
// 100). The masks are made one detection at a time (detect_masks), only for a detection that has a line.
static void print_cocos_masks(FILE *fp, network *net, char *image_path, detection *dets, int num_boxes, int classes, int w, int h, int maxdets)
{
    int i, j, image_id = coco_image_id_from_path(image_path);
    unsigned char *keep = calloc((size_t)(num_boxes > 0 ? num_boxes : 1)*classes, 1);
    unsigned char *want = calloc(num_boxes > 0 ? num_boxes : 1, 1);
    char **counts = calloc(num_boxes > 0 ? num_boxes : 1, sizeof(char *));
    int *idx = malloc((size_t)(num_boxes > 0 ? num_boxes : 1)*sizeof(int));
    int *who = malloc((size_t)(num_boxes > 0 ? num_boxes : 1)*sizeof(int));
    double *score = malloc((size_t)(num_boxes > 0 ? num_boxes : 1)*sizeof(double));
    for(j = 0; j < classes; ++j){
        int n = 0, k;
        for(i = 0; i < num_boxes; ++i){
            if(!dets[i].prob[j]) continue;
            who[n] = i;
            score[n] = dets[i].prob[j];
            ++n;
        }
        map_sort_desc(score, n, idx);
        for(k = 0; k < n && k < maxdets; ++k){
            keep[(size_t)who[idx[k]]*classes + j] = 1;
            want[who[idx[k]]] = 1;
        }
    }
    if(detect_masks(net, dets, num_boxes, w, h, want, counts) < 0) error("valid: the network has no mask head");
    for(i = 0; i < num_boxes; ++i){
        float xmin = dets[i].bbox.x - dets[i].bbox.w/2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w/2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h/2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h/2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        float bx = xmin;
        float by = ymin;
        float bw = xmax - xmin;
        float bh = ymax - ymin;

        if(counts[i]){
            char *esc = mask_counts_escape(counts[i]);
            for(j = 0; j < classes; ++j){
                if (keep[(size_t)i*classes + j]) fprintf(fp, "{\"image_id\":%d, \"category_id\":%d, \"bbox\":[%f, %f, %f, %f], \"segmentation\":{\"size\":[%d, %d], \"counts\":\"%s\"}, \"score\":%f},\n", image_id, coco_ids[j], bx, by, bw, bh, h, w, esc, dets[i].prob[j]);
            }
            free(esc);
        } else {
            for(j = 0; j < classes; ++j){
                // no mask (the image has more than 2^31-1 pixels, or memory ran out): say so, the AP would shrink silently
                if (keep[(size_t)i*classes + j]) fprintf(stderr, "valid: image %d: a detection of category %d has no mask and is left out\n", image_id, coco_ids[j]);
            }
        }
        free(counts[i]);
    }
    free(keep);
    free(want);
    free(counts);
    free(idx);
    free(who);
    free(score);
}

void print_detector_detections(FILE **fps, char *id, detection *dets, int total, int classes, int w, int h)
{
    int i, j;
    for(i = 0; i < total; ++i){
        float xmin = dets[i].bbox.x - dets[i].bbox.w/2. + 1;
        float xmax = dets[i].bbox.x + dets[i].bbox.w/2. + 1;
        float ymin = dets[i].bbox.y - dets[i].bbox.h/2. + 1;
        float ymax = dets[i].bbox.y + dets[i].bbox.h/2. + 1;

        if (xmin < 1) xmin = 1;
        if (ymin < 1) ymin = 1;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        for(j = 0; j < classes; ++j){
            if (dets[i].prob[j]) fprintf(fps[j], "%s %f %f %f %f %f\n", id, dets[i].prob[j],
                    xmin, ymin, xmax, ymax);
        }
    }
}

void print_imagenet_detections(FILE *fp, int id, detection *dets, int total, int classes, int w, int h)
{
    int i, j;
    for(i = 0; i < total; ++i){
        float xmin = dets[i].bbox.x - dets[i].bbox.w/2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w/2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h/2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h/2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        for(j = 0; j < classes; ++j){
            int class = j;
            if (dets[i].prob[class]) fprintf(fp, "%d %d %f %f %f %f %f\n", id, j+1, dets[i].prob[class],
                    xmin, ymin, xmax, ymax);
        }
    }
}

void validate_detector_flip(char *datacfg, char *cfgfile, char *weightfile, char *outfile)
{
    int j;
    list *options = read_data_cfg(datacfg);
    char *valid_images = option_find_str(options, "valid", "data/train.list");
    char *name_list = option_find_str(options, "names", "data/names.list");
    char *prefix = option_find_str(options, "results", "results");
    char **names = get_labels(name_list);
    char *mapf = option_find_str(options, "map", 0);
    int *map = 0;
    if (mapf) map = read_map(mapf);

    network *net = load_network(cfgfile, weightfile, 0);
    set_batch_network(net, 2);
    fprintf(stderr, "Learning Rate: %g, Momentum: %g, Decay: %g\n", net->learning_rate, net->momentum, net->decay);
    srand(time(0));

    list *plist = get_paths(valid_images);
    char **paths = (char **)list_to_array(plist);

    layer l = net->layers[net->n-1];
    int classes = l.classes;

    char buff[1024];
    char *type = option_find_str(options, "eval", "voc");
    FILE *fp = 0;
    FILE **fps = 0;
    int coco = 0;
    int imagenet = 0;
    if(0==strcmp(type, "coco")){
        if(!outfile) outfile = "coco_results";
        snprintf(buff, 1024, "%s/%s.json", prefix, outfile);
        fp = fopen(buff, "w");
        fprintf(fp, "[\n");
        coco = 1;
    } else if(0==strcmp(type, "imagenet")){
        if(!outfile) outfile = "imagenet-detection";
        snprintf(buff, 1024, "%s/%s.txt", prefix, outfile);
        fp = fopen(buff, "w");
        imagenet = 1;
        classes = 200;
    } else {
        if(!outfile) outfile = "comp4_det_test_";
        fps = calloc(classes, sizeof(FILE *));
        for(j = 0; j < classes; ++j){
            snprintf(buff, 1024, "%s/%s%s.txt", prefix, outfile, names[j]);
            fps[j] = fopen(buff, "w");
        }
    }

    int m = plist->size;
    int i=0;
    int t;

    float thresh = .005;
    float nms = .45;

    int nthreads = 4;
    image *val = calloc(nthreads, sizeof(image));
    image *val_resized = calloc(nthreads, sizeof(image));
    image *buf = calloc(nthreads, sizeof(image));
    image *buf_resized = calloc(nthreads, sizeof(image));
    pthread_t *thr = calloc(nthreads, sizeof(pthread_t));

    image input = make_image(net->w, net->h, net->c*2);

    load_args args = {0};
    args.w = net->w;
    args.h = net->h;
    //args.type = IMAGE_DATA;
    args.type = LETTERBOX_DATA;

    for(t = 0; t < nthreads; ++t){
        args.path = paths[i+t];
        args.im = &buf[t];
        args.resized = &buf_resized[t];
        thr[t] = load_data_in_thread(args);
    }
    double start = what_time_is_it_now();
    for(i = nthreads; i < m+nthreads; i += nthreads){
        fprintf(stderr, "%d\n", i);
        for(t = 0; t < nthreads && i+t-nthreads < m; ++t){
            pthread_join(thr[t], 0);
            val[t] = buf[t];
            val_resized[t] = buf_resized[t];
        }
        for(t = 0; t < nthreads && i+t < m; ++t){
            args.path = paths[i+t];
            args.im = &buf[t];
            args.resized = &buf_resized[t];
            thr[t] = load_data_in_thread(args);
        }
        for(t = 0; t < nthreads && i+t-nthreads < m; ++t){
            char *path = paths[i+t-nthreads];
            char *id = basecfg(path);
            copy_cpu(net->w*net->h*net->c, val_resized[t].data, 1, input.data, 1);
            flip_image(val_resized[t]);
            copy_cpu(net->w*net->h*net->c, val_resized[t].data, 1, input.data + net->w*net->h*net->c, 1);

            network_predict(net, input.data);
            int w = val[t].w;
            int h = val[t].h;
            int num = 0;
            detection *dets = get_network_boxes(net, w, h, thresh, .5, map, 0, &num);
            if (nms) do_nms_sort(dets, num, classes, nms);
            if (coco){
                print_cocos(fp, path, dets, num, classes, w, h);
            } else if (imagenet){
                print_imagenet_detections(fp, i+t-nthreads+1, dets, num, classes, w, h);
            } else {
                print_detector_detections(fps, id, dets, num, classes, w, h);
            }
            free_detections(dets, num);
            free(id);
            free_image(val[t]);
            free_image(val_resized[t]);
        }
    }
    for(j = 0; j < classes; ++j){
        if(fps) fclose(fps[j]);
    }
    if(coco){
        fseek(fp, -2, SEEK_CUR); 
        fprintf(fp, "\n]\n");
        fclose(fp);
    }
    fprintf(stderr, "Total Detection Time: %f Seconds\n", what_time_is_it_now() - start);
}


// The inference loop of `valid` and `map`. coco_only: ignore the eval key and write the COCO JSON (the
// network must have 80 classes). masks: 0, or the most lines per (image, class) of a JSON that carries a mask
// with every detection (the network must have mask heads). Returns the path of the JSON (malloc'ed) when one
// was written, else 0.
static char *detector_valid_loop(char *datacfg, char *cfgfile, char *weightfile, char *outfile, int coco_only, int masks)
{
    int j;
    list *options = read_data_cfg(datacfg);
    char *valid_images = option_find_str(options, "valid", "data/train.list");
    char *name_list = option_find_str(options, "names", "data/names.list");
    char *prefix = option_find_str(options, "results", "results");
    char **names = get_labels(name_list);
    char *mapf = option_find_str(options, "map", 0);
    int *map = 0;
    if (mapf) map = read_map(mapf);

    network *net = load_network(cfgfile, weightfile, 0);
    set_batch_network(net, 1);
    fprintf(stderr, "Learning Rate: %g, Momentum: %g, Decay: %g\n", net->learning_rate, net->momentum, net->decay);
    srand(time(0));

    list *plist = get_paths(valid_images);
    char **paths = (char **)list_to_array(plist);

    layer l = net->layers[net->n-1];
    int classes = l.classes;
    if(coco_only && classes != 80){
        fprintf(stderr, "map: the network has %d classes, the COCO category table has 80\n", classes);
        return 0;
    }
    if(masks && l.mask_n <= 0){
        fprintf(stderr, "map: iou_type segm needs a network with mask heads\n");
        return 0;
    }

    char buff[1024];
    char *type = coco_only ? "coco" : option_find_str(options, "eval", "voc");
    FILE *fp = 0;
    FILE **fps = 0;
    int coco = 0;
    int imagenet = 0;
    if(0==strcmp(type, "coco")){
        if(!outfile) outfile = "coco_results";
        snprintf(buff, 1024, "%s/%s.json", prefix, outfile);
        fp = fopen(buff, "w");
        if(!fp){
            fprintf(stderr, "Couldn't open file: %s\n", buff);
            exit(1);
        }
        fprintf(fp, "[\n");
        coco = 1;
    } else if(0==strcmp(type, "imagenet")){
        if(!outfile) outfile = "imagenet-detection";
        snprintf(buff, 1024, "%s/%s.txt", prefix, outfile);
        fp = fopen(buff, "w");
        imagenet = 1;
        classes = 200;
    } else {
        if(!outfile) outfile = "comp4_det_test_";
        fps = calloc(classes, sizeof(FILE *));
        for(j = 0; j < classes; ++j){
            snprintf(buff, 1024, "%s/%s%s.txt", prefix, outfile, names[j]);
            fps[j] = fopen(buff, "w");
        }
    }


    int m = plist->size;
    int i=0;
    int t;

    float thresh = .005;
    float nms = .45;

    int nthreads = 4;
    image *val = calloc(nthreads, sizeof(image));
    image *val_resized = calloc(nthreads, sizeof(image));
    image *buf = calloc(nthreads, sizeof(image));
    image *buf_resized = calloc(nthreads, sizeof(image));
    pthread_t *thr = calloc(nthreads, sizeof(pthread_t));

    load_args args = {0};
    args.w = net->w;
    args.h = net->h;
    //args.type = IMAGE_DATA;
    args.type = LETTERBOX_DATA;

    for(t = 0; t < nthreads && t < m; ++t){   // t < m: a list of fewer than nthreads images must not read past it
        args.path = paths[i+t];
        args.im = &buf[t];
        args.resized = &buf_resized[t];
        thr[t] = load_data_in_thread(args);
    }
    double start = what_time_is_it_now();
    for(i = nthreads; i < m+nthreads; i += nthreads){
        fprintf(stderr, "%d\n", i);
        for(t = 0; t < nthreads && i+t-nthreads < m; ++t){
            pthread_join(thr[t], 0);
            val[t] = buf[t];
            val_resized[t] = buf_resized[t];
        }
        for(t = 0; t < nthreads && i+t < m; ++t){
            args.path = paths[i+t];
            args.im = &buf[t];
            args.resized = &buf_resized[t];
            thr[t] = load_data_in_thread(args);
        }
        for(t = 0; t < nthreads && i+t-nthreads < m; ++t){
            char *path = paths[i+t-nthreads];
            char *id = basecfg(path);
            float *X = val_resized[t].data;
            network_predict(net, X);
            int w = val[t].w;
            int h = val[t].h;
            int nboxes = 0;
            detection *dets = get_network_boxes(net, w, h, thresh, .5, map, 0, &nboxes);
            if (nms) do_nms_sort(dets, nboxes, classes, nms);
            if (coco && masks){
                print_cocos_masks(fp, net, path, dets, nboxes, classes, w, h, masks);
            } else if (coco){
                print_cocos(fp, path, dets, nboxes, classes, w, h);
            } else if (imagenet){
                print_imagenet_detections(fp, i+t-nthreads+1, dets, nboxes, classes, w, h);
            } else {
                print_detector_detections(fps, id, dets, nboxes, classes, w, h);
            }
            free_detections(dets, nboxes);
            free(id);
            free_image(val[t]);
            free_image(val_resized[t]);
        }
    }
    for(j = 0; j < classes; ++j){
        if(fps) fclose(fps[j]);
    }
    if(coco){
        if(ftell(fp) == 2){
            // no detection: "[\n" is all there is, and the fseek below would overwrite the '['
            fprintf(fp, "]\n");
        } else {
            fseek(fp, -2, SEEK_CUR); 
            fprintf(fp, "\n]\n");
        }
        fclose(fp);
    }
    fprintf(stderr, "Total Detection Time: %f Seconds\n", what_time_is_it_now() - start);
    return coco ? strdup(buff) : 0;
}

void validate_detector(char *datacfg, char *cfgfile, char *weightfile, char *outfile)
{
    free(detector_valid_loop(datacfg, cfgfile, weightfile, outfile, 0, 0));
}

// darknet detector map <data> <cfg> <weights> [-out name]: the loop of `valid` with eval=coco, then the AP
// against the ground truth named by the gt key of the data file (the TSV of tools/coco2tsv.py).
// iou_type = bbox (the default) or segm: segm writes a mask with every detection (mask_maxdets, default 100,
// lines per image and class) and evaluates masks; it needs a version 2 ground truth and a network with mask heads.
// Order: data file, gt key, iou_type, mask_maxdets (segm), TSV read and checked, TSV version (segm), network (segm: with
// mask heads), inference, evaluation: the cheap refusals first.
static void map_detector(char *datacfg, char *cfgfile, char *weightfile, char *outfile)
{
    char err[512];
    map_gt *gt = 0;
    char *json;
    FILE *probe = fopen(datacfg, "r");
    if(!probe){
        fprintf(stderr, "map: cannot open the data file %s\n", datacfg);
        exit(1);
    }
    fclose(probe);
    list *options = read_data_cfg(datacfg);
    char *gtpath = option_find_str(options, "gt", 0);
    if(!gtpath){
        fprintf(stderr, "map: %s has no gt key (the ground-truth TSV that tools/coco2tsv.py writes)\n", datacfg);
        exit(1);
    }
    char *iou_type = option_find_str(options, "iou_type", "bbox");
    int segm = 0, maxdets = 0;
    if(0 == strcmp(iou_type, "segm")){
        segm = 1;
    } else if(0 != strcmp(iou_type, "bbox")){
        fprintf(stderr, "map: iou_type %s must be bbox or segm\n", iou_type);
        exit(1);
    }
    if(segm){
        maxdets = option_find_int_quiet(options, "mask_maxdets", 100);
        if(maxdets < 1){
            fprintf(stderr, "map: mask_maxdets must be at least 1\n");
            exit(1);
        }
    }
    if(map_gt_read(gtpath, &gt, err, sizeof err)){
        fprintf(stderr, "%s\n", err);
        exit(1);
    }
    if(segm && map_gt_version(gt) < 2){
        fprintf(stderr, "map: iou_type segm needs a version 2 ground truth (tools/coco2tsv.py --segm)\n");
        map_gt_free(gt);
        exit(1);
    }
    json = detector_valid_loop(datacfg, cfgfile, weightfile, outfile, 1, maxdets);
    if(!json){
        map_gt_free(gt);
        exit(1);
    }
    if(segm ? map_run_ex(gt, json, MAP_SEGM, 0, stdout, err, sizeof err) : map_run(gt, json, 0, stdout, err, sizeof err)){
        fprintf(stderr, "%s\n", err);
        exit(1);
    }
    map_gt_free(gt);
    free(json);
}

// darknet detector mapjson <gt.tsv> <results.json> [bbox|segm] [raw]: evaluation only, no network and no GPU.
// After the two paths each word is bbox, segm or raw, once at most and in any order (no word: bbox; bbox with segm
// is a contradiction). A word given twice, any other word and any further word are a usage error (M2b ignored them). Exit 0; 1 on a
// refusal (message on stderr, nothing on stdout); 2 with a usage message on stderr.
// (An argument deleted by main's -i / -nogpu parsing leaves a NULL in argv.)
static void mapjson_command(int argc, char **argv)
{
    char err[512];
    map_gt *gt = 0;
    char *gtpath = argc > 3 ? argv[3] : 0;
    char *json = argc > 4 ? argv[4] : 0;
    int i, bad = 0, seen_bbox = 0, seen_segm = 0, raw = 0;
    for(i = 5; i < argc; ++i){
        if(!argv[i]) continue;
        if(0 == strcmp(argv[i], "raw") && !raw) raw = 1;
        else if(0 == strcmp(argv[i], "bbox") && !seen_bbox) seen_bbox = 1;
        else if(0 == strcmp(argv[i], "segm") && !seen_segm) seen_segm = 1;
        else bad = 1;
    }
    if(!gtpath || !json || bad || (seen_bbox && seen_segm)){
        fprintf(stderr, "usage: %s detector mapjson <gt.tsv> <results.json> [bbox|segm] [raw]\n", argv[0]);
        exit(2);
    }
    if(map_gt_read(gtpath, &gt, err, sizeof err)){
        fprintf(stderr, "%s\n", err);
        exit(1);
    }
    if(map_run_ex(gt, json, seen_segm ? MAP_SEGM : MAP_BBOX, raw, stdout, err, sizeof err)){
        fprintf(stderr, "%s\n", err);
        map_gt_free(gt);
        exit(1);
    }
    map_gt_free(gt);
    exit(0);
}

// darknet detector sample <data cfg> <net cfg> <n> <out dir> [-seed S]   (spec D25)
//
// Writes n augmented training samples of the train list of the data cfg as <out dir>/sample_%04d.png (W x H of the net): the image, the instance plane
// of row j blended .5 * pixel + .5 * colour_j (value j + 1; one plane pixel is 4 x 4 net pixels), then each row's box drawn with draw_bbox (width 2).
// The colour of row j is get_color(c, j % 12, 12). Data keys: train (the list), packed (the .ayl), classes and the augmentation keys of ayolo_params.
// The net: the last layer must be a [detect] (its max_boxes rows), a plane iff the net has a [proto] layer. Sample k uses ayolo_state(seed, k) (seed from
// -seed, default 1, a non-negative decimal) and p0 = below(state, m). Stdout: `sample K NAME mosaic=M rows=R objects=A outside=B filtered=C cut=D`, then
// per row `  J CLASS X Y W H`, at the end `wrote N samples to DIR`. Exit 0; 1 on a refusal (`sample: <message>` on stderr; a refusal found before the first
// sample leaves stdout empty); 2 with a usage message. Every file is probed with fopen first (file_error and load_image_stb exit with status 0).
// (An argument deleted by main's -i / -nogpu parsing and by find_char_arg leaves a NULL in argv: the positionals are the non-NULL ones.)
static void sample_refuse(const char *fmt, ...)
{
    va_list ap;
    fflush(stdout);
    fputs("sample: ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

static int sample_can_open(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void sample_command(int argc, char **argv)
{
    char *pos[8];
    int npos = 0, i, n, k, W, H, wp = 0, hp = 0, max, has_plane = 0, m, ni, nc, no, segm, data_classes, net_classes;
    char *seed_s = find_char_arg(argc, argv, "-seed", 0), *end;
    unsigned long long seed = 1;
    char *datacfg, *netcfg, *outdir, *train, *packed, *classes_s;
    list *options;
    network *net;
    layer last;
    ayolo_labels *L = 0;
    ayolo_params P;
    char err[512];
    list *plist;
    char **paths;
    struct stat sb;
    ayolo_source src;
    ayolo_paths store;
    float *plane = 0, *rows = 0;
    image im;
    for(i = 3; i < argc; ++i){
        if(!argv[i]) continue;
        if(npos < 8) pos[npos] = argv[i];
        ++npos;
    }
    if(npos != 4){
        fprintf(stderr, "usage: %s detector sample <data cfg> <net cfg> <n> <out dir> [-seed S]\n", argv[0]);
        exit(2);
    }
    datacfg = pos[0];
    netcfg = pos[1];
    outdir = pos[3];
    n = 0;
    {   // n: a decimal integer from 1 to 10000
        char *s = pos[2];
        long v;
        errno = 0;
        v = strtol(s, &end, 10);
        if(!s[0] || *end || errno || v < 1 || v > 10000) sample_refuse("n must be 1 to 10000");
        n = (int)v;
    }
    if(seed_s){   // a non-negative decimal integer
        size_t len = strlen(seed_s);
        size_t d;
        if(len == 0 || len > 19) sample_refuse("-seed must be a non-negative integer");
        for(d = 0; d < len; ++d) if(seed_s[d] < '0' || seed_s[d] > '9') sample_refuse("-seed must be a non-negative integer");
        seed = strtoull(seed_s, 0, 10);
    }
    if(strlen(outdir) > 200) sample_refuse("%s: the name of the output directory is over 200 bytes", outdir);
    if(stat(outdir, &sb) != 0 || !S_ISDIR(sb.st_mode)) sample_refuse("%s is not a directory", outdir);
    if(!sample_can_open(datacfg)) sample_refuse("cannot open %s", datacfg);
    options = read_data_cfg(datacfg);
    train = option_find_str(options, "train", 0);
    packed = option_find_str(options, "packed", 0);
    classes_s = option_find_str(options, "classes", 0);
    if(!train) sample_refuse("%s has no key train", datacfg);
    if(!packed) sample_refuse("%s has no key packed", datacfg);
    if(!classes_s) sample_refuse("%s has no key classes", datacfg);
    data_classes = atoi(classes_s);
    if(!sample_can_open(netcfg)) sample_refuse("cannot open %s", netcfg);
    if(!sample_can_open(train)) sample_refuse("cannot open %s", train);
    if(!sample_can_open(packed)) sample_refuse("cannot open %s", packed);
    // everything that does not need the net comes first: parse_network_cfg prints its layer table to stderr
    if(ayolo_labels_read(packed, &L, err, sizeof err)) sample_refuse("%s", err);
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    if(ayolo_params_read(options, &P, err, sizeof err)) sample_refuse("%s", err);
    plist = get_paths(train);
    paths = (char **)list_to_array(plist);
    m = plist->size;
    if(m <= 0) sample_refuse("the list %s holds no image", train);
    for(i = 0; i < m; ++i){
        const char *b = strrchr(paths[i], '/');
        if(ayolo_labels_find(L, b ? b + 1 : paths[i]) < 0) sample_refuse("%s is not in the packed file", paths[i]);
    }
    net = parse_network_cfg(netcfg);
    last = net->layers[net->n - 1];
    if(last.type != DETECT) sample_refuse("the last layer is not a [detect] head");
    max = last.max_boxes;
    net_classes = last.classes;
    W = net->w;
    H = net->h;
    for(i = 0; i < net->n; ++i) if(net->layers[i].type == PROTO) has_plane = 1;
    if(data_classes != nc || data_classes != net_classes) sample_refuse("classes: data %d, packed file %d, net %d", data_classes, nc, net_classes);
    if(has_plane && !segm) sample_refuse("the net has a plane, the packed file has no polygons");
    if(P.mosaic > 0 && (W != H || (W & 1))) sample_refuse("mosaic needs a square net of even side, this one is %dx%d", W, H);
    if(has_plane){
        if(mask_plane_size(W, H, &wp, &hp)) sample_refuse("the net size %dx%d is not a multiple of 4, the plane needs it", W, H);
    }
    if(net->truths != 5*max + (has_plane ? wp*hp : 0)) sample_refuse("the net reads %d truth floats per image, a sample has %d", net->truths, 5*max + (has_plane ? wp*hp : 0));
    ayolo_source_paths(&src, &store, L, paths, m);
    im = make_image(W, H, 3);
    rows = calloc((size_t)(max > 0 ? 5*max : 1), sizeof(float));
    if(has_plane) plane = calloc((size_t)wp*hp, sizeof(float));
    for(k = 0; k < n; ++k){
        uint64_t st = ayolo_state(seed, (uint64_t)k);
        int p0 = ayolo_below(&st, m), j;
        ayolo_stats stats;
        const char *name = paths[p0], *b;
        char out[512];
        b = strrchr(name, '/');
        if(ayolo_sample(L, &src, p0, W, H, &P, &st, max, im.data, rows, plane, &stats, err, sizeof err)) sample_refuse("%s", err);
        if(plane){   // the plane pixels of row j: .5 * pixel + .5 * colour_j
            int px, py, c;
            for(py = 0; py < H; ++py){
                for(px = 0; px < W; ++px){
                    int v = (int)plane[(py/4)*wp + px/4];
                    if(v < 1 || v > stats.kept) continue;
                    for(c = 0; c < 3; ++c){
                        float *d = im.data + ((size_t)c*H + py)*W + px;
                        *d = .5f*(*d) + .5f*get_color(c, (v - 1) % 12, 12);
                    }
                }
            }
        }
        for(j = 0; j < stats.kept; ++j){
            box bb;
            bb.x = rows[5*j];
            bb.y = rows[5*j + 1];
            bb.w = rows[5*j + 2];
            bb.h = rows[5*j + 3];
            draw_bbox(im, bb, 2, get_color(0, j % 12, 12), get_color(1, j % 12, 12), get_color(2, j % 12, 12));
        }
        snprintf(out, sizeof out, "%s/sample_%04d", outdir, k);
        save_image_options(im, out, PNG, 0);
        strcat(out, ".png");
        if(!sample_can_open(out)) sample_refuse("cannot write %s", out);
        printf("sample %d %s mosaic=%d rows=%d objects=%d outside=%d filtered=%d cut=%d\n", k, b ? b + 1 : name, stats.mosaic, stats.kept, stats.objects, stats.outside, stats.filtered, stats.cut);
        for(j = 0; j < stats.kept; ++j) printf("  %d %d %.6f %.6f %.6f %.6f\n", j, (int)rows[5*j + 4], rows[5*j], rows[5*j + 1], rows[5*j + 2], rows[5*j + 3]);
        fflush(stdout);
    }
    printf("wrote %d samples to %s\n", n, outdir);
    exit(0);
}


// The positional arguments from argv[first] on, at most max of them: the non-NULL ones (find_arg and find_char_arg leave NULLs).
// Returns their number.
static int positionals(int argc, char **argv, int first, char **pos, int max)
{
    int i, n = 0;
    for(i = first; i < argc; ++i){
        if(!argv[i]) continue;
        if(n < max) pos[n] = argv[i];
        ++n;
    }
    return n;
}

// darknet detector check <data cfg>: the pre-flight of a packed data cfg (M2d2 spec D22, ayolo_check). Exit 0, 1 or 2 (usage).
static void check_command(int argc, char **argv)
{
    char *pos[2];
    if(positionals(argc, argv, 3, pos, 2) != 1){
        fprintf(stderr, "usage: %s detector check <data cfg>\n", argv[0]);
        exit(2);
    }
    exit(ayolo_check(pos[0], stdout, stderr));
}

static void bench_number(const char *what, const char *s, long lo, long hi, long *v)
{
    if(ayt_parse_int(s, lo, hi, v)){
        fprintf(stderr, "bench: %s must be an integer from %ld to %ld\n", what, lo, hi);
        exit(1);
    }
}

// darknet detector bench <data cfg> <net cfg> <steps> [-warmup W] [-loader T,T,...] [-epoch_images N] (M2d2 spec D27, ayolo_bench)
static void bench_command(int argc, char **argv)
{
    char *warmup_s = find_char_arg(argc, argv, "-warmup", 0);
    char *loader = find_char_arg(argc, argv, "-loader", 0);
    char *epoch_s = find_char_arg(argc, argv, "-epoch_images", 0);
    char *pos[4];
    long steps = 0, warmup = 2, epoch_images = 118287;
    if(positionals(argc, argv, 3, pos, 4) != 3){
        fprintf(stderr, "usage: %s detector bench <data cfg> <net cfg> <steps> [-warmup W] [-loader T,T,...] [-epoch_images N]\n", argv[0]);
        exit(2);
    }
    bench_number("steps", pos[2], 1, 1000000000, &steps);
    if(warmup_s) bench_number("-warmup", warmup_s, 0, 1000000000, &warmup);
    if(epoch_s) bench_number("-epoch_images", epoch_s, 1, 2147483647, &epoch_images);
    exit(ayolo_bench(pos[0], pos[1], steps, warmup, loader, epoch_images, gpu_index, stdout));
}

// darknet detector train with a data cfg that holds `packed`: the packed driver (M2d2 spec D19, ayolo_train), which does not return.
// Returns for every other data cfg, with argv untouched, and train_detector runs as before (-resume and -steps are options of the packed
// driver only). The options are taken from a copy of argv.
static void packed_train_command(int argc, char **argv)
{
    char **args = malloc((size_t)argc*sizeof *args);
    char *steps_s, *gpu_list, *pos[4];
    int resume, steps_alone, npos, clear, gpu = gpu_index;
    long steps = 0, g = 0;
    list *options = 0;
    FILE *f = 0;
    if(!args) error("out of memory");
    memcpy(args, argv, (size_t)argc*sizeof *args);
    resume = find_arg(argc, args, "-resume");
    steps_s = find_char_arg(argc, args, "-steps", 0);
    steps_alone = find_arg(argc, args, "-steps");
    npos = positionals(argc, args, 3, pos, 4);
    if(npos > 0) f = fopen(pos[0], "r");
    if(f){
        fclose(f);
        options = read_data_cfg(pos[0]);
    }
    if(!options || !option_find(options, "packed")){
        free(args);
        return;
    }
    gpu_list = find_char_arg(argc, args, "-gpus", 0);
    clear = find_arg(argc, args, "-clear");
    npos = positionals(argc, args, 3, pos, 4);
    if(npos < 2 || npos > 3){
        fprintf(stderr, "usage: %s detector train <data cfg> <net cfg> [weights] [-resume] [-clear] [-steps N] [-gpus I] [-i I | -nogpu]\n", argv[0]);
        exit(2);
    }
    if(gpu_list){
        if(ayt_parse_int(gpu_list, 0, 1023, &g)){
            fprintf(stderr, "train: -gpus takes one GPU index, the packed driver trains on one GPU (-gpus %s)\n", gpu_list);
            exit(1);
        }
        gpu = (int)g;
    }
    if(steps_alone || (steps_s && ayt_parse_int(steps_s, 1, 2147483647, &steps))){
        fprintf(stderr, "train: -steps must be an integer from 1 to 2147483647\n");
        exit(1);
    }
    exit(ayolo_train(pos[0], pos[1], npos > 2 ? pos[2] : 0, gpu, resume, clear, steps, argv[0]));
}

void validate_detector_recall(char *cfgfile, char *weightfile)
{
    network *net = load_network(cfgfile, weightfile, 0);
    set_batch_network(net, 1);
    fprintf(stderr, "Learning Rate: %g, Momentum: %g, Decay: %g\n", net->learning_rate, net->momentum, net->decay);
    srand(time(0));

    list *plist = get_paths("data/coco_val_5k.list");
    char **paths = (char **)list_to_array(plist);

    layer l = net->layers[net->n-1];

    int j, k;

    int m = plist->size;
    int i=0;

    float thresh = .001;
    float iou_thresh = .5;
    float nms = .4;

    int total = 0;
    int correct = 0;
    int proposals = 0;
    float avg_iou = 0;

    for(i = 0; i < m; ++i){
        char *path = paths[i];
        image orig = load_image_color(path, 0, 0);
        image sized = resize_image(orig, net->w, net->h);
        char *id = basecfg(path);
        network_predict(net, sized.data);
        int nboxes = 0;
        detection *dets = get_network_boxes(net, sized.w, sized.h, thresh, .5, 0, 1, &nboxes);
        if (nms) do_nms_obj(dets, nboxes, 1, nms);

        char labelpath[4096];
        find_replace(path, "images", "labels", labelpath);
        find_replace(labelpath, "JPEGImages", "labels", labelpath);
        find_replace(labelpath, ".jpg", ".txt", labelpath);
        find_replace(labelpath, ".JPEG", ".txt", labelpath);

        int num_labels = 0;
        box_label *truth = read_boxes(labelpath, &num_labels);
        for(k = 0; k < nboxes; ++k){
            if(dets[k].objectness > thresh){
                ++proposals;
            }
        }
        for (j = 0; j < num_labels; ++j) {
            ++total;
            box t = {truth[j].x, truth[j].y, truth[j].w, truth[j].h};
            float best_iou = 0;
            for(k = 0; k < l.w*l.h*l.n; ++k){
                float iou = box_iou(dets[k].bbox, t);
                if(dets[k].objectness > thresh && iou > best_iou){
                    best_iou = iou;
                }
            }
            avg_iou += best_iou;
            if(best_iou > iou_thresh){
                ++correct;
            }
        }

        fprintf(stderr, "%5d %5d %5d\tRPs/Img: %.2f\tIOU: %.2f%%\tRecall:%.2f%%\n", i, correct, total, (float)proposals/(i+1), avg_iou*100/total, 100.*correct/total);
        free(id);
        free_image(orig);
        free_image(sized);
    }
}


void test_detector(char *datacfg, char *cfgfile, char *weightfile, char *filename, float thresh, float hier_thresh, char *outfile, int fullscreen)
{
    list *options = read_data_cfg(datacfg);
    char *name_list = option_find_str(options, "names", "data/names.list");
    char **names = get_labels(name_list);

    image **alphabet = load_alphabet();
    network *net = load_network(cfgfile, weightfile, 0);
    set_batch_network(net, 1);
    srand(2222222);
    double time;
    char buff[256];
    char *input = buff;
    float nms=.45;
    while(1){
        if(filename){
            strncpy(input, filename, 256);
        } else {
            printf("Enter Image Path: ");
            fflush(stdout);
            input = fgets(input, 256, stdin);
            if(!input) return;
            strtok(input, "\n");
        }
        image im = load_image_color(input,0,0);
        image sized = letterbox_image(im, net->w, net->h);
        //image sized = resize_image(im, net->w, net->h);
        //image sized2 = resize_max(im, net->w);
        //image sized = crop_image(sized2, -((net->w - sized2.w)/2), -((net->h - sized2.h)/2), net->w, net->h);
        //resize_network(net, sized.w, sized.h);
        layer l = net->layers[net->n-1];


        float *X = sized.data;
        time=what_time_is_it_now();
        network_predict(net, X);
        printf("%s: Predicted in %f seconds.\n", input, what_time_is_it_now()-time);
        int nboxes = 0;
        detection *dets = get_network_boxes(net, im.w, im.h, thresh, hier_thresh, 0, 1, &nboxes);
        //printf("%d\n", nboxes);
        //if (nms) do_nms_obj(boxes, probs, l.w*l.h*l.n, l.classes, nms);
        if (nms) do_nms_sort(dets, nboxes, l.classes, nms);
        draw_detections(im, dets, nboxes, thresh, names, alphabet, l.classes);
        free_detections(dets, nboxes);
        if(outfile){
            save_image(im, outfile);
        }
        else{
            save_image(im, "predictions");
#ifdef OPENCV
            make_window("predictions", 512, 512, 0);
            show_image(im, "predictions", 0);
#endif
        }

        free_image(im);
        free_image(sized);
        if (filename) break;
    }
}

/*
void censor_detector(char *datacfg, char *cfgfile, char *weightfile, int cam_index, const char *filename, int class, float thresh, int skip)
{
#ifdef OPENCV
    char *base = basecfg(cfgfile);
    network *net = load_network(cfgfile, weightfile, 0);
    set_batch_network(net, 1);

    srand(2222222);
    CvCapture * cap;

    int w = 1280;
    int h = 720;

    if(filename){
        cap = cvCaptureFromFile(filename);
    }else{
        cap = cvCaptureFromCAM(cam_index);
    }

    if(w){
        cvSetCaptureProperty(cap, CV_CAP_PROP_FRAME_WIDTH, w);
    }
    if(h){
        cvSetCaptureProperty(cap, CV_CAP_PROP_FRAME_HEIGHT, h);
    }

    if(!cap) error("Couldn't connect to webcam.\n");
    cvNamedWindow(base, CV_WINDOW_NORMAL); 
    cvResizeWindow(base, 512, 512);
    float fps = 0;
    int i;
    float nms = .45;

    while(1){
        image in = get_image_from_stream(cap);
        //image in_s = resize_image(in, net->w, net->h);
        image in_s = letterbox_image(in, net->w, net->h);
        layer l = net->layers[net->n-1];

        float *X = in_s.data;
        network_predict(net, X);
        int nboxes = 0;
        detection *dets = get_network_boxes(net, in.w, in.h, thresh, 0, 0, 0, &nboxes);
        //if (nms) do_nms_obj(boxes, probs, l.w*l.h*l.n, l.classes, nms);
        if (nms) do_nms_sort(dets, nboxes, l.classes, nms);

        for(i = 0; i < nboxes; ++i){
            if(dets[i].prob[class] > thresh){
                box b = dets[i].bbox;
                int left  = b.x-b.w/2.;
                int top   = b.y-b.h/2.;
                censor_image(in, left, top, b.w, b.h);
            }
        }
        show_image(in, base);
        cvWaitKey(10);
        free_detections(dets, nboxes);


        free_image(in_s);
        free_image(in);


        float curr = 0;
        fps = .9*fps + .1*curr;
        for(i = 0; i < skip; ++i){
            image in = get_image_from_stream(cap);
            free_image(in);
        }
    }
    #endif
}

void extract_detector(char *datacfg, char *cfgfile, char *weightfile, int cam_index, const char *filename, int class, float thresh, int skip)
{
#ifdef OPENCV
    char *base = basecfg(cfgfile);
    network *net = load_network(cfgfile, weightfile, 0);
    set_batch_network(net, 1);

    srand(2222222);
    CvCapture * cap;

    int w = 1280;
    int h = 720;

    if(filename){
        cap = cvCaptureFromFile(filename);
    }else{
        cap = cvCaptureFromCAM(cam_index);
    }

    if(w){
        cvSetCaptureProperty(cap, CV_CAP_PROP_FRAME_WIDTH, w);
    }
    if(h){
        cvSetCaptureProperty(cap, CV_CAP_PROP_FRAME_HEIGHT, h);
    }

    if(!cap) error("Couldn't connect to webcam.\n");
    cvNamedWindow(base, CV_WINDOW_NORMAL); 
    cvResizeWindow(base, 512, 512);
    float fps = 0;
    int i;
    int count = 0;
    float nms = .45;

    while(1){
        image in = get_image_from_stream(cap);
        //image in_s = resize_image(in, net->w, net->h);
        image in_s = letterbox_image(in, net->w, net->h);
        layer l = net->layers[net->n-1];

        show_image(in, base);

        int nboxes = 0;
        float *X = in_s.data;
        network_predict(net, X);
        detection *dets = get_network_boxes(net, in.w, in.h, thresh, 0, 0, 1, &nboxes);
        //if (nms) do_nms_obj(boxes, probs, l.w*l.h*l.n, l.classes, nms);
        if (nms) do_nms_sort(dets, nboxes, l.classes, nms);

        for(i = 0; i < nboxes; ++i){
            if(dets[i].prob[class] > thresh){
                box b = dets[i].bbox;
                int size = b.w*in.w > b.h*in.h ? b.w*in.w : b.h*in.h;
                int dx  = b.x*in.w-size/2.;
                int dy  = b.y*in.h-size/2.;
                image bim = crop_image(in, dx, dy, size, size);
                char buff[2048];
                sprintf(buff, "results/extract/%07d", count);
                ++count;
                save_image(bim, buff);
                free_image(bim);
            }
        }
        free_detections(dets, nboxes);


        free_image(in_s);
        free_image(in);


        float curr = 0;
        fps = .9*fps + .1*curr;
        for(i = 0; i < skip; ++i){
            image in = get_image_from_stream(cap);
            free_image(in);
        }
    }
    #endif
}
*/

/*
void network_detect(network *net, image im, float thresh, float hier_thresh, float nms, detection *dets)
{
    network_predict_image(net, im);
    layer l = net->layers[net->n-1];
    int nboxes = num_boxes(net);
    fill_network_boxes(net, im.w, im.h, thresh, hier_thresh, 0, 0, dets);
    if (nms) do_nms_sort(dets, nboxes, l.classes, nms);
}
*/

void run_detector(int argc, char **argv)
{
    char *prefix = find_char_arg(argc, argv, "-prefix", 0);
    float thresh = find_float_arg(argc, argv, "-thresh", .5);
    float hier_thresh = find_float_arg(argc, argv, "-hier", .5);
    int cam_index = find_int_arg(argc, argv, "-c", 0);
    int frame_skip = find_int_arg(argc, argv, "-s", 0);
    int avg = find_int_arg(argc, argv, "-avg", 3);
    if(argc > 2 && argv[2] && 0==strcmp(argv[2], "mapjson")) mapjson_command(argc, argv);
    if(argc > 2 && argv[2] && 0==strcmp(argv[2], "sample")) sample_command(argc, argv);
    if(argc > 2 && argv[2] && 0==strcmp(argv[2], "check")) check_command(argc, argv);
    if(argc > 2 && argv[2] && 0==strcmp(argv[2], "bench")) bench_command(argc, argv);
    if(argc > 3 && argv[2] && 0==strcmp(argv[2], "train")) packed_train_command(argc, argv);
    if(argc < 4){
        if(argc > 2 && argv[2] && 0==strcmp(argv[2], "map")){
            fprintf(stderr, "usage: %s %s map <data> <cfg> <weights> [-out name]\n", argv[0], argv[1]);
            exit(2);
        }
        fprintf(stderr, "usage: %s %s [train/test/valid] [cfg] [weights (optional)]\n", argv[0], argv[1]);
        return;
    }
    char *gpu_list = find_char_arg(argc, argv, "-gpus", 0);
    char *outfile = find_char_arg(argc, argv, "-out", 0);
    int *gpus = 0;
    int gpu = 0;
    int ngpus = 0;
    if(gpu_list){
        printf("%s\n", gpu_list);
        int len = strlen(gpu_list);
        ngpus = 1;
        int i;
        for(i = 0; i < len; ++i){
            if (gpu_list[i] == ',') ++ngpus;
        }
        gpus = calloc(ngpus, sizeof(int));
        for(i = 0; i < ngpus; ++i){
            gpus[i] = atoi(gpu_list);
            gpu_list = strchr(gpu_list, ',')+1;
        }
    } else {
        gpu = gpu_index;
        gpus = &gpu;
        ngpus = 1;
    }

    int clear = find_arg(argc, argv, "-clear");
    int fullscreen = find_arg(argc, argv, "-fullscreen");
    int width = find_int_arg(argc, argv, "-w", 0);
    int height = find_int_arg(argc, argv, "-h", 0);
    int fps = find_int_arg(argc, argv, "-fps", 0);
    //int class = find_int_arg(argc, argv, "-class", 0);

    char *datacfg = argv[3];
    char *cfg = argv[4];
    char *weights = (argc > 5) ? argv[5] : 0;
    char *filename = (argc > 6) ? argv[6]: 0;
    if(0==strcmp(argv[2], "test")) test_detector(datacfg, cfg, weights, filename, thresh, hier_thresh, outfile, fullscreen);
    else if(0==strcmp(argv[2], "train")) train_detector(datacfg, cfg, weights, gpus, ngpus, clear);
    else if(0==strcmp(argv[2], "valid")) validate_detector(datacfg, cfg, weights, outfile);
    else if(0==strcmp(argv[2], "map")){
        if(!cfg){
            fprintf(stderr, "usage: %s %s map <data> <cfg> <weights> [-out name]\n", argv[0], argv[1]);
            exit(2);
        }
        map_detector(datacfg, cfg, weights, outfile);
    }
    else if(0==strcmp(argv[2], "valid2")) validate_detector_flip(datacfg, cfg, weights, outfile);
    else if(0==strcmp(argv[2], "recall")) validate_detector_recall(cfg, weights);
    else if(0==strcmp(argv[2], "demo")) {
        list *options = read_data_cfg(datacfg);
        int classes = option_find_int(options, "classes", 20);
        char *name_list = option_find_str(options, "names", "data/names.list");
        char **names = get_labels(name_list);
        demo(cfg, weights, thresh, cam_index, filename, names, classes, frame_skip, prefix, avg, hier_thresh, width, height, fps, fullscreen);
    }
    //else if(0==strcmp(argv[2], "extract")) extract_detector(datacfg, cfg, weights, cam_index, filename, class, thresh, frame_skip);
    //else if(0==strcmp(argv[2], "censor")) censor_detector(datacfg, cfg, weights, cam_index, filename, class, thresh, frame_skip);
}
