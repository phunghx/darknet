#!/usr/bin/env python3
"""pycocotools' mask AP of a detections file written by `darknet detector map` with iou_type = segm.

    check_mask_json.py <gt_coco.json> <dets.json>

Run it with the evaluation venv, isolated: /Volumes/family/Research/YOLO-data/venv-eval/bin/python -I
(Mac only: no Python runs on the GPU servers).

<gt_coco.json> is a COCO ground-truth file (images, categories, annotations with a polygon or RLE segmentation) and
<dets.json> the list `darknet detector map` wrote: {"image_id", "category_id", "bbox", "segmentation": {"size", "counts"},
"score"} per line. The 12 numbers of COCOeval(..., 'segm').stats are printed one per line with 17 significant digits, the
format of `darknet detector mapjson <gt.tsv> <dets.json> segm raw`, so that

    $PY tools/check_mask_json.py obj/maskcli_gt.json obj/maskcli_dets.json > obj/py.txt
    ./darknet detector mapjson obj/maskcli_gt.tsv obj/maskcli_dets.json segm raw > obj/c.txt
    paste obj/py.txt obj/c.txt | awk 'BEGIN {m = 0} {d = $1 - $2; if (d < 0) d = -d; if (d > m) m = d} END {print "max difference", m}'

compares them (tests/maskcli.c leaves the three input files in obj/). The detections carry a bbox, so pycocotools reads them
in box mode (the area of a detection is its box's), as for every Detectron-style file; the C evaluator does the same.
"""
import contextlib
import io
import json
import sys


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("usage: check_mask_json.py <gt_coco.json> <dets.json>\n")
        return 2
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        cgt = COCO(argv[1])
        with open(argv[2]) as f:
            dets = json.load(f)
        if dets:
            cdt = cgt.loadRes(dets)
        else:   # loadRes raises IndexError on an empty list: an empty COCO object is what an empty file means
            cdt = COCO()
            cdt.dataset = {"images": list(cgt.dataset["images"]), "categories": list(cgt.dataset["categories"]), "annotations": []}
            cdt.createIndex()
        ev = COCOeval(cgt, cdt, "segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    for x in ev.stats:
        print("%.17g" % float(x))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
