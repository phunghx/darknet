#!/usr/bin/env python3
"""The packed COCO val2017 labels of tools/coco2darknet.py and pycocotools' answers for them (the data of tests/ayreal.c).

    gen_ay_real.py <YOLO_DATA>

Run it with the evaluation venv, isolated: /Volumes/family/Research/YOLO-data/venv-eval/bin/python -I -B

Reads <YOLO_DATA>/coco/annotations/instances_val2017.json and writes <YOLO_DATA>/coco/darknet_val/ (outside the repository, never committed):

    val.ayl         the converter (tools/coco2darknet.py --segm, run as a subprocess) on the JSON
    convert.out     the nine counts the converter printed
    expected.txt    pycocotools' numbers and 3000 sampled objects:
                      images <TAB> n                      the image count
                      images_with_annotations <TAB> n     images with at least one annotation (crowd or not)
                      annotations_noncrowd <TAB> n        len(coco.getAnnIds(iscrowd=False))
                      crowd <TAB> n                       len(coco.getAnnIds(iscrowd=True))
                      degenerate_noncrowd <TAB> n         non-crowd boxes whose clip to the image has width or height <= 0, counted from the JSON here
                      class_ids <TAB> id,id,...           the sorted category ids (class k of the packed file = the k-th)
                      S <TAB> file_name <TAB> ordinal <TAB> class <TAB> counts      3000 lines: a non-crowd object with at least one polygon part
                          chosen by random.Random(20261129); ordinal = its position among the image's kept objects (the packed file's objects of the
                          image, in ascending annotation id); counts = the compressed RLE string of pycocotools' annToRLE (merge of frPyObjects of
                          the polygon parts of 6 or more numbers, at the image's height and width)

It asserts that the counts the converter printed equal pycocotools' (the same file), so a disagreement stops it with exit 1.
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261129
NSAMPLE = 3000


def fail(msg):
    sys.stderr.write("gen_ay_real: %s\n" % msg)
    return 1


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: gen_ay_real.py <YOLO_DATA>\n")
        return 2
    from pycocotools import mask as mu
    from pycocotools.coco import COCO

    root = argv[1]
    ann_path = os.path.join(root, "coco", "annotations", "instances_val2017.json")
    out_dir = os.path.join(root, "coco", "darknet_val")
    os.makedirs(out_dir, exist_ok=True)
    ayl = os.path.join(out_dir, "val.ayl")
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "coco2darknet.py"), "--segm", ann_path, ayl], capture_output=True, text=True)
    if r.returncode != 0:
        return fail("the converter failed (%d): %s" % (r.returncode, r.stderr.strip()))
    with open(os.path.join(out_dir, "convert.out"), "w") as f:
        f.write(r.stdout)
    printed = {}
    for line in r.stdout.splitlines():
        k, v = line.split("=")
        printed[k] = int(v)

    with open(ann_path, "rb") as f:
        dataset = json.loads(f.read().decode("utf-8"))
    imgs = {im["id"]: im for im in dataset["images"]}
    with open(os.devnull, "w") as devnull:   # pycocotools prints its loading progress
        old, sys.stdout = sys.stdout, devnull
        try:
            coco = COCO(ann_path)
        finally:
            sys.stdout = old
    n_images = len(coco.getImgIds())
    with_ann = len({a["image_id"] for a in coco.anns.values()})
    noncrowd_ids = coco.getAnnIds(iscrowd=False)
    crowd_ids = coco.getAnnIds(iscrowd=True)
    class_ids = sorted(coco.getCatIds())
    rank = {c: k for k, c in enumerate(class_ids)}

    # the degenerate non-crowd boxes, by this script's own code
    degenerate = 0
    kept = []   # (annotation id, image id) of the kept non-crowd annotations
    for a in dataset["annotations"]:
        if a["iscrowd"]:
            continue
        im = imgs[a["image_id"]]
        x, y, w, h = [float(v) for v in a["bbox"]]
        x1, y1 = max(x, 0.0), max(y, 0.0)
        x2, y2 = min(x + w, float(im["width"])), min(y + h, float(im["height"]))
        if x2 > x1 and y2 > y1:
            kept.append((a["id"], a["image_id"]))
        else:
            degenerate += 1

    # the checks against the converter's printed counts
    want = {"images": n_images, "annotations": len(dataset["annotations"]), "objects": len(noncrowd_ids) - degenerate, "dropped_crowd": len(crowd_ids),
            "dropped_degenerate_box": degenerate, "classes": len(class_ids)}
    for k, v in want.items():
        if printed.get(k) != v:
            return fail("the converter printed %s=%r, pycocotools and the generator say %d" % (k, printed.get(k), v))
    if printed["annotations"] != printed["objects"] + printed["dropped_crowd"] + printed["dropped_degenerate_box"]:
        return fail("annotations != objects + dropped_crowd + dropped_degenerate_box")

    # ordinals: the position among the image's kept objects in ascending annotation id
    kept.sort()
    ordinal = {}
    seen = {}
    for aid, iid in kept:
        ordinal[aid] = seen.get(iid, 0)
        seen[iid] = ordinal[aid] + 1
    cand = []
    for aid, iid in kept:
        seg = coco.anns[aid]["segmentation"]
        parts = [p for p in seg if len(p) >= 6] if type(seg) is list else []
        if parts:
            cand.append((aid, iid, parts))
    R = random.Random(SEED)
    pick = sorted(R.sample(range(len(cand)), min(NSAMPLE, len(cand))))
    lines = []
    for i in pick:
        aid, iid, parts = cand[i]
        im = imgs[iid]
        rle = mu.merge(mu.frPyObjects(parts, im["height"], im["width"]))
        counts = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
        a = coco.anns[aid]
        lines.append("S\t%s\t%d\t%d\t%s" % (im["file_name"], ordinal[aid], rank[a["category_id"]], counts))
    head = ["images\t%d" % n_images, "images_with_annotations\t%d" % with_ann, "annotations_noncrowd\t%d" % len(noncrowd_ids), "crowd\t%d" % len(crowd_ids),
            "degenerate_noncrowd\t%d" % degenerate, "class_ids\t%s" % ",".join(str(c) for c in class_ids)]
    with open(os.path.join(out_dir, "expected.txt"), "w") as f:
        f.write("\n".join(head + lines) + "\n")
    print("wrote %s: %d images (%d with annotations), %d non-crowd (%d degenerate), %d crowd, %d sampled objects" %
          (out_dir, n_images, with_ann, len(noncrowd_ids), degenerate, len(crowd_ids), len(lines)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
