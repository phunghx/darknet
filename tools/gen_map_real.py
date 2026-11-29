#!/usr/bin/env python3
"""A semi-synthetic detection set on the real COCO val2017 ground truth, and pycocotools' answer for it.

    gen_map_real.py <YOLO_DATA>

Run it with the evaluation venv, isolated: /Volumes/family/Research/YOLO-data/venv-eval/bin/python -I

Reads <YOLO_DATA>/coco/annotations/instances_val2017.json and writes <YOLO_DATA>/coco/semi/ (outside the
repository, never committed):

    gt.tsv          the ground truth, by tools/coco2tsv.py
    dets.json       >= 200 000 detections in the byte layout of `darknet detector valid`: jittered ground-truth
                    boxes with random 3-decimal scores (so many ties), dots inside crowd regions, random false
                    positives; a fixed seed; a pair whose IoU lies within 1e-9 of a threshold is perturbed
    expected.txt    pycocotools' 12 numbers (repr) and its 12 summary lines

tests/mapreal.c reads the three files when YOLO_DATA is set and compares the C evaluator with expected.txt.
It only reads/writes the annotations file and the semi/ directory under <YOLO_DATA>/coco.
"""
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261129


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: gen_map_real.py <YOLO_DATA>\n")
        return 2
    base = os.path.join(argv[1], "coco")
    ann_path = os.path.join(base, "annotations", "instances_val2017.json")
    out = os.path.join(base, "semi")
    conv = load("coco2tsv")
    gold = load("gen_map_golden")
    gold.versions_ok()
    t0 = time.time()
    with open(ann_path, "rb") as f:
        dataset = json.loads(f.read().decode("utf-8"))
    print("read %s: %d images, %d categories, %d annotations (%.1f s)" %
          (ann_path, len(dataset["images"]), len(dataset["categories"]), len(dataset["annotations"]), time.time() - t0))
    try:
        tsv = conv.convert(dataset)
    except conv.Refusal as e:
        sys.stderr.write("coco2tsv: %s\n" % e)
        return 1
    g = gold.Gen(SEED)
    anns = [{"img": a["image_id"], "cat": a["category_id"], "box": a["bbox"], "crowd": a["iscrowd"], "area": a["area"]} for a in dataset["annotations"]]
    ids = [im["id"] for im in dataset["images"]]
    cats = [c["id"] for c in dataset["categories"]]
    dets = []
    for a in anns:
        x, y, w, h = a["box"]
        if a["crowd"]:
            for _ in range(2):
                bw, bh = round(w * g.rf(0.1, 0.6), 3), round(h * g.rf(0.1, 0.6), 3)
                dets.append(gold.dt(a["img"], a["cat"], [round(x + g.rf(0, max(w - bw, 0.0)), 3), round(y + g.rf(0, max(h - bh, 0.0)), 3), bw, bh],
                                    round(g.rf(0.05, 0.99), 3)))
            continue
        for _ in range(4):
            s = g.rf(0.0, 0.5)
            score = round(min(0.999, max(0.001, 0.95 - 1.2 * s + g.rf(-0.3, 0.3))), 3)
            dets.append(gold.dt(a["img"], a["cat"], gold.jitter_box(g, [float(x), float(y), float(w), float(h)], s), score))
    nfp = 80000
    for _ in range(nfp):
        dets.append(gold.dt(g.pick(ids), g.pick(cats), gold.rand_box(g), round(g.rf(0.001, 0.8), 3)))
    g.shuffle(dets)
    assert len(dets) >= 200000, len(dets)
    moved = gold.perturb({"anns": anns, "dets": dets})
    text = gold.render_valid(dets)
    print("%d detections (%d perturbed away from a threshold)" % (len(dets), moved))
    t1 = time.time()
    ref = gold.reference(dataset, text)
    print("pycocotools: %.1f s" % (time.time() - t1))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "gt.tsv"), "wb") as f:
        f.write(tsv.encode("ascii"))
    with open(os.path.join(out, "dets.json"), "wb") as f:
        f.write(text.encode("utf-8"))
    with open(os.path.join(out, "expected.txt"), "wb") as f:
        lines = ["stats\t" + "\t".join(repr(x) for x in ref["stats"])] + ["summary\t" + s for s in ref["summary"]]
        f.write(("\n".join(lines) + "\n").encode("ascii"))
    print("\n".join(ref["summary"]))
    print("wrote %s/{gt.tsv,dets.json,expected.txt}" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
