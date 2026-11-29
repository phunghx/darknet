#!/usr/bin/env python3
"""A semi-synthetic mask detection set on the real COCO val2017 ground truth, and pycocotools' answer for it.

    gen_segm_real.py <YOLO_DATA> [--per-gt N] [--bbox]

Run it with the evaluation venv, isolated: /Volumes/family/Research/YOLO-data/venv-eval/bin/python -I

Reads <YOLO_DATA>/coco/annotations/instances_val2017.json and writes <YOLO_DATA>/coco/semi_segm/ (outside the
repository, never committed; with --bbox: semi_segm_bbox/):

    gt.tsv          the ground truth, MAPGT version 2, by tools/coco2tsv.py --segm
    gt_rle.txt      pycocotools' annToRLE string of every annotation, one per line, in file order
    dets.json       the detections in the layout of `darknet detector valid`: one object per line,
                    {"image_id":..,"category_id":..,"segmentation":{"size":[h,w],"counts":".."},"score":..}; no bbox (mask
                    mode); --bbox adds "bbox" from mask.toBbox to every one (box mode)
    expected.txt    pycocotools' 12 numbers (repr) and its 12 summary lines

For each non-crowd annotation N detections (default 4) are cut from its decoded ground-truth mask: the exact copy, a shift by
up to 3 pixels, a 1-pixel 4-neighbour dilation or erosion, a shift plus a dilation, a hole (an inner rectangle of 20-50% of the
box cleared), the union with another ground-truth mask of the same image. The score is round(.95 - 1.2 s + noise in
[-.3,.3], 3) with the severity s, clipped to [.001,.999], so ties are many. 10% of the detections get a random listed category.
Two detections per crowd annotation (a random sub-rectangle of the crowd mask), and 60 000 false positives (random filled
ellipses on a random image, with a random category and a score in [.001,.8]). Every mask operation is pycocotools' mask
module or numpy on decoded masks; the generator is deterministic (random.Random(20261129)).

tests/segmreal.c reads the files when YOLO_DATA is set and compares the C evaluator with expected.txt.
It only reads the annotations file and writes the semi_segm directory under <YOLO_DATA>/coco.
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
import random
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
    args = list(argv[1:])
    per_gt, box = 4, False
    root = None
    while args:
        a = args.pop(0)
        if a == "--per-gt" and args:
            per_gt = int(args.pop(0))
        elif a == "--bbox":
            box = True
        elif root is None and not a.startswith("--"):
            root = a
        else:
            sys.stderr.write("usage: gen_segm_real.py <YOLO_DATA> [--per-gt N] [--bbox]\n")
            return 2
    if root is None:
        sys.stderr.write("usage: gen_segm_real.py <YOLO_DATA> [--per-gt N] [--bbox]\n")
        return 2
    import numpy as np
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    conv = load("coco2tsv")
    gold = load("gen_segm_golden")
    gold.versions_ok()
    base = os.path.join(root, "coco")
    ann_path = os.path.join(base, "annotations", "instances_val2017.json")
    out = os.path.join(base, "semi_segm_bbox" if box else "semi_segm")
    t0 = time.time()
    with open(ann_path, "rb") as f:
        dataset = json.loads(f.read().decode("utf-8"))
    print("read %s: %d images, %d categories, %d annotations (%.1f s)" %
          (ann_path, len(dataset["images"]), len(dataset["categories"]), len(dataset["annotations"]), time.time() - t0), flush=True)
    try:
        tsv = conv.convert(dataset, segm=True)
    except conv.Refusal as e:
        sys.stderr.write("coco2tsv: %s\n" % e)
        return 1
    R = random.Random(SEED)
    imgs = {im["id"]: (im["height"], im["width"]) for im in dataset["images"]}
    cats = [c["id"] for c in dataset["categories"]]
    anns = dataset["annotations"]
    t1 = time.time()
    gt_rle = []          # annToRLE of every annotation
    by_img = {}
    for a in anns:
        h, w = imgs[a["image_id"]]
        segm = a["segmentation"]
        if type(segm) is list:
            r = mu.merge(mu.frPyObjects(segm, h, w))
        elif type(segm["counts"]) is list:
            r = mu.frPyObjects(segm, h, w)
        else:
            r = segm
        gt_rle.append(r)
        by_img.setdefault(a["image_id"], []).append((a, r))
    print("annToRLE of %d annotations (%.1f s)" % (len(gt_rle), time.time() - t1), flush=True)
    ids = [im["id"] for im in dataset["images"]]

    def enc(m, with_bbox):
        r = mu.encode(np.asfortranarray(m))
        s = r["counts"].decode("ascii")
        d = {"segmentation": {"size": [int(r["size"][0]), int(r["size"][1])], "counts": s}}
        if with_bbox:
            d["bbox"] = [float(v) for v in mu.toBbox(r)]
        return d

    def shift(m, dx, dy):
        h, w = m.shape
        r = np.zeros_like(m)
        ys, ye, xs, xe = max(0, dy), min(h, h + dy), max(0, dx), min(w, w + dx)
        if ye > ys and xe > xs:
            r[ys:ye, xs:xe] = m[ys - dy:ye - dy, xs - dx:xe - dx]
        return r

    def dilate(m):
        p = np.pad(m, 1)
        return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]).astype(np.uint8)

    def erode(m):
        p = np.pad(m, 1)
        return (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]).astype(np.uint8)

    def severity_mask(m, other):
        op = R.randrange(6)
        dx, dy = R.randint(-3, 3), R.randint(-3, 3)
        if op == 0:
            return m.copy(), 0.0
        if op == 1:
            s = max(abs(dx), abs(dy)) / 6.0
            return shift(m, dx, dy), s
        if op == 2:
            return (dilate(m) if R.random() < 0.5 else erode(m)), 0.25
        if op == 3:
            return dilate(shift(m, dx, dy)), 0.3 + max(abs(dx), abs(dy)) / 10.0
        if op == 4:
            ys, xs = np.nonzero(m)
            if len(ys) == 0:
                return m.copy(), 0.0
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            bw, bh = x1 - x0, y1 - y0
            hw, hh = max(1, int(bw * (0.2 + 0.3 * R.random()))), max(1, int(bh * (0.2 + 0.3 * R.random())))
            hx, hy = x0 + R.randint(0, max(0, bw - hw)), y0 + R.randint(0, max(0, bh - hh))
            r = m.copy()
            r[hy:hy + hh, hx:hx + hw] = 0
            return r, 0.4
        if other is not None:
            return m | other, 0.45
        return m.copy(), 0.0

    dets = []
    t2 = time.time()
    done = 0
    for iid in ids:
        lst = by_img.get(iid, [])
        if not lst:
            continue
        masks = [mu.decode(r) for (a, r) in lst]       # decoded once per image
        for k, (a, r) in enumerate(lst):
            m = masks[k]
            if a["iscrowd"]:
                ys, xs = np.nonzero(m)
                if len(ys) == 0:
                    continue
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                for _ in range(2):
                    bw, bh = max(1, int((x1 - x0) * (0.1 + 0.5 * R.random()))), max(1, int((y1 - y0) * (0.1 + 0.5 * R.random())))
                    rx, ry = x0 + R.randint(0, max(0, (x1 - x0) - bw)), y0 + R.randint(0, max(0, (y1 - y0) - bh))
                    sub = np.zeros_like(m)
                    sub[ry:ry + bh, rx:rx + bw] = 1
                    sub &= m
                    d = {"image_id": a["image_id"], "category_id": a["category_id"]}
                    d.update(enc(sub, box))
                    d["score"] = round(0.05 + 0.94 * R.random(), 3)
                    dets.append(d)
                continue
            others = [masks[j] for j in range(len(lst)) if j != k and not lst[j][0]["iscrowd"]]
            for _ in range(per_gt):
                other = others[R.randrange(len(others))] if others else None
                dm, sv = severity_mask(m, other)
                score = round(min(0.999, max(0.001, 0.95 - 1.2 * sv + (R.random() * 0.6 - 0.3))), 3)
                cat = cats[R.randrange(len(cats))] if R.random() < 0.1 else a["category_id"]
                d = {"image_id": a["image_id"], "category_id": cat}
                d.update(enc(dm, box))
                d["score"] = score
                dets.append(d)
        done += len(lst)
        if done // 5000 != (done - len(lst)) // 5000:
            print("  %d annotations, %d detections, %.0f s" % (done, len(dets), time.time() - t2), flush=True)
    for _ in range(60000):
        iid = ids[R.randrange(len(ids))]
        h, w = imgs[iid]
        cx, cy = R.random() * w, R.random() * h
        rx, ry = 4 + R.random() * min(w, h) * 0.25, 4 + R.random() * min(w, h) * 0.25
        yy, xx = np.ogrid[0:h, 0:w]
        m = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0).astype(np.uint8)
        d = {"image_id": iid, "category_id": cats[R.randrange(len(cats))]}
        d.update(enc(m, box))
        d["score"] = round(0.001 + 0.799 * R.random(), 3)
        dets.append(d)
    R2 = random.Random(SEED + 1)
    order = list(range(len(dets)))
    for i in range(len(order) - 1, 0, -1):
        j = int(R2.random() * (i + 1))
        order[i], order[j] = order[j], order[i]
    dets = [dets[i] for i in order]
    assert len(dets) >= 150000, len(dets)
    print("%d detections (%.1f s)" % (len(dets), time.time() - t2), flush=True)
    text = "[\n" + ",\n".join(json.dumps(d) for d in dets) + "\n]\n"
    t3 = time.time()
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        cgt = COCO()
        cgt.dataset = copy.deepcopy(dataset)
        cgt.createIndex()
        cdt = cgt.loadRes(json.loads(text))
        ev = COCOeval(cgt, cdt, "segm")
        ev.evaluate()
        ev.accumulate()
    summ = io.StringIO()
    with contextlib.redirect_stdout(summ):
        ev.summarize()
    lines = summ.getvalue().splitlines()
    t_py = time.time() - t3
    print("pycocotools evaluate + accumulate: %.1f s" % t_py, flush=True)
    stats = [float(x) for x in ev.stats]
    prec = ev.eval["precision"]
    per_t = []
    for t in range(prec.shape[0]):
        s = prec[t, :, :, 0, 2]
        per_t.append(float(np.mean(s[s > -1])) if (s > -1).any() else -1.0)
    # the properties of a useful pair; with the default N they are asserted, with another --per-gt (a size run) they are reported
    checks = [(0.05 <= stats[0] <= 0.95, "AP %r" % stats[0]),
              (stats[1] - stats[2] >= 0.03, "AP50 - AP75 = %r" % (stats[1] - stats[2])),
              (len({round(v, 6) for v in per_t}) >= 3, "thresholds with a distinct AP"),
              (all(v > -1 for v in stats[3:6]), "APs, APm, APl: %r" % stats[3:6]),
              (all(0 < v < 1 for v in stats[6:12]), "AR values: %r" % stats[6:12])]
    for ok, what in checks:
        if per_gt == 4:
            assert ok, what
        elif not ok:
            print("note: --per-gt %d: not met: %s" % (per_gt, what), flush=True)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "gt.tsv"), "wb") as f:
        f.write(tsv.encode("ascii"))
    with open(os.path.join(out, "gt_rle.txt"), "wb") as f:
        f.write(("\n".join(r["counts"].decode("ascii") if isinstance(r["counts"], bytes) else r["counts"] for r in gt_rle) + "\n").encode("ascii"))
    with open(os.path.join(out, "dets.json"), "wb") as f:
        f.write(text.encode("utf-8"))
    with open(os.path.join(out, "expected.txt"), "wb") as f:
        rows = ["stats\t" + "\t".join(repr(x) for x in stats)] + ["summary\t" + s for s in lines]
        f.write(("\n".join(rows) + "\n").encode("ascii"))
    print("\n".join(lines))
    print("wrote %s/{gt.tsv,gt_rle.txt,dets.json,expected.txt}" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
