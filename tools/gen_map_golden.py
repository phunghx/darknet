#!/usr/bin/env python3
"""Golden files for the C evaluator (src/map.c), made with pycocotools 2.0.11 and numpy 2.5.5.

    gen_map_golden.py --write      write tests/golden/map_* (and the manifest)
    gen_map_golden.py --check      regenerate in memory and compare with the files on disk
    gen_map_golden.py --selftest   the converter's refusal table, the perturbation rule, determinism

Run it with the evaluation venv, isolated: /Volumes/family/Research/YOLO-data/venv-eval/bin/python -I
(-I drops this script's directory from sys.path, so tools/coco2tsv.py is loaded by path).

Per set <name>, three files: map_<name>.tsv (the ground truth, written by tools/coco2tsv.py from a
COCO-style dataset dict), map_<name>.json (the detections, in the byte layout of `darknet detector valid`,
or json.dumps style for `jsonstyle`) and map_<name>.exp (what pycocotools says: stats, precmean, recall,
summary). Reference runs read the detections back with json.loads from the very text that is written,
so the C reader and pycocotools see the same numbers. Also map_consts.txt (the numpy constants),
map_roundtrip.json/.tsv (the reader round trip) and map_manifest.txt (the sets, and the size and
FNV-1a 64 of every file and of this script and the converter, which tests/mapgold.c recomputes).

Only random.Random(seed).random() is used. Two --write runs give identical bytes.
"""
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GOLD = os.path.join(ROOT, "tests", "golden")
GOLD_REL = "tests/golden"

# the thresholds as numpy makes them (index 8 is one ulp under 0.9)
IOU_THRS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.8999999999999999, 0.95]

SETS = ["rand_small", "jitter", "bounds", "exact_recall", "ties", "maxdets", "crowds", "nogt", "emptydets", "catnogt", "jsonstyle"]


# ---------------------------------------------------------------- helpers
def load_converter():
    path = os.path.join(HERE, "coco2tsv.py")
    spec = importlib.util.spec_from_file_location("coco2tsv", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class Gen:
    """random.Random(seed).random() and arithmetic on it, nothing else."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def f(self):
        return self.r.random()

    def ri(self, a, b):   # inclusive
        return a + int(self.f() * (b - a + 1))

    def rf(self, a, b):
        return a + (b - a) * self.f()

    def pick(self, seq):
        return seq[self.ri(0, len(seq) - 1)]

    def shuffle(self, lst):
        for i in range(len(lst) - 1, 0, -1):
            j = self.ri(0, i)
            lst[i], lst[j] = lst[j], lst[i]


def rand_box(g, W=640, H=480):
    # side 8 + 392 u^3: many small boxes, some large (polynomial only: no libm in a golden)
    u, v = g.f(), g.f()
    w = round(8 + 392 * u * u * u, 2)
    h = round(8 + 392 * v * v * v, 2)
    x = round(g.rf(0, max(1.0, W - w)), 2)
    y = round(g.rf(0, max(1.0, H - h)), 2)
    return [x, y, w, h]


def jitter_box(g, box, s):
    x, y, w, h = box
    nx = x + (g.f() * 2 - 1) * s * w
    ny = y + (g.f() * 2 - 1) * s * h
    nw = max(1.0, w * (1 + (g.f() * 2 - 1) * s))
    nh = max(1.0, h * (1 + (g.f() * 2 - 1) * s))
    return [round(v, 6) for v in (nx, ny, nw, nh)]


def bb_iou(d, gt, crowd):
    """maskApi.c bbIou for one pair (the formula of spec D1)."""
    dx, dy, dw, dh = d
    gx, gy, gw, gh = gt
    w = min(dw + dx, gw + gx) - max(dx, gx)
    if w <= 0:
        return 0.0
    h = min(dh + dy, gh + gy) - max(dy, gy)
    if h <= 0:
        return 0.0
    i = w * h
    u = dw * dh if crowd else dw * dh + gw * gh - i
    return i / u


def make_dataset(images, cats, anns):
    return {
        "images": [{"id": i, "width": w, "height": h, "file_name": "%012d.jpg" % i} for i, w, h in images],
        "categories": [{"id": c, "name": "cat%d" % c} for c in cats],
        "annotations": [
            {"id": n + 1, "image_id": a["img"], "category_id": a["cat"], "bbox": list(a["box"]), "area": a["area"],
             "iscrowd": a["crowd"], "segmentation": []}
            for n, a in enumerate(anns)
        ],
    }


def gt(img, cat, box, crowd=0, area=None):
    return {"img": img, "cat": cat, "box": box, "crowd": crowd, "area": area if area is not None else round(box[2] * box[3], 6)}


def dt(img, cat, box, score):
    return {"image_id": img, "category_id": cat, "bbox": list(box), "score": score}


def real_area(g, box):
    return round(box[2] * box[3] * g.rf(0.55, 1.0), 3)


# ---------------------------------------------------------------- perturbation
def near_threshold(iou):
    return any(abs(iou - t) < 1e-9 and iou != t for t in IOU_THRS)


def perturb(spec, nudge=0.001):
    """A GT/dt pair whose IoU lies within 1e-9 of a threshold without equalling it is nudged (the wheel's
    compiler may differ in the last bit of the IoU); an exact IoU (a dyadic one, say) stays."""
    groups = {}
    for a in spec["anns"]:
        groups.setdefault((a["img"], a["cat"]), []).append(a)
    moved = 0
    for d in spec["dets"]:
        gs = groups.get((d["image_id"], d["category_id"]), [])
        for _ in range(1000):
            if not any(near_threshold(bb_iou(d["bbox"], a["box"], a["crowd"])) for a in gs):
                break
            d["bbox"][2] = round(d["bbox"][2] + nudge, 6)
            moved += 1
        else:
            raise AssertionError("cannot perturb a detection away from the thresholds")
    return moved


# ---------------------------------------------------------------- detections text
def render_valid(dets):
    """The byte layout of `darknet detector valid` (eval=coco): %f, [ newline ... newline ] newline; the
    last comma removed. An empty list is "[\\n]\\n" (spec D10)."""
    if not dets:
        return "[\n]\n"
    rows = ['{"image_id":%d, "category_id":%d, "bbox":[%f, %f, %f, %f], "score":%f}' %
            (d["image_id"], d["category_id"], d["bbox"][0], d["bbox"][1], d["bbox"][2], d["bbox"][3], d["score"]) for d in dets]
    return "[\n" + ",\n".join(rows) + "\n]\n"


def render_json(dets):
    """json.dumps style with variety: 17-digit scores, 1.0 and 1e2 ids, 1e-05, whitespace of every kind,
    an extra key holding nested arrays, objects, literals and escapes."""
    parts = []
    for n, d in enumerate(dets):
        style = n % 5
        iid, cid = d["image_id"], d["category_id"]
        obj = {"image_id": float(iid) if n % 3 == 1 else iid, "category_id": float(cid) if n % 4 == 2 else cid,
               "bbox": d["bbox"], "score": d["score"]}
        if style == 0:
            txt = json.dumps(obj)
        elif style == 1:
            txt = json.dumps(obj, indent=2)
        elif style == 2:
            obj["segmentation"] = [[1.0, 2.0, 3.5, 4.0, 5, 6], []]
            txt = json.dumps(obj, separators=(",", ":"))
        elif style == 3:
            obj["extra"] = {"a": [True, False, None, "é\n\"q\"\\\t", "/"], "b": {}, "c": [[[]]], "n": -1.5e-3}
            txt = json.dumps(obj, ensure_ascii=False)
        else:
            # key order other than image_id first, and a 1e2-style id when the id is a multiple of 10
            items = [("score", obj["score"]), ("bbox", obj["bbox"]), ("category_id", obj["category_id"]), ("image_id", obj["image_id"])]
            txt = "{" + ", ".join("%s: %s" % (json.dumps(k), json.dumps(v)) for k, v in items) + "}"
            if iid % 10 == 0 and iid >= 10 and type(obj["image_id"]) is int:
                txt = txt.replace('"image_id": %d' % iid, '"image_id": %de1' % (iid // 10))
        parts.append(txt)
    seps = [", ", ",\n", ",\r\n\t", " ,\t"]
    out = "[ "
    for n, p in enumerate(parts):
        out += p
        if n + 1 < len(parts):
            out += seps[n % len(seps)]
    return out + " \r\n]"


def check_json_text(text):
    json.loads(text)   # whatever the style, the text must be JSON
    return text


# ---------------------------------------------------------------- reference run
def versions_ok():
    import importlib.metadata as md
    pv, nv = md.version("pycocotools"), md.version("numpy")
    if pv != "2.0.11" or nv != "2.5.5":
        raise SystemExit("gen_map_golden: needs pycocotools 2.0.11 and numpy 2.5.5, found %s and %s" % (pv, nv))


def reference(dataset, dets_text):
    """pycocotools on the in-memory dataset and the detections read back from their text."""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ds = copy.deepcopy(dataset)
    dets = json.loads(dets_text)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        cgt = COCO()
        cgt.dataset = ds
        cgt.createIndex()
        if dets:
            cdt = cgt.loadRes(dets)
        else:   # loadRes raises IndexError on an empty list: an empty COCO object is what an empty file means
            cdt = COCO()
            cdt.dataset = {"images": list(ds["images"]), "categories": copy.deepcopy(ds["categories"]), "annotations": []}
            cdt.createIndex()
        ev = COCOeval(cgt, cdt, "bbox")
        ev.evaluate()
        ev.accumulate()
    summ = io.StringIO()
    with contextlib.redirect_stdout(summ):
        ev.summarize()
    lines = summ.getvalue().splitlines()
    assert len(lines) == 12, lines
    prec, rec = ev.eval["precision"], ev.eval["recall"]
    T, R, K, A, M = prec.shape
    precmean = []
    for k in range(K):
        for a in range(A):
            for m in range(M):
                s = prec[:, :, k, a, m]
                if (s > -1).all():
                    v = float(np.mean(s))
                else:
                    assert (s == -1).all()
                    v = -1.0
                precmean.append((k, a, m, v))
    recall = [(t, k, a, m, float(rec[t, k, a, m])) for t in range(T) for k in range(K) for a in range(A) for m in range(M)]
    per_t_ap = []
    for t in range(T):
        s = prec[t, :, :, 0, 2]
        per_t_ap.append(float(np.mean(s[s > -1])) if (s > -1).any() else -1.0)
    return {"stats": [float(x) for x in ev.stats], "precmean": precmean, "recall": recall, "summary": lines, "per_t_ap": per_t_ap,
            "dims": (T, R, K, A, M)}


def render_exp(ref):
    out = ["stats\t" + "\t".join(repr(x) for x in ref["stats"])]
    out += ["precmean\t%d\t%d\t%d\t%s" % (k, a, m, repr(v)) for k, a, m, v in ref["precmean"]]
    out += ["recall\t%d\t%d\t%d\t%d\t%s" % (t, k, a, m, repr(v)) for t, k, a, m, v in ref["recall"]]
    out += ["summary\t" + s for s in ref["summary"]]
    return "\n".join(out) + "\n"


def near_rounding_boundary(x):
    """Within 1e-6 of a 3-decimal rounding boundary: the printed text could differ by an ulp of noise."""
    if x < 0:
        return False
    frac = x * 1000.0 - math.floor(x * 1000.0)
    return abs(frac - 0.5) * 1e-3 < 1e-6


# ---------------------------------------------------------------- the sets
def set_rand_small(g):
    ids, cur = [], 3
    for _ in range(30):
        cur += g.ri(1, 40)
        ids.append(cur)
    ids.reverse()   # ids with gaps, listed descending
    cats = [1, 3, 4, 9]
    anns = []
    for iid in ids:
        for _ in range(g.ri(0, 6)):
            box = rand_box(g)
            crowd = 1 if g.f() < 0.08 else 0
            anns.append(gt(iid, g.pick(cats), box, crowd, real_area(g, box)))
    g.shuffle(anns)
    dets = []
    for a in anns:
        if a["crowd"]:
            if g.f() < 0.6:
                x, y, w, h = a["box"]
                bw, bh = round(w * g.rf(0.2, 0.7), 3), round(h * g.rf(0.2, 0.7), 3)
                dets.append(dt(a["img"], a["cat"], [round(x + g.rf(0, w - bw), 3), round(y + g.rf(0, h - bh), 3), bw, bh], round(g.rf(0.05, 0.99), 3)))
        elif g.f() < 0.75:
            dets.append(dt(a["img"], a["cat"], jitter_box(g, a["box"], g.rf(0.0, 0.4)), round(g.rf(0.05, 0.99), 3)))
    for _ in range(60):
        dets.append(dt(g.pick(ids), g.pick(cats), rand_box(g), round(g.rf(0.05, 0.99), 3)))
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_rand_small(spec, ref):
    assert [i for i, _, _ in spec["images"]] == sorted((i for i, _, _ in spec["images"]), reverse=True)
    assert len(spec["images"]) == 30 and spec["cats"] == [1, 3, 4, 9]
    assert any(a["crowd"] for a in spec["anns"])
    assert 0 < ref["stats"][0] < 1


def set_jitter(g):
    ids = [10 * (i + 1) + g.ri(0, 4) for i in range(300)]
    cats = [1, 2, 3, 5, 8, 13]
    anns = []
    for iid in ids:
        for _ in range(g.ri(1, 5)):
            box = rand_box(g)
            crowd = 1 if g.f() < 0.07 else 0
            anns.append(gt(iid, g.pick(cats), box, crowd, real_area(g, box)))
    dets = []
    for a in anns:
        if a["crowd"]:
            continue
        if g.f() < 0.85:
            s = g.rf(0.0, 0.5)
            box = jitter_box(g, a["box"], s)
            # the score falls with the jitter, with noise: AP stays well inside (0, 1)
            score = round(min(0.999, max(0.01, 0.95 - 1.1 * s + g.rf(-0.3, 0.3))), 3)
            dets.append(dt(a["img"], a["cat"], box, score))
    nfp = len(dets) * 2 // 5
    for _ in range(nfp):
        dets.append(dt(g.pick(ids), g.pick(cats), rand_box(g), round(g.rf(0.01, 0.8), 3)))
    g.shuffle(anns)
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_jitter(spec, ref):
    n = len(spec["anns"])
    assert len(spec["images"]) >= 300 and len(spec["cats"]) == 6
    assert sum(a["crowd"] for a in spec["anns"]) >= 0.05 * n, "crowd share"
    groups = {}
    for a in spec["anns"]:
        groups.setdefault((a["img"], a["cat"]), []).append(a)
    unmatched = 0
    for d in spec["dets"]:
        best = max([bb_iou(d["bbox"], a["box"], a["crowd"]) for a in groups.get((d["image_id"], d["category_id"]), [])] or [0.0])
        if best < 0.5:
            unmatched += 1
    assert unmatched >= 0.2 * len(spec["dets"]), "unmatched share %d of %d" % (unmatched, len(spec["dets"]))
    assert 0.2 <= ref["stats"][0] <= 0.8, "AP %r" % ref["stats"][0]
    distinct = {round(v, 6) for v in ref["per_t_ap"]}
    assert len(distinct) >= 3, "thresholds with a distinct AP: %d" % len(distinct)


BOUND_AREAS = [1023, 1023.5, 1024, 1024.5, 1025, 9215, 9216, 9217]
BOUND_PRODUCTS = [1023, 1024, 1025, 9215, 9216, 9217]


def dyadic_box(x, y, product, w=64):
    return [x, y, float(w), product / float(w)]   # w * h == product exactly: 64 divides into a dyadic quotient


def set_bounds(g):
    anns, dets = [], []
    images = []
    iid = 0
    for cat in (1, 2):
        for j, area in enumerate(BOUND_AREAS):
            iid += 1
            images.append((iid, 640, 480))
            box = [round(g.rf(10, 100), 2), round(g.rf(10, 100), 2), round(g.rf(20, 90), 2), round(g.rf(20, 90), 2)]
            anns.append(gt(iid, cat, box, 0, float(area)))
            # a detection near the ground truth whose w * h is one of the bound products
            p = BOUND_PRODUCTS[(j + cat) % 6]
            wd = 64.0
            hd = p / wd
            dets.append(dt(iid, cat, [box[0], box[1], wd, hd], round(0.9 - 0.01 * j, 3)))
            # two unmatched detections far away, with the other products
            for q in (1, 2):
                p2 = BOUND_PRODUCTS[(j + q * 2 + cat) % 6]
                dets.append(dt(iid, cat, dyadic_box(300.0 + 20 * q, 300.0, p2), round(0.5 + 0.01 * j + 0.1 * q, 3)))
    for cat in (1, 2):
        for p in BOUND_PRODUCTS:
            iid += 1
            images.append((iid, 640, 480))
            dets.append(dt(iid, cat, dyadic_box(200.0, 200.0, p), round(0.3 + 0.001 * p % 0.5, 3)))
    # a GT sitting on each product-sized dt: IoU exactly 1 (dyadic), matched
    for cat in (1, 2):
        for p in BOUND_PRODUCTS:
            iid += 1
            images.append((iid, 640, 480))
            b = dyadic_box(50.0, 60.0, p)
            anns.append(gt(iid, cat, b, 0, float(p)))
            dets.append(dt(iid, cat, b, round(0.6 + 0.003 * (p % 7), 3)))
    return {"images": images, "cats": [1, 2], "anns": anns, "dets": dets, "style": "valid"}


def check_bounds(spec, ref):
    areas = {a["area"] for a in spec["anns"]}
    for v in BOUND_AREAS:
        assert float(v) in areas
    assert any(a["area"] != a["box"][2] * a["box"][3] for a in spec["anns"])
    prods = {d["bbox"][2] * d["bbox"][3] for d in spec["dets"]}
    for p in BOUND_PRODUCTS:
        assert float(p) in prods, p


EXACT_NPIG = [10, 20, 35, 40, 49, 50, 55, 70, 80, 90, 100]


def set_exact_recall(g):
    images, anns, dets = [], [], []
    cats = list(range(1, len(EXACT_NPIG) + 1))
    for c, n in zip(cats, EXACT_NPIG):
        per = 5
        for i in range(n):
            iid = 1000 * c + i // per
            if i % per == 0:
                images.append((iid, 640, 480))
            box = [round(10 + 100 * (i % per), 2), round(10 + g.rf(0, 300), 2), round(g.rf(20, 80), 2), round(g.rf(20, 80), 2)]
            anns.append(gt(iid, c, box))
            # each GT is detected once, exactly; a false positive follows each detection
            dets.append(dt(iid, c, box, round(0.999 - 0.004 * i, 3)))
            dets.append(dt(iid, c, [round(10 + 100 * (i % per), 2), 400.0, 30.0, 30.0], round(0.997 - 0.004 * i, 3)))
    g.shuffle(dets)
    return {"images": images, "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_exact_recall(spec, ref):
    for c, n in zip(spec["cats"], EXACT_NPIG):
        assert sum(1 for a in spec["anns"] if a["cat"] == c) == n
    T, R, K, A, M = ref["dims"]
    for t, k, a, m, v in ref["recall"]:
        if a == 0 and m == 2:
            assert v == 1.0, (t, k, v)


def set_ties(g):
    ids = list(range(1, 41))
    cats = [1, 2, 3]
    anns = []
    for iid in ids:
        for _ in range(g.ri(2, 6)):
            box = rand_box(g)
            anns.append(gt(iid, g.pick(cats), box, 0, real_area(g, box)))
    dets = []
    scores = [0.2, 0.4, 0.6, 0.8, 0.95]
    for a in anns:
        for _ in range(g.ri(1, 3)):
            dets.append(dt(a["img"], a["cat"], jitter_box(g, a["box"], g.rf(0.0, 0.4)), g.pick(scores)))
    for _ in range(120):
        dets.append(dt(g.pick(ids), g.pick(cats), rand_box(g), g.pick(scores)))
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_ties(spec, ref):
    assert len(spec["dets"]) >= 400, len(spec["dets"])
    assert len({d["score"] for d in spec["dets"]}) <= 5


def set_maxdets(g):
    ids = list(range(1, 7))
    cats = [1, 2]
    anns, dets = [], []
    for iid in ids:
        mine = []
        for _ in range(10):
            box = rand_box(g)
            mine.append(gt(iid, 1, box, 0, real_area(g, box)))
        anns += mine
        n = g.ri(120, 150)
        k = 0
        while k < n:
            if k % 3 == 0:
                a = g.pick(mine)
                box = jitter_box(g, a["box"], g.rf(0.0, 0.45))
            else:
                box = rand_box(g)
            dets.append(dt(iid, 1, box, round(g.rf(0.01, 0.99), 3)))
            k += 1
        box = rand_box(g)
        anns.append(gt(iid, 2, box, 0, real_area(g, box)))
        dets.append(dt(iid, 2, jitter_box(g, box, 0.1), round(g.rf(0.3, 0.99), 3)))
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_maxdets(spec, ref):
    per = {}
    for d in spec["dets"]:
        if d["category_id"] == 1:
            per[d["image_id"]] = per.get(d["image_id"], 0) + 1
    assert per and all(120 <= v <= 150 for v in per.values()), per


def set_crowds(g):
    ids = list(range(1, 41))
    cats = [1, 2, 4]
    anns = []
    crowd_only = ids[-6:]
    for iid in ids:
        if iid in crowd_only:
            for _ in range(g.ri(1, 2)):
                box = rand_box(g)
                anns.append(gt(iid, g.pick(cats), [box[0], box[1], max(box[2], 60.0), max(box[3], 60.0)], 1, round(box[2] * box[3], 3)))
            continue
        for _ in range(g.ri(1, 3)):
            box = rand_box(g)
            anns.append(gt(iid, g.pick(cats), box, 0, real_area(g, box)))
        for _ in range(g.ri(1, 2)):
            box = rand_box(g)
            anns.append(gt(iid, g.pick(cats), [box[0], box[1], max(box[2], 80.0), max(box[3], 80.0)], 1, round(box[2] * box[3], 3)))
    g.shuffle(anns)
    dets = []
    for a in anns:
        x, y, w, h = a["box"]
        if a["crowd"]:
            for _ in range(g.ri(1, 4)):
                bw, bh = round(w * g.rf(0.1, 0.6), 3), round(h * g.rf(0.1, 0.6), 3)
                dets.append(dt(a["img"], a["cat"], [round(x + g.rf(0, w - bw), 3), round(y + g.rf(0, h - bh), 3), bw, bh], round(g.rf(0.05, 0.99), 3)))
        elif g.f() < 0.8:
            dets.append(dt(a["img"], a["cat"], jitter_box(g, a["box"], g.rf(0.0, 0.4)), round(g.rf(0.05, 0.99), 3)))
    for _ in range(40):
        dets.append(dt(g.pick(ids), g.pick(cats), rand_box(g), round(g.rf(0.05, 0.9), 3)))
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_crowds(spec, ref):
    n = len(spec["anns"])
    assert sum(a["crowd"] for a in spec["anns"]) >= 0.3 * n, "crowd share"
    by_img = {}
    for a in spec["anns"]:
        by_img.setdefault(a["img"], []).append(a["crowd"])
    assert any(all(v) for v in by_img.values()), "no crowd-only image"
    inside = 0
    for d in spec["dets"]:
        for a in spec["anns"]:
            if a["crowd"] and a["img"] == d["image_id"] and a["cat"] == d["category_id"] and bb_iou(d["bbox"], a["box"], 1) >= 0.99:
                inside += 1
                break
    assert inside > 10, inside


def set_nogt(g):
    ids = list(range(1, 11))
    dets = [dt(g.pick(ids), g.pick([1, 2, 3]), rand_box(g), round(g.rf(0.05, 0.99), 3)) for _ in range(25)]
    return {"images": [(i, 640, 480) for i in ids], "cats": [1, 2, 3], "anns": [], "dets": dets, "style": "valid"}


def check_nogt(spec, ref):
    assert ref["stats"] == [-1.0] * 12


def set_emptydets(g):
    ids = list(range(1, 13))
    cats = [2, 5, 7]
    anns = []
    for iid in ids:
        for _ in range(g.ri(1, 4)):
            box = rand_box(g)
            anns.append(gt(iid, g.pick(cats), box, 1 if g.f() < 0.1 else 0, real_area(g, box)))
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": [], "style": "valid"}


def check_emptydets(spec, ref):
    assert any(v == 0.0 for v in ref["stats"]) and any(v == -1.0 for v in ref["stats"]) or ref["stats"][0] == 0.0


def set_catnogt(g):
    ids = [1, 2, 3, 5, 8, 9, 12, 20, 21, 22, 30, 31]
    gt_imgs = [1, 2, 3, 5, 8, 9]
    dt_imgs = [1, 2, 3, 12, 20, 21]   # 5, 8, 9 are GT images without detections; 12, 20, 21 carry detections only
    cats = [1, 2, 3, 4, 5]            # 4 and 5 have no annotation
    anns = []
    for iid in gt_imgs:
        for _ in range(g.ri(1, 3)):
            box = rand_box(g)
            anns.append(gt(iid, g.pick([1, 2, 3]), box, 0, real_area(g, box)))
    dets = []
    for a in anns:
        if a["img"] in dt_imgs:
            dets.append(dt(a["img"], a["cat"], jitter_box(g, a["box"], g.rf(0.0, 0.3)), round(g.rf(0.2, 0.99), 3)))
    for iid in dt_imgs:
        dets.append(dt(iid, g.pick([1, 2, 3]), rand_box(g), round(g.rf(0.1, 0.9), 3)))
        dets.append(dt(iid, 4, rand_box(g), round(g.rf(0.1, 0.9), 3)))   # a category listed without annotation
        dets.append(dt(iid, 99, rand_box(g), round(g.rf(0.1, 0.9), 3)))  # a category that is not listed: dropped
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "valid"}


def check_catnogt(spec, ref):
    assert any(d["category_id"] == 99 for d in spec["dets"])
    assert ref["stats"][0] != -1.0
    T, R, K, A, M = ref["dims"]
    assert any(v == -1.0 for t, k, a, m, v in ref["recall"] if k in (3, 4))   # cats 4, 5 stay -1


def set_jsonstyle(g):
    ids = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 7, 8, 9, 11, 12, 13]
    cats = [1, 2, 3]
    anns = []
    for iid in ids:
        for _ in range(g.ri(1, 4)):
            box = rand_box(g)
            anns.append(gt(iid, g.pick(cats), box, 1 if g.f() < 0.1 else 0, real_area(g, box)))
    g.shuffle(anns)
    dets = []
    for a in anns:
        if not a["crowd"] and g.f() < 0.85:
            dets.append(dt(a["img"], a["cat"], jitter_box(g, a["box"], g.rf(0.0, 0.4)), g.rf(0.05, 0.99)))   # a full double
    for _ in range(25):
        dets.append(dt(g.pick(ids), g.pick(cats), rand_box(g), g.rf(0.01, 0.9)))
    dets.append(dt(10, 1, [0.00001, 0.00002, 30.5, 40.25], 0.5))   # 1e-05 in the text
    g.shuffle(dets)
    return {"images": [(i, 640, 480) for i in ids], "cats": cats, "anns": anns, "dets": dets, "style": "json"}


def check_jsonstyle(spec, ref, text):
    assert "e-05" in text and "1.0" in text and "e1" in text and "\r\n" in text and "\t" in text, "style features"
    assert "segmentation" in text and "extra" in text
    assert 0 < ref["stats"][0] <= 1


BUILDERS = {
    "rand_small": (set_rand_small, check_rand_small, 1001),
    "jitter": (set_jitter, check_jitter, 2002),
    "bounds": (set_bounds, check_bounds, 3003),
    "exact_recall": (set_exact_recall, check_exact_recall, 4004),
    "ties": (set_ties, check_ties, 5005),
    "maxdets": (set_maxdets, check_maxdets, 6006),
    "crowds": (set_crowds, check_crowds, 7007),
    "nogt": (set_nogt, check_nogt, 8008),
    "emptydets": (set_emptydets, check_emptydets, 9009),
    "catnogt": (set_catnogt, check_catnogt, 1010),
    "jsonstyle": (set_jsonstyle, check_jsonstyle, 1111),
}


def build_set(name, conv):
    """(tsv text, dets text, exp text) of one set. A set whose numbers sit within 1e-6 of a 3-decimal rounding
    boundary is rejected and the next seed is taken."""
    build, check, seed0 = BUILDERS[name]
    for attempt in range(64):
        g = Gen(seed0 + attempt)
        spec = build(g)
        perturb(spec)
        dataset = make_dataset(spec["images"], spec["cats"], spec["anns"])
        tsv = conv.convert(dataset)
        text = check_json_text(render_json(spec["dets"]) if spec["style"] == "json" else render_valid(spec["dets"]))
        ref = reference(dataset, text)
        if any(near_rounding_boundary(x) for x in ref["stats"]):
            continue
        if name == "jsonstyle":
            check(spec, ref, text)
        else:
            check(spec, ref)
        return tsv, text, render_exp(ref)
    raise AssertionError("set %s: no seed gave numbers away from the rounding boundaries" % name)


# ---------------------------------------------------------------- consts and roundtrip
def render_consts():
    import numpy as np
    from pycocotools.cocoeval import Params
    p = Params("bbox")
    lines = ["iou\t" + "\t".join(repr(float(x)) for x in p.iouThrs),
             "rec\t" + "\t".join(repr(float(x)) for x in p.recThrs),
             "eps\t" + repr(float(np.spacing(1)))]
    for lbl, rng in zip(p.areaRngLbl, p.areaRng):
        lines.append("area\t%s\t%s\t%s" % (lbl, repr(float(rng[0])), repr(float(rng[1]))))
    lines.append("maxdets\t" + "\t".join(str(int(m)) for m in p.maxDets))
    return "\n".join(lines) + "\n"


ROUNDTRIP = {
    "info": {"description": "reader round trip", "version": "1"},
    "licenses": [],
    "images": [
        {"id": 7, "width": 640, "height": 480, "file_name": "000000000007.jpg", "extra": [1, {"a": None}]},
        {"id": 3, "width": 500, "height": 375, "file_name": "000000000003.jpg"},
    ],
    "categories": [
        {"id": 18, "name": "dog", "supercategory": "animal"},
        {"id": 1, "name": "person é人", "supercategory": "person"},
    ],
    "annotations": [
        {"id": 11, "image_id": 7, "category_id": 18, "bbox": [0.30000000000000004, 702.1057499999998, 1e-05, 10],
         "area": 4321.5, "iscrowd": 1, "segmentation": [[1.5, 2.5, 3.5, 4.5, 5.5, 6.5]], "extra_key": "x"},
        {"id": 12, "image_id": 3, "category_id": 1, "bbox": [100.25, 200.5, 30.125, 40.0625], "area": 987.0, "iscrowd": 0,
         "segmentation": []},
    ],
}


def render_roundtrip_json():
    return json.dumps(ROUNDTRIP, ensure_ascii=False, indent=1) + "\n"


# ---------------------------------------------------------------- all files
def generate(conv):
    """{relative path: bytes} of every golden file, the manifest included."""
    files = {}
    files[GOLD_REL + "/map_consts.txt"] = render_consts().encode("ascii")
    rt_json = render_roundtrip_json()
    files[GOLD_REL + "/map_roundtrip.json"] = rt_json.encode("utf-8")
    files[GOLD_REL + "/map_roundtrip.tsv"] = conv.convert(json.loads(rt_json)).encode("ascii")
    for name in SETS:
        tsv, text, exp = build_set(name, conv)
        files["%s/map_%s.tsv" % (GOLD_REL, name)] = tsv.encode("ascii")
        files["%s/map_%s.json" % (GOLD_REL, name)] = text.encode("utf-8")
        files["%s/map_%s.exp" % (GOLD_REL, name)] = exp.encode("ascii")
    man = ["# written by tools/gen_map_golden.py --write: do not edit"]
    man += ["set\t%s" % s for s in SETS]
    for tool in ("tools/gen_map_golden.py", "tools/coco2tsv.py"):
        with open(os.path.join(ROOT, tool), "rb") as f:
            man.append("tool\t%s\t%016x" % (tool, fnv1a64(f.read())))
    for path in sorted(files):
        man.append("file\t%s\t%d\t%016x" % (path, len(files[path]), fnv1a64(files[path])))
    files[GOLD_REL + "/map_manifest.txt"] = ("\n".join(man) + "\n").encode("ascii")
    return files


def cmd_write():
    versions_ok()
    conv = load_converter()
    files = generate(conv)
    os.makedirs(GOLD, exist_ok=True)
    for path, data in files.items():
        with open(os.path.join(ROOT, path), "wb") as f:
            f.write(data)
    print("wrote %d files under %s" % (len(files), GOLD_REL))
    return 0


def cmd_check():
    versions_ok()
    conv = load_converter()
    files = generate(conv)
    bad = 0
    for path, data in sorted(files.items()):
        full = os.path.join(ROOT, path)
        if not os.path.exists(full):
            print("missing: %s" % path)
            bad += 1
            continue
        with open(full, "rb") as f:
            disk = f.read()
        if disk != data:
            print("differs: %s (disk %d bytes, generated %d)" % (path, len(disk), len(data)))
            bad += 1
    on_disk = {n for n in os.listdir(GOLD) if n.startswith("map_")}
    extra = on_disk - {os.path.basename(p) for p in files}
    for n in sorted(extra):
        print("not generated: %s/%s" % (GOLD_REL, n))
        bad += 1
    if bad:
        print("gen_map_golden --check: FAIL (%d)" % bad)
        return 1
    print("gen_map_golden --check: OK (%d files)" % len(files))
    return 0


# ---------------------------------------------------------------- selftest
def dataset_ok():
    return {"images": [{"id": 5, "width": 10, "height": 20}, {"id": 2, "width": 7, "height": 9}],
            "categories": [{"id": 3, "name": "a"}],
            "annotations": [{"id": 1, "image_id": 2, "category_id": 3, "bbox": [1, 2.5, 3, 4], "area": 12, "iscrowd": 0},
                            {"id": 2, "image_id": 5, "category_id": 3, "bbox": [0.1, 0.2, 0.30000000000000004, 1e-05], "area": 0.5,
                             "iscrowd": 1}]}


def selftest_converter(conv):
    ok = dataset_ok()
    want = ("MAPGT\t1\t2\t1\t2\n"
            "5\t10\t20\n2\t7\t9\n3\n"
            "2\t3\t1.0\t2.5\t3.0\t4.0\t12.0\t0\n"
            "5\t3\t0.1\t0.2\t0.30000000000000004\t1e-05\t0.5\t1\n")
    got = conv.convert(ok)
    assert got == want, "exact text:\n%r\n%r" % (got, want)

    def mutate(f):
        d = copy.deepcopy(ok)
        f(d)
        return d

    def setk(path, value):
        def f(d):
            o = d
            for p in path[:-1]:
                o = o[p]
            o[path[-1]] = value
        return f

    def delk(path):
        def f(d):
            o = d
            for p in path[:-1]:
                o = o[p]
            del o[path[-1]]
        return f

    inf, nan = float("inf"), float("nan")
    rows = [   # (what, dataset, text the message must contain)
        ("top level a list", [], "top level"),
        ("images missing", mutate(delk(["images"])), "'images'"),
        ("categories not a list", mutate(setk(["categories"], {})), "'categories'"),
        ("annotations missing", mutate(delk(["annotations"])), "'annotations'"),
        ("image id bool", mutate(setk(["images", 0, "id"], True)), "image id"),
        ("image id float", mutate(setk(["images", 0, "id"], 5.0)), "image id"),
        ("category id float", mutate(setk(["categories", 0, "id"], 3.5)), "category id"),
        ("width float", mutate(setk(["images", 0, "width"], 10.0)), "width"),
        ("annotation image_id float", mutate(setk(["annotations", 0, "image_id"], 2.0)), "image_id"),
        ("iscrowd bool", mutate(setk(["annotations", 0, "iscrowd"], False)), "iscrowd"),
        ("bbox NaN", mutate(setk(["annotations", 0, "bbox"], [1, 2, nan, 4])), "annotation 1"),
        ("bbox Infinity", mutate(setk(["annotations", 1, "bbox"], [1, inf, 3, 4])), "annotation 2"),
        ("area NaN", mutate(setk(["annotations", 0, "area"], nan)), "annotation 1"),
        ("area huge int", mutate(setk(["annotations", 0, "area"], 10 ** 400)), "annotation 1"),
        ("image id negative", mutate(setk(["images", 1, "id"], -1)), "image id -1"),
        ("image id 2**31", mutate(setk(["images", 1, "id"], 2 ** 31)), "image id 2147483648"),
        ("category id 2**31", mutate(setk(["categories", 0, "id"], 2 ** 31)), "category id 2147483648"),
        ("duplicate image id", mutate(setk(["images", 1, "id"], 5)), "duplicate image id 5"),
        ("duplicate category id", mutate(lambda d: d["categories"].append({"id": 3})), "duplicate category id 3"),
        ("duplicate annotation id", mutate(setk(["annotations", 1, "id"], 1)), "duplicate annotation id 1"),
        ("annotation id 0", mutate(setk(["annotations", 0, "id"], 0)), "annotation id 0"),
        ("annotation id negative", mutate(setk(["annotations", 0, "id"], -4)), "annotation id -4"),
        ("width 0", mutate(setk(["images", 0, "width"], 0)), "image 5 width"),
        ("height 0", mutate(setk(["images", 1, "height"], 0)), "image 2 height"),
        ("unlisted image", mutate(setk(["annotations", 0, "image_id"], 99)), "image_id 99"),
        ("unlisted category", mutate(setk(["annotations", 1, "category_id"], 77)), "category_id 77"),
        ("bbox of 3", mutate(setk(["annotations", 0, "bbox"], [1, 2, 3])), "annotation 1"),
        ("bbox of 5", mutate(setk(["annotations", 0, "bbox"], [1, 2, 3, 4, 5])), "annotation 1"),
        ("bbox with a string", mutate(setk(["annotations", 0, "bbox"], [1, 2, "3", 4])), "annotation 1"),
        ("bbox with a bool", mutate(setk(["annotations", 0, "bbox"], [1, 2, True, 4])), "annotation 1"),
        ("iscrowd 2", mutate(setk(["annotations", 1, "iscrowd"], 2)), "annotation 2"),
        ("key missing: area", mutate(delk(["annotations", 0, "area"])), "'area'"),
        ("an image that is not an object", mutate(setk(["images", 0], 5)), "images[0]"),
    ]
    for what, ds, needle in rows:
        try:
            conv.convert(ds)
        except conv.Refusal as e:
            assert needle in str(e), "%s: message %r lacks %r" % (what, str(e), needle)
        else:
            raise AssertionError("%s: not refused" % what)
    return len(rows) + 1


def selftest_limits(conv):
    # the reader's limits, with the constants lowered: a dataset with 2 images, 1 category, 2 annotations
    saved = (conv.MAX_IMAGES, conv.MAX_CATS, conv.MAX_ANNS)
    try:
        for lim in ((1, 10, 10), (10, 0, 10), (10, 10, 1)):
            conv.MAX_IMAGES, conv.MAX_CATS, conv.MAX_ANNS = lim
            try:
                conv.convert(dataset_ok())
            except conv.Refusal as e:
                assert "exceed" in str(e), str(e)
            else:
                raise AssertionError("limits %r: not refused" % (lim,))
    finally:
        conv.MAX_IMAGES, conv.MAX_CATS, conv.MAX_ANNS = saved
    return 3


def selftest_main(conv):
    """The command line of the converter: exit status, message, and no output file on a refusal."""
    import tempfile
    n = 0
    with tempfile.TemporaryDirectory() as d:
        def put(name, data):
            path = os.path.join(d, name)
            with open(path, "wb") as f:
                f.write(data)
            return path

        def run(argv, rc, needle=None):
            err = io.StringIO()
            old = sys.stderr
            sys.stderr = err
            try:
                got = conv.main(["coco2tsv"] + argv)
            finally:
                sys.stderr = old
            assert got == rc, "%r: exit %r, expected %r (%s)" % (argv, got, rc, err.getvalue())
            if needle is not None:
                assert needle in err.getvalue(), "%r: message %r lacks %r" % (argv, err.getvalue(), needle)
            return err.getvalue()

        out = os.path.join(d, "out.tsv")
        good = put("good.json", json.dumps(dataset_ok()).encode())
        run([good, out], 0)
        with open(out, "rb") as f:
            assert f.read().decode() == conv.convert(dataset_ok())
        n += 1
        before = open(out, "rb").read()
        for name, data, needle in (
            ("nan.json", b'{"images": [], "categories": [], "annotations": [], "x": NaN}', "NaN"),
            ("inf.json", b'{"images": [], "categories": [], "annotations": [], "x": -Infinity}', "Infinity"),
            ("utf8.json", b'{"images": [\xff], "categories": [], "annotations": []}', "UTF-8"),
            ("trunc.json", b'{"images": [', "not JSON"),
            ("dup.json", json.dumps(dict(dataset_ok(), images=[{"id": 1, "width": 1, "height": 1}] * 2)).encode(), "duplicate image id 1"),
        ):
            path = put(name, data)
            msg = run([path, out], 1, needle)
            assert msg.startswith("coco2tsv: "), msg
            assert open(out, "rb").read() == before, "a refusal touched the output file"
            fresh = os.path.join(d, name + ".tsv")
            run([path, fresh], 1, needle)
            assert not os.path.exists(fresh), "a refusal left an output file"
            n += 1
        run([os.path.join(d, "missing.json"), out], 1)
        run([], 2, "usage")
        run([good], 2, "usage")
        # a destination that cannot be written: a message, exit 1, no traceback
        run([good, os.path.join(d, "no_such_dir", "out.tsv")], 1, "cannot write")
        n += 3
    return n


def selftest_perturb():
    # an IoU 1e-10 off a threshold is moved, an exact one stays
    for d, expect_move in (([0, 0, 100, 50.00000001], True), ([0, 0, 10, 5], False)):
        spec = {"anns": [gt(1, 1, [0, 0, 10 if d[2] == 10 else 100, 10 if d[2] == 10 else 100])], "dets": [dt(1, 1, d, 0.5)]}
        if d[3] == 50.00000001:
            iou = bb_iou(d, spec["anns"][0]["box"], 0)
            assert abs(iou - 0.5) < 1e-9 and iou != 0.5, iou
        moved = perturb(spec)
        assert (moved > 0) == expect_move, (d, moved)
        for a in spec["anns"]:
            assert not near_threshold(bb_iou(spec["dets"][0]["bbox"], a["box"], a["crowd"]))
    return 2


def cmd_selftest():
    versions_ok()
    conv = load_converter()
    n = selftest_converter(conv)
    n += selftest_limits(conv)
    n += selftest_main(conv)
    n += selftest_perturb()
    a = generate(conv)
    b = generate(conv)
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a), "two generations differ"
    print("gen_map_golden --selftest: OK (%d converter, command-line and perturbation checks, two identical generations of %d files)" % (n, len(a)))
    return 0


def main(argv):
    if len(argv) == 2 and argv[1] == "--write":
        return cmd_write()
    if len(argv) == 2 and argv[1] == "--check":
        return cmd_check()
    if len(argv) == 2 and argv[1] == "--selftest":
        return cmd_selftest()
    sys.stderr.write("usage: gen_map_golden.py --write | --check | --selftest\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
