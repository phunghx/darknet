#!/usr/bin/env python3
"""Golden files for the C mask code (src/rle.c) and mask AP (src/map.c, iou_type segm), made with pycocotools
2.0.11 and numpy 2.5.5.

    gen_segm_golden.py --write      write tests/golden/rle_*, segm_* (and the manifest)
    gen_segm_golden.py --check      regenerate in memory and compare with the files on disk
    gen_segm_golden.py --selftest   the converter's refusal table, the hand values of the spec against pycocotools,
                                    the plain-arithmetic port of rleFrPoly, determinism

Run it with the evaluation venv, isolated: /Volumes/family/Research/YOLO-data/venv-eval/bin/python -I
(-I drops this script's directory from sys.path, so tools/coco2tsv.py and tools/gen_map_golden.py are loaded by path).

The reference is pycocotools only: pycocotools._mask (frPoly for polygons of 1 or 2 points and for odd lengths,
which mu.frPyObjects refuses; frUncompressedRLE; encode, decode, area, toBbox, merge, iou), pycocotools.mask, and
COCOeval(..., 'segm') on in-memory COCO() objects, the detections read back with json.loads from the very text
written (as tools/gen_map_golden.py does). Randomness is random.Random(seed).random() only; numpy only for the
deterministic shifts, dilations and erosions of masks. Two --write runs give identical bytes.

Files (tests/golden/):
    rle_poly.txt     poly   <h> <w> <x,y,x,y,...>  <counts>  <string>          polygon -> RLE (frPoly)
    rle_mask.txt     mask   <h> <w> <bits, column major> <counts> <string> <area> <x,y,w,h>
    rle_merge.txt    merge  <h> <w> <polygon;polygon;...> <counts> <string>      union of the polygons
    rle_iou.txt      iou    <nd> <ng> <crowd bits or -> <h>x<w>:<string> ... (dts, gts) <values, dt-major>
    rle_string.txt   string <counts> <string>
    segm_<set>.tsv   the ground truth (MAPGT version 2), .json the detections, .exp what pycocotools says
    segm_jitter_v1.tsv, segm_jitter_bbox.json/.exp   the box view of the jitter set (statement 35)
    segm_roundtrip.json/.tsv   the reader round trip
    segm_manifest.txt   the sets and the size and FNV-1a 64 of every file and of the three tools
"""
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GOLD = os.path.join(ROOT, "tests", "golden")
GOLD_REL = "tests/golden"

SETS = ["masks_small", "jitter", "bounds", "boundsbox", "ties", "maxdets", "crowds", "nogt", "emptydets", "catnogt",
        "polygons", "boxmode", "jsonstyle", "emptymask"]


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = load("coco2tsv")
gm = load("gen_map_golden")
Gen = gm.Gen
fnv1a64 = gm.fnv1a64

import numpy as np                       # noqa: E402  (after the loads: -I has no script dir on sys.path)
from pycocotools import _mask as pm      # noqa: E402
from pycocotools import mask as mu       # noqa: E402
from pycocotools.coco import COCO        # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402


# ---------------------------------------------------------------- pycocotools wrappers
def sstr(r):
    c = r["counts"]
    return c.decode("ascii") if isinstance(c, bytes) else c


def runs_of_flat(flat):
    n = len(flat)
    ch = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], ch, [n]))
    runs = np.diff(bounds).tolist()
    if flat[0] == 1:
        runs = [0] + runs
    return [int(v) for v in runs]


def counts_of(r):
    """The run list of an RLE (a dict with a string): decoded by pycocotools, cut into runs, and checked to
    encode back to the same string, so the list is the canonical one."""
    a = mu.decode({"size": list(r["size"]), "counts": r["counts"]})
    runs = runs_of_flat(a.flatten(order="F"))
    back = mu.encode(np.asfortranarray(a))
    assert sstr(back) == sstr(r), (runs, sstr(back), sstr(r))
    return runs


def poly_rle(p, h, w):
    """pycocotools' rleFrPoly of one polygon (n numbers: k = n div 2 points): a dict with a bytes string."""
    return pm.frPoly([[float(v) for v in p]], h, w)[0]


def enc(mask):
    """A 0/1 numpy array (h, w) -> {"size": [h, w], "counts": str} by pycocotools' encode."""
    r = mu.encode(np.asfortranarray(np.asarray(mask, dtype=np.uint8)))
    return {"size": [int(r["size"][0]), int(r["size"][1])], "counts": sstr(r)}


def dec(r):
    return mu.decode({"size": list(r["size"]), "counts": r["counts"]})


def ann_rle(seg, h, w):
    """coco.py annToRLE: polygons are rasterised and merged; uncompressed counts become a string; a string stays."""
    if type(seg) is list:
        return mu.merge(mu.frPyObjects(seg, h, w))
    if type(seg["counts"]) is list:
        return mu.frPyObjects(seg, h, w)
    return seg


def str_rle(r):
    """A pycocotools RLE (bytes counts) as {"size", "counts": str}."""
    return {"size": [int(r["size"][0]), int(r["size"][1])], "counts": sstr(r)}


def fmt(v):
    return repr(float(v))


def nums(p):
    return ",".join(fmt(v) for v in p)


# ---------------------------------------------------------------- plain / fused port of rleFrPoly
def port_frpoly(xy, h, w, fused):
    """rleFrPoly written out in Python. fused=False: plain double arithmetic (what a compiler without FMA
    contraction makes of the C source); fused=True: fma at the three sites of spec D3. Returns the counts."""
    k = len(xy) // 2
    scale = 5.0

    def sc(v):
        return int(math.fma(scale, v, 0.5)) if fused else int(scale * v + 0.5)

    x = [sc(xy[2 * j]) for j in range(k)]
    y = [sc(xy[2 * j + 1]) for j in range(k)]
    x.append(x[0])
    y.append(y[0])
    u, v = [], []
    for j in range(k):
        xs, xe, ys, ye = x[j], x[j + 1], y[j], y[j + 1]
        dx, dy = abs(xe - xs), abs(ys - ye)
        flip = (dx >= dy and xs > xe) or (dx < dy and ys > ye)
        if flip:
            xs, xe, ys, ye = xe, xs, ye, ys
        if dx == 0 and dy == 0:
            s = 0.0
        elif dx >= dy:
            s = (ye - ys) / dx
        else:
            s = (xe - xs) / dy
        if dx >= dy:
            for d in range(dx + 1):
                t = dx - d if flip else d
                u.append(t + xs)
                v.append(int(math.fma(s, t, ys) + 0.5) if fused else int(ys + s * t + 0.5))
        else:
            for d in range(dy + 1):
                t = dy - d if flip else d
                v.append(t + ys)
                u.append(int(math.fma(s, t, xs) + 0.5) if fused else int(xs + s * t + 0.5))
    pts = []
    for j in range(1, len(u)):
        if u[j] != u[j - 1]:
            xd = float(u[j] if u[j] < u[j - 1] else u[j] - 1)
            xd = (xd + 0.5) / scale - 0.5
            if math.floor(xd) != xd or xd < 0 or xd > w - 1:
                continue
            yd = float(v[j] if v[j] < v[j - 1] else v[j - 1])
            yd = (yd + 0.5) / scale - 0.5
            if yd < 0:
                yd = 0.0
            elif yd > h:
                yd = float(h)
            yd = math.ceil(yd)
            pts.append(int(xd) * h + int(yd))
    pts.append(h * w)
    pts.sort()
    a, p = [], 0
    for t in pts:
        a.append(t - p)
        p = t
    b = [a[0]]
    j = 1
    while j < len(a):
        if a[j] > 0:
            b.append(a[j])
            j += 1
        else:
            j += 1
            if j < len(a):
                b[-1] += a[j]
                j += 1
    return b


def has_zero_length_edge(xy):
    k = len(xy) // 2
    x = [int(math.fma(5.0, xy[2 * j], 0.5)) for j in range(k)]
    y = [int(math.fma(5.0, xy[2 * j + 1], 0.5)) for j in range(k)]
    x.append(x[0])
    y.append(y[0])
    return any(x[j] == x[j + 1] and y[j] == y[j + 1] for j in range(k))


# ---------------------------------------------------------------- polygon goldens (statement 17)
def rand_pt(g, W, H):
    return g.rf(0, W), g.rf(0, H)


def box_corners(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def poly_cases(g):
    """(h, w, [numbers]) for rle_poly.txt: the hand cases of the spec, then every kind of statement 17."""
    cases = []

    def add(h, w, p):
        cases.append((h, w, [float(v) for v in p]))

    # the hand cases of the spec (P1, P3, P4, statements 4-9)
    add(6, 8, [1, 1, 4, 1, 4, 3, 1, 3])
    add(4, 4, [0, 0, 3, 0, 0, 3])
    add(6, 8, [1, 1, 1, 1, 4, 1, 4, 3, 1, 3])
    add(6, 8, [1, 1, 4, 1, 4, 3, 1, 3, 1, 3])
    add(6, 8, [1, 3, 4, 3, 4, 1, 1, 1])
    add(6, 8, [1, 1, 4, 1, 4, 3, 1, 3, 9])
    add(6, 8, [2.5, 2.5])
    add(6, 8, [2.5, 2.5, 3.5, 3.5])
    add(6, 8, [2.5, 2.5] * 4)
    add(6, 8, [1, 1, 2, 2, 3, 3, 4, 4])
    add(6, 8, [2.0, 2.0, 2.1, 2.0, 2.1, 2.1, 2.0, 2.1])
    add(6, 8, box_corners(0, 0, 8, 6))
    add(6, 8, box_corners(-3, -3, 20, 20))
    add(6, 8, box_corners(-2, 1, 3, 4))
    add(6, 8, box_corners(6, 1, 10, 3))
    add(6, 8, box_corners(1, 4, 4, 9))
    add(6, 8, box_corners(1, -3, 4, 2))
    add(6, 8, box_corners(-5, -5, -1, -1))
    add(6, 8, box_corners(1.5, 1.5, 3.5, 3.5))
    add(6, 8, box_corners(1.2, 1.2, 3.4, 2.8))
    add(6, 8, [0, 0, 4, 0, 4, 4, 1, 3])
    add(6, 8, [0, 0, 5, 0, 5, 5, 9])
    add(6, 8, [0, 0, 5, 0, 5, 5])
    add(6, 6, [3.5, 0.9, 0.9, 4.7, 0.7, 5.7])
    add(6, 6, [5.9, 0.2, 4.2, 4.8, 0.4, 5.3])
    add(100, 100, box_corners(10, 10, 60, 60))
    add(100, 100, box_corners(10, 10, 60, 60))
    add(6, 8, [1.5, 2.5, 4.5, 2.5, 4.5, 4.5, 1.5, 4.5])

    # tiny, collinear, one and two points, equal points, odd counts
    for _ in range(60):
        h, w = g.ri(2, 30), g.ri(2, 30)
        cx, cy = g.rf(0, w), g.rf(0, h)
        r = g.rf(0.01, 0.3)
        add(h, w, [cx, cy, cx + r, cy, cx + r * 0.5, cy + r])   # a triangle inside one pixel
    for n in range(70):   # collinear
        h, w = g.ri(2, 30), g.ri(2, 30)
        x0, y0 = g.rf(-2, w + 2), g.rf(-2, h + 2)
        dx, dy = g.rf(-8, 8), g.rf(-8, 8)
        if n % 4 == 0:
            dy = 0.0
        elif n % 4 == 1:
            dx = 0.0
        elif n % 4 == 2:
            dy = dx
        p = []
        for i in range(g.ri(3, 6)):
            tt = g.f()
            p += [x0 + dx * tt, y0 + dy * tt]
        add(h, w, p)
    for _ in range(40):   # one point
        h, w = g.ri(1, 30), g.ri(1, 30)
        add(h, w, [g.rf(-3, w + 3), g.rf(-3, h + 3)])
    for _ in range(40):   # two points
        h, w = g.ri(1, 30), g.ri(1, 30)
        add(h, w, [g.rf(-3, w + 3), g.rf(-3, h + 3), g.rf(-3, w + 3), g.rf(-3, h + 3)])
    for _ in range(40):   # equal points
        h, w = g.ri(1, 30), g.ri(1, 30)
        px, py = g.rf(-1, w + 1), g.rf(-1, h + 1)
        add(h, w, [px, py] * g.ri(2, 7))
    for _ in range(50):   # an odd count: the last number is ignored (k = n div 2)
        h, w = g.ri(2, 30), g.ri(2, 30)
        n = 2 * g.ri(2, 6) + 1
        add(h, w, [g.rf(-2, w + 2) if i % 2 == 0 else g.rf(-2, h + 2) for i in range(n)])
    # convex: a box with its corners moved
    for _ in range(70):
        h, w = g.ri(4, 40), g.ri(4, 40)
        x0, y0 = g.rf(0, w * 0.5), g.rf(0, h * 0.5)
        x1, y1 = g.rf(x0 + 1, w), g.rf(y0 + 1, h)
        j = 0.25
        p = []
        for (cx, cy) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            p += [cx + (g.f() * 2 - 1) * j * (x1 - x0), cy + (g.f() * 2 - 1) * j * (y1 - y0)]
        add(h, w, p)
    # concave: an L, a U and a notched box, with fractional corners
    for n in range(70):
        h, w = g.ri(6, 40), g.ri(6, 40)
        x0, y0 = g.rf(0, 3), g.rf(0, 3)
        x1, y1 = g.rf(w * 0.5, w), g.rf(h * 0.5, h)
        mx, my = g.rf(x0 + 1, x1 - 0.5), g.rf(y0 + 1, y1 - 0.5)
        if n % 3 == 0:
            p = [x0, y0, mx, y0, mx, my, x1, my, x1, y1, x0, y1]
        elif n % 3 == 1:
            p = [x0, y0, x1, y0, x1, y1, mx, y1, mx, my, x0 + 0.5, my, x0 + 0.5, y1, x0, y1]
        else:
            p = [x0, y0, mx, y0, mx, my, mx + 1, my, mx + 1, y0, x1, y0, x1, y1, x0, y1]
        add(h, w, p)
    # self-intersecting: random points in or around the image
    for _ in range(80):
        h, w = g.ri(3, 40), g.ri(3, 40)
        k = g.ri(3, 8)
        add(h, w, [v for _ in range(k) for v in rand_pt(g, w, h)])
    # negative and outside
    for _ in range(60):
        h, w = g.ri(2, 30), g.ri(2, 30)
        k = g.ri(3, 6)
        add(h, w, [v for _ in range(k) for v in (g.rf(-15, 3), g.rf(-15, h + 3))])
    for _ in range(60):
        h, w = g.ri(2, 30), g.ri(2, 30)
        k = g.ri(3, 6)
        add(h, w, [v for _ in range(k) for v in (g.rf(w - 3, w + 25), g.rf(-5, h + 25))])
    # long-digit fractional and integer
    for _ in range(70):
        h, w = g.ri(2, 40), g.ri(2, 40)
        k = g.ri(3, 7)
        add(h, w, [v for _ in range(k) for v in (g.rf(0, w), g.rf(0, h))])
    for _ in range(60):
        h, w = g.ri(2, 40), g.ri(2, 40)
        k = g.ri(3, 7)
        add(h, w, [v for _ in range(k) for v in (float(g.ri(-2, w + 2)), float(g.ri(-2, h + 2)))])
    # multiples of 0.1, 0.2, 0.25 and 0.5: the scaled value sits on a rounding boundary
    for n in range(70):
        h, w = g.ri(2, 30), g.ri(2, 30)
        step = (0.1, 0.2, 0.25, 0.5)[n % 4]
        k = g.ri(3, 6)
        add(h, w, [v for _ in range(k) for v in (round(g.ri(0, int(w / step)) * step, 3), round(g.ri(0, int(h / step)) * step, 3))])
    # repeated vertices
    for _ in range(60):
        h, w = g.ri(3, 30), g.ri(3, 30)
        base = [v for _ in range(g.ri(3, 5)) for v in rand_pt(g, w, h)]
        p = []
        for i in range(0, len(base), 2):
            for _ in range(g.ri(1, 3)):
                p += [base[i], base[i + 1]]
        add(h, w, p)
    # a slanted closing edge: the last vertex is far from the first
    for _ in range(50):
        h, w = g.ri(4, 40), g.ri(4, 40)
        x0, y0 = g.rf(0, w * 0.3), g.rf(0, h * 0.3)
        add(h, w, [x0, y0, g.rf(w * 0.6, w), y0, g.rf(w * 0.6, w), g.rf(h * 0.6, h), g.rf(x0, w * 0.5), g.rf(h * 0.5, h)])
    # 1 x N and N x 1 images
    for _ in range(60):
        n = g.ri(1, 30)
        h, w = (1, n) if g.f() < 0.5 else (n, 1)
        k = g.ri(2, 5)
        add(h, w, [v for _ in range(k) for v in (g.rf(-1, w + 1), g.rf(-1, h + 1))])
    # full cover and a polygon that covers the image in part
    for _ in range(30):
        h, w = g.ri(1, 30), g.ri(1, 30)
        m = g.rf(0, 3)
        add(h, w, box_corners(-m, -m, w + m, h + m))
    # polygons that need fma: found by search, a plain-arithmetic port must differ from pycocotools on each
    found = 0
    tries = 0
    gs = Gen(97531)
    while found < 18 and tries < 60000:
        tries += 1
        h, w = gs.ri(24, 40), gs.ri(24, 40)
        k = gs.ri(5, 8)
        if tries % 2:
            p = [v for _ in range(k) for v in (round(gs.rf(0, w), 1), round(gs.rf(0, h), 1))]
        else:
            p = [v for _ in range(k) for v in (gs.rf(0, w), gs.rf(0, h))]
        ref = counts_of(poly_rle(p, h, w))
        if port_frpoly(p, h, w, False) != ref:
            add(h, w, p)
            found += 1
    assert found >= 18, "only %d polygons that need fma in %d tries" % (found, tries)
    assert len(cases) >= 650, len(cases)
    return cases


def render_poly(cases):
    lines = []
    for h, w, p in cases:
        r = poly_rle(p, h, w)
        lines.append("poly\t%d\t%d\t%s\t%s\t%s" % (h, w, nums(p), ",".join(str(c) for c in counts_of(r)), sstr(r)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- mask goldens (statement 18)
def mask_cases(g):
    cases = []

    def add(a):
        a = np.asarray(a, dtype=np.uint8)
        cases.append(a)

    add([[0, 1, 0], [0, 1, 1], [1, 1, 0], [0, 0, 0]])   # the 4x3 mask of the spec
    add(np.zeros((3, 2)))
    add(np.ones((3, 2)))
    add([[1]])
    add([[0]])
    for _ in range(150):
        h, w = g.ri(1, 14), g.ri(1, 14)
        kind = g.ri(0, 9)
        a = np.zeros((h, w), dtype=np.uint8)
        if kind == 0:    # a rectangle
            y0, x0 = g.ri(0, h - 1), g.ri(0, w - 1)
            y1, x1 = g.ri(y0 + 1, h), g.ri(x0 + 1, w)
            a[y0:y1, x0:x1] = 1
        elif kind in (1, 2, 3):   # noise of three densities
            dens = (0.15, 0.5, 0.85)[kind - 1]
            for y in range(h):
                for x in range(w):
                    a[y, x] = 1 if g.f() < dens else 0
        elif kind == 4:  # empty
            pass
        elif kind == 5:  # full
            a[:, :] = 1
        elif kind == 6:  # 1 x N
            h, w = 1, g.ri(1, 14)
            a = np.array([[1 if g.f() < 0.5 else 0 for _ in range(w)]], dtype=np.uint8)
        elif kind == 7:  # N x 1
            h, w = g.ri(1, 14), 1
            a = np.array([[1 if g.f() < 0.5 else 0] for _ in range(h)], dtype=np.uint8)
        elif kind == 8:  # stripes, by column or by row
            per = g.ri(1, 3)
            if g.f() < 0.5:
                a = np.array([[1 if (x // per) % 2 == 0 else 0 for x in range(w)] for y in range(h)], dtype=np.uint8)
            else:
                a = np.array([[1 if (y // per) % 2 == 0 else 0 for x in range(w)] for y in range(h)], dtype=np.uint8)
        else:            # a pixel in a corner, or on the last column and row
            y, x = (0, 0) if g.f() < 0.5 else (h - 1, w - 1)
            a[y, x] = 1
        add(a)
    assert len(cases) >= 150
    return cases


def render_mask(cases):
    lines = []
    for a in cases:
        h, w = a.shape
        r = enc(a)
        bits = "".join(str(int(v)) for v in a.flatten(order="F"))
        bb = [int(v) for v in mu.toBbox(r)]
        lines.append("mask\t%d\t%d\t%s\t%s\t%s\t%d\t%s" % (h, w, bits, ",".join(str(c) for c in counts_of(r)), r["counts"], int(mu.area(r)),
                                                           ",".join(str(v) for v in bb)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- merge goldens (statement 19)
def merge_cases(g):
    cases = []
    for n in range(130):
        h, w = g.ri(2, 20), g.ri(2, 20)
        k = g.ri(2, 6)
        polys = []
        base = None
        for i in range(k):
            kind = g.ri(0, 5)
            if i > 0 and kind == 0 and base is not None:      # identical to an earlier polygon
                polys.append(list(polys[g.ri(0, len(polys) - 1)]))
                continue
            if i > 0 and kind == 1:                           # an empty polygon: two points
                polys.append([g.rf(0, w), g.rf(0, h), g.rf(0, w), g.rf(0, h)])
                continue
            x0, y0 = g.rf(0, w * 0.7), g.rf(0, h * 0.7)
            x1, y1 = g.rf(x0 + 0.5, w + 1), g.rf(y0 + 0.5, h + 1)
            if kind == 2 and base is not None:                # nested in the first
                bx0, by0, bx1, by1 = base
                x0, y0 = g.rf(bx0, (bx0 + bx1) / 2), g.rf(by0, (by0 + by1) / 2)
                x1, y1 = g.rf((bx0 + bx1) / 2, bx1), g.rf((by0 + by1) / 2, by1)
            if g.f() < 0.5:
                x0, y0, x1, y1 = [float(round(v)) for v in (x0, y0, x1, y1)]
            polys.append(box_corners(x0, y0, x1, y1) if g.f() < 0.7 else [x0, y0, x1, y0, (x0 + x1) / 2, y1])
            if base is None:
                base = (x0, y0, x1, y1)
        if len(polys[0]) <= 4:    # frPyObjects reads the first polygon's length: it must be a polygon
            polys[0] = box_corners(0.0, 0.0, 1.0, 1.0)
        cases.append((h, w, polys))
    cases.append((6, 8, [box_corners(0, 0, 2, 2), box_corners(4, 3, 6, 5)]))   # the hand case of statement 11
    return cases


def render_merge(cases):
    lines = []
    for h, w, polys in cases:
        r = str_rle(mu.merge(mu.frPyObjects([[float(v) for v in p] for p in polys], h, w)))
        lines.append("merge\t%d\t%d\t%s\t%s\t%s" % (h, w, ";".join(nums(p) for p in polys), ",".join(str(c) for c in counts_of(r)), r["counts"]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- IoU goldens (statement 20)
def rand_mask(g, h, w, kind):
    a = np.zeros((h, w), dtype=np.uint8)
    if kind == 0:
        y0, x0 = g.ri(0, h - 1), g.ri(0, w - 1)
        a[y0:g.ri(y0 + 1, h), x0:g.ri(x0 + 1, w)] = 1
    elif kind == 1:
        for y in range(h):
            for x in range(w):
                a[y, x] = 1 if g.f() < 0.4 else 0
    elif kind == 2:
        pass
    elif kind == 3:
        a[:, :] = 1
    else:
        y0, x0 = g.ri(0, h - 1), g.ri(0, w - 1)
        a[y0:min(h, y0 + g.ri(1, 3)), x0:min(w, x0 + g.ri(1, 3))] = 1
    return a


def iou_cases(g):
    cases = []
    for n in range(80):
        h, w = g.ri(1, 6), g.ri(1, 6)
        nd, ng = g.ri(1, 6), g.ri(1, 6)
        mism = n % 8 == 3
        dts, gts = [], []
        for i in range(nd):
            hh, ww = (g.ri(1, 6), g.ri(1, 6)) if mism and i % 2 == 0 else (h, w)
            dts.append(rand_mask(g, hh, ww, g.ri(0, 4)))
        for j in range(ng):
            gts.append(rand_mask(g, h, w, g.ri(0, 4)))
        crowd = [1 if g.f() < 0.35 else 0 for _ in range(ng)]
        cases.append((dts, gts, crowd))
    # touching boxes (6x8: columns 0 and 1) and disjoint boxes
    z = np.zeros((6, 8), dtype=np.uint8)
    a = z.copy()
    a[:, 0] = 1
    b = z.copy()
    b[:, 1] = 1
    c = z.copy()
    c[0:2, 4:6] = 1
    cases.append(([a], [b, c], [0, 0]))
    cases.append(([a, c], [b, a], [1, 0]))
    assert sum(1 for dts, gts, cr in cases if any(d.shape != gts[0].shape for d in dts)) >= 8
    return cases


def render_iou(cases):
    lines = []
    for dts, gts, crowd in cases:
        dr = [enc(d) for d in dts]
        gr = [enc(x) for x in gts]
        v = mu.iou(dr, gr, crowd)
        assert v.shape == (len(dts), len(gts))
        toks = ["%dx%d:%s" % (r["size"][0], r["size"][1], r["counts"]) for r in dr + gr]
        lines.append("iou\t%d\t%d\t%s\t%s\t%s" % (len(dts), len(gts), "".join(str(c) for c in crowd), "\t".join(toks),
                                                  ",".join(fmt(x) for x in v.flatten())))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- string goldens (statement 21)
def string_cases(g):
    cases = [[7, 2, 4, 2, 4, 2, 27], [2, 1, 1, 3, 2, 1, 2], [5, 30, 5, 10, 8], [1000, 1, 1, 1, 1], [4294967295], [7, 2, 9, 2, 1], [7, 2, 4, 2],
             [0], [0, 0, 0, 0], [1], [0, 4294967295, 0, 4294967295, 4294967295]]
    for k in range(33):
        base = 1 << k
        for d in (-1, 0, 1):
            v = base + d
            if 0 <= v <= 4294967295:
                cases.append([v])
                cases.append([3, v, 5, 2])
    while len(cases) < 220:
        n = g.ri(1, 9)
        mode = g.ri(0, 3)
        lst = []
        for i in range(n):
            k = g.ri(0, 32)
            v = min(4294967295, int(g.f() * (1 << k)))
            if mode == 1 and lst:
                v = max(0, lst[-1] - g.ri(0, 1 << min(k, 20)))      # descending
            elif mode == 2 and lst:
                v = min(4294967295, lst[-1] + g.ri(0, 1 << min(k, 20)))   # ascending
            elif mode == 3 and g.f() < 0.4:
                v = 0
            lst.append(v)
        cases.append(lst)
    return cases


def py_from_string(s):
    """rleFrString written out in Python (exact integers: the sign extension never overflows)."""
    cnts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def render_string(cases):
    """string <counts> <string>. The string is pycocotools' rleToString. Its rleFrString shifts an int by 5 * 7 = 35 when
    a delta needs 7 groups and is negative (counts[i] - counts[i-2] < -2**29): such a list reads back wrongly through
    pycocotools (the C code reads it exactly). Every list is checked with the exact Python port, and with pycocotools'
    area where that decoder is right."""
    lines = []
    for c in cases:
        r = pm.frUncompressedRLE([{"size": [1, 1], "counts": c}], 1, 1)[0]
        s = sstr(r)
        assert py_from_string(s) == c, (c, s)
        odd = sum(c[1::2])
        wrap = any(i > 2 and c[i] - c[i - 2] < -(1 << 29) for i in range(len(c)))
        if odd < 1 << 32:
            same = int(mu.area({"size": [1, 1], "counts": s})) == odd
            assert same or wrap, (c, s)
        lines.append("string\t%s\t%s" % (",".join(str(v) for v in c), s))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- masks and scenes
def blank(h, w):
    return np.zeros((h, w), dtype=np.uint8)


def rect_mask(h, w, x0, y0, x1, y1):
    a = blank(h, w)
    a[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    return a


def shift(m, dx, dy):
    h, w = m.shape
    r = blank(h, w)
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    if ye > ys and xe > xs:
        r[ys:ye, xs:xe] = m[ys - dy:ye - dy, xs - dx:xe - dx]
    return r


def dilate(m):
    p = np.pad(m, 1)
    return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]).astype(np.uint8)


def erode(m):
    p = np.pad(m, 1)
    return (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]).astype(np.uint8)


def mask_iou(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 0.0


def rand_rect(g, W, H, lo, hi):
    w = g.ri(lo, max(lo, min(hi, W - 2)))
    h = g.ri(lo, max(lo, min(hi, H - 2)))
    x = g.ri(0, W - w)
    y = g.ri(0, H - h)
    return x, y, x + w, y + h


OCT = [(1.0, 0.0), (0.7, 0.7), (0.0, 1.0), (-0.7, 0.7), (-1.0, 0.0), (-0.7, -0.7), (0.0, -1.0), (0.7, -0.7)]


def blob_poly(g, cx, cy, rx, ry):
    """3 to 8 of the eight directions, in order, with a radial jitter: no libm in a golden."""
    k = g.ri(4, 8)
    idx = sorted({g.ri(0, 7) for _ in range(k)} | {0, 2, 4, 6})
    p = []
    for i in idx:
        r = 0.75 + 0.25 * g.f()
        p += [cx + rx * OCT[i][0] * r, cy + ry * OCT[i][1] * r]
    return p


def rect_poly(g, x0, y0, x1, y1, frac=True):
    if frac:
        return box_corners(x0 + g.rf(-0.4, 0.4), y0 + g.rf(-0.4, 0.4), x1 + g.rf(-0.4, 0.4), y1 + g.rf(-0.4, 0.4))
    return box_corners(float(x0), float(y0), float(x1), float(y1))


def perturb_mask(g, m, other=None):
    h, w = m.shape
    op = g.ri(0, 5)
    dx, dy = g.ri(-3, 3), g.ri(-3, 3)
    if op == 0:
        return shift(m, dx, dy)
    if op == 1:
        return dilate(m)
    if op == 2:
        return erode(m)
    if op == 3:
        return dilate(shift(m, dx, dy))
    if op == 4:
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            return m.copy()
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        bw, bh = x1 - x0, y1 - y0
        hw, hh = max(1, int(bw * g.rf(0.2, 0.5))), max(1, int(bh * g.rf(0.2, 0.5)))
        hx, hy = x0 + g.ri(0, max(0, bw - hw)), y0 + g.ri(0, max(0, bh - hh))
        r = m.copy()
        r[hy:hy + hh, hx:hx + hw] = 0
        return r
    if other is not None:
        return m | other
    return m.copy()


def score_of(g, iou, lo=0.01):
    return round(min(0.999, max(lo, 0.95 - 1.1 * (1.0 - iou) + g.rf(-0.3, 0.3))), 3)


class Scene:
    def __init__(self):
        self.images, self.cats, self.anns, self.dets = [], [], [], []
        self.size = {}
        self.src_iou = []

    def image(self, iid, w, h):
        self.images.append((iid, w, h))
        self.size[iid] = (h, w)

    def gt(self, img, cat, seg, area=None, crowd=0):
        h, w = self.size[img]
        r = ann_rle(seg, h, w)
        rr = str_rle(r)
        a = {"img": img, "cat": cat, "seg": seg, "area": float(mu.area(r)) if area is None else float(area), "crowd": crowd, "rle": rr,
             "bbox": [float(v) for v in mu.toBbox(r)]}
        self.anns.append(a)
        return a

    def det(self, img, cat, score, mask=None, rle=None, bbox=None):
        d = {"image_id": img, "category_id": cat}
        if bbox is not None:
            d["bbox"] = bbox
        if mask is not None:
            rle = enc(mask)
        if rle is not None:
            d["segmentation"] = rle
        d["score"] = score
        self.dets.append(d)
        return d

    def gt_mask(self, a):
        return dec(a["rle"])

    def fp(self, g, img, cat, n=1, lo=0.01, hi=0.8, bbox=False):
        W, H = self.size[img][1], self.size[img][0]
        for _ in range(n):
            x0, y0, x1, y1 = rand_rect(g, W, H, 4, max(6, min(W, H) // 2))
            m = rect_mask(H, W, x0, y0, x1, y1)
            if g.f() < 0.4:
                m = dilate(m)
            self.det(img, cat, round(g.rf(lo, hi), 3), mask=m, bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)] if bbox else None)

    def dataset(self):
        images = [{"id": i, "width": w, "height": h, "file_name": "%012d.jpg" % i} for i, w, h in self.images]
        cats = [{"id": c, "name": "cat%d" % c} for c in self.cats]
        anns = [{"id": n + 1, "image_id": a["img"], "category_id": a["cat"], "bbox": a["bbox"], "area": a["area"], "iscrowd": a["crowd"],
                 "segmentation": a["seg"]} for n, a in enumerate(self.anns)]
        return {"images": images, "categories": cats, "annotations": anns}


def derive_dets(g, sc, a, per=1, p_have=1.0, bbox=False, lo_iou=0.3):
    """Detections cut from the ground-truth mask of `a`: shifted, dilated, eroded, holed or united with another mask of
    the image; the source IoU stays in [lo_iou, 1]; the score falls with the damage."""
    src = sc.gt_mask(a)
    others = [sc.gt_mask(b) for b in sc.anns if b["img"] == a["img"] and b is not a]
    for _ in range(per):
        if g.f() > p_have:
            continue
        for _try in range(25):
            if g.f() < 0.12:
                m = src.copy()
            else:
                m = perturb_mask(g, src, others[g.ri(0, len(others) - 1)] if others else None)
            iou = mask_iou(m, src)
            if iou >= lo_iou and m.any():
                break
        else:
            m, iou = src.copy(), 1.0
        sc.src_iou.append(iou)
        bb = [float(v) for v in mu.toBbox(enc(m))] if bbox else None
        sc.det(a["img"], a["cat"], score_of(g, iou), mask=m, bbox=bb)


def crowd_dets(g, sc, a, n, bbox=False):
    """Detections inside a crowd region (the crowd IoU is 1 for them)."""
    m = sc.gt_mask(a)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    for _ in range(n):
        for _try in range(30):
            bw, bh = max(1, int((x1 - x0) * g.rf(0.2, 0.6))), max(1, int((y1 - y0) * g.rf(0.2, 0.6)))
            rx, ry = x0 + g.ri(0, max(0, (x1 - x0) - bw)), y0 + g.ri(0, max(0, (y1 - y0) - bh))
            sub = blank(*m.shape)
            sub[ry:ry + bh, rx:rx + bw] = 1
            sub &= m
            if sub.any():
                break
        else:
            continue
        sc.det(a["img"], a["cat"], round(g.rf(0.05, 0.99), 3), mask=sub, bbox=[float(rx), float(ry), float(bw), float(bh)] if bbox else None)


def crowd_seg(h, w, mask, g):
    """A crowd ground truth as uncompressed counts or a compressed string."""
    r = enc(mask)
    if g.f() < 0.5:
        return {"size": [h, w], "counts": counts_of(r)}
    return r


# ---------------------------------------------------------------- the sets
def ids_desc(g, n, start=3, gap=40):
    ids, cur = [], start
    for _ in range(n):
        cur += g.ri(1, gap)
        ids.append(cur)
    ids.reverse()
    return ids


def poly_gt(g, sc, img, cat, W, H, lo=8, hi=40, parts=1, crowd=0, area_scale=None):
    """A ground truth made of `parts` polygons (a box with moved corners or a blob)."""
    polys = []
    x0, y0, x1, y1 = rand_rect(g, W, H, lo, hi)
    for i in range(parts):
        if i:
            x0, y0, x1, y1 = [min(max(v + g.ri(-4, 4), 0), W if k % 2 == 0 else H) for k, v in enumerate((x0, y0, x1, y1))]
            if x1 <= x0 + 1 or y1 <= y0 + 1:
                x0, y0, x1, y1 = rand_rect(g, W, H, lo, hi)
        if g.f() < 0.5:
            polys.append(rect_poly(g, x0, y0, x1, y1))
        else:
            polys.append(blob_poly(g, (x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    a = sc.gt(img, cat, polys, crowd=crowd)
    if area_scale is not None:
        a["area"] = round(a["area"] * area_scale, 3)
    return a


def set_masks_small(g):
    sc = Scene()
    ids = ids_desc(g, 30)
    sc.cats = [1, 3, 4, 9]
    for iid in ids:
        W, H = g.ri(40, 80), g.ri(40, 80)
        sc.image(iid, W, H)
        for _ in range(g.ri(0, 5)):
            if g.f() < 0.1:
                x0, y0, x1, y1 = rand_rect(g, W, H, 10, 30)
                sc.gt(iid, g.pick(sc.cats), crowd_seg(H, W, rect_mask(H, W, x0, y0, x1, y1), g), crowd=1)
            else:
                poly_gt(g, sc, iid, g.pick(sc.cats), W, H, parts=g.ri(1, 3), area_scale=g.rf(0.6, 3.0) if g.f() < 0.3 else None)
    g.shuffle(sc.anns)
    for a in list(sc.anns):
        if a["crowd"]:
            if g.f() < 0.6:
                crowd_dets(g, sc, a, 1)
        else:
            derive_dets(g, sc, a, p_have=0.75)
    for _ in range(40):
        iid = g.pick(ids)
        sc.fp(g, iid, g.pick(sc.cats), lo=0.05, hi=0.99)
    g.shuffle(sc.dets)
    return sc


def check_masks_small(sc, ref, text):
    assert len(sc.images) == 30 and sc.cats == [1, 3, 4, 9]
    assert [i for i, _, _ in sc.images] == sorted((i for i, _, _ in sc.images), reverse=True)
    assert any(a["crowd"] for a in sc.anns) and any(isinstance(a["seg"], dict) and type(a["seg"]["counts"]) is list for a in sc.anns)
    assert any(type(a["seg"]) is list and len(a["seg"]) >= 3 for a in sc.anns)
    assert 0 < ref["stats"][0] < 1


def set_jitter(g):
    sc = Scene()
    ids = [10 * (i + 1) + g.ri(0, 4) for i in range(210)]
    sc.cats = [1, 2, 3, 5, 8, 13]
    for iid in ids:
        W, H = g.ri(48, 96), g.ri(48, 96)
        sc.image(iid, W, H)
        for _ in range(g.ri(1, 4)):
            if g.f() < 0.08:
                x0, y0, x1, y1 = rand_rect(g, W, H, 12, 40)
                sc.gt(iid, g.pick(sc.cats), crowd_seg(H, W, rect_mask(H, W, x0, y0, x1, y1), g), crowd=1)
            else:
                poly_gt(g, sc, iid, g.pick(sc.cats), W, H, lo=10, hi=44, parts=1 if g.f() < 0.8 else 2, area_scale=g.rf(0.7, 4.0))
    for a in list(sc.anns):
        if a["crowd"]:
            continue
        derive_dets(g, sc, a, p_have=0.82)
    for _ in range(len(sc.dets) * 2 // 5):
        sc.fp(g, g.pick(ids), g.pick(sc.cats), lo=0.01, hi=0.8)
    g.shuffle(sc.anns)
    g.shuffle(sc.dets)
    return sc


def check_jitter(sc, ref, text):
    n = len(sc.anns)
    assert len(sc.images) >= 200 and len(sc.cats) == 6 and len(sc.dets) <= 1500, len(sc.dets)
    assert sum(a["crowd"] for a in sc.anns) >= 0.05 * n, "crowd share"
    assert min(sc.src_iou) >= 0.3 and max(sc.src_iou) == 1.0
    by = {}
    for a in sc.anns:
        by.setdefault((a["img"], a["cat"]), []).append(a)
    unmatched = 0
    for d in sc.dets:
        dm = dec(d["segmentation"])
        best = max([mask_iou(dm, dec(a["rle"])) for a in by.get((d["image_id"], d["category_id"]), [])] or [0.0])
        unmatched += best < 0.5
    assert unmatched >= 0.2 * len(sc.dets), "unmatched share %d of %d" % (unmatched, len(sc.dets))
    assert 0.2 <= ref["stats"][0] <= 0.8, "AP %r" % ref["stats"][0]
    assert len({round(v, 6) for v in ref["per_t_ap"]}) >= 3, "thresholds with a distinct AP"


BOUND_AREAS = [1023, 1023.5, 1024, 1024.5, 1025, 9215, 9216, 9217]
BOUND_PRODUCTS = [1023, 1024, 1025, 9215, 9216, 9217]


def exact_mask(H, W, p, x0=2, y0=2):
    """A mask of exactly p pixels: a 32 x 32 or 96 x 96 square with a corner pixel removed or one pixel added."""
    side = 32 if p <= 1025 else 96
    base = side * side
    m = rect_mask(H, W, x0, y0, x0 + side, y0 + side)
    if p == base - 1:
        m[y0, x0] = 0
    elif p == base + 1:
        m[y0, x0 + side] = 1
    else:
        assert p == base
    assert int(m.sum()) == p
    return m


def dyadic_box(x, y, p, w=64):
    return [float(x), float(y), float(w), p / float(w)]


def set_bounds(g, box=False):
    sc = Scene()
    sc.cats = [1, 2]
    iid = 0
    W = H = 128
    for cat in (1, 2):
        for j, area in enumerate(BOUND_AREAS):
            iid += 1
            sc.image(iid, W, H)
            x0, y0, x1, y1 = rand_rect(g, W, H, 12, 24)
            x0, y0 = max(x0, 40), max(y0, 40)
            x1, y1 = x0 + g.ri(12, 24), y0 + g.ri(12, 24)
            a = sc.gt(iid, cat, [box_corners(float(x0), float(y0), float(x1), float(y1))], area=area)
            assert a["area"] != float(mu.area(a["rle"])) or True
            p = BOUND_PRODUCTS[(j + cat) % 6]
            m = sc.gt_mask(a)
            # a detection on the ground truth (IoU 1) and an unmatched one of exactly p pixels over it (IoU < .5)
            sc.det(iid, cat, round(0.9 - 0.01 * j, 3), mask=m, bbox=dyadic_box(x0, y0, BOUND_PRODUCTS[(j + 2 * cat) % 6]) if box else None)
            sc.det(iid, cat, round(0.5 + 0.02 * j, 3), mask=exact_mask(H, W, p) if not box else rect_mask(H, W, 2, 2, 2 + 20, 2 + 20),
                   bbox=dyadic_box(2, 2, p) if box else None)
    for cat in (1, 2):
        for p in BOUND_PRODUCTS:
            iid += 1
            sc.image(iid, W, H)
            if box:
                sc.det(iid, cat, round(0.3 + 0.001 * (p % 400), 3), mask=rect_mask(H, W, 5, 5, 5 + 11, 5 + 9), bbox=dyadic_box(5, 5, p))
            else:
                sc.det(iid, cat, round(0.3 + 0.001 * (p % 400), 3), mask=exact_mask(H, W, p))
    for cat in (1, 2):
        for p in BOUND_PRODUCTS:
            iid += 1
            sc.image(iid, W, H)
            m = exact_mask(H, W, p) if not box else rect_mask(H, W, 2, 2, 2 + 16, 2 + 16)
            a = sc.gt(iid, cat, [box_corners(2.0, 2.0, 2.0 + (32 if p <= 1025 else 96), 2.0 + (32 if p <= 1025 else 96))], area=float(p))
            sc.det(iid, cat, round(0.6 + 0.003 * (p % 7), 3), mask=sc.gt_mask(a), bbox=dyadic_box(2, 2, p) if box else None)
    return sc


def check_bounds(sc, ref, text):
    areas = {a["area"] for a in sc.anns}
    for v in BOUND_AREAS:
        assert float(v) in areas
    assert any(a["area"] != float(mu.area(a["rle"])) for a in sc.anns)
    prods = {int(mu.area(d["segmentation"])) for d in sc.dets if "segmentation" in d}
    for p in BOUND_PRODUCTS:
        assert p in prods, p
    assert 0 < ref["stats"][0] < 1


def set_boundsbox(g):
    return set_bounds(g, box=True)


def check_boundsbox(sc, ref, text):
    assert sc.dets[0].get("bbox")
    prods = {d["bbox"][2] * d["bbox"][3] for d in sc.dets}
    for p in BOUND_PRODUCTS:
        assert float(p) in prods, p
    assert all(d["bbox"][2] * d["bbox"][3] != float(mu.area(d["segmentation"])) for d in sc.dets if d["bbox"][2] * d["bbox"][3] in
               [float(p) for p in BOUND_PRODUCTS] and d["score"] < 0.5)
    for v in BOUND_AREAS:
        assert float(v) in {a["area"] for a in sc.anns}
    assert 0 < ref["stats"][0] < 1


def set_ties(g):
    sc = Scene()
    ids = list(range(1, 41))
    sc.cats = [1, 2, 3]
    for iid in ids:
        W, H = g.ri(40, 80), g.ri(40, 80)
        sc.image(iid, W, H)
        for _ in range(g.ri(2, 6)):
            poly_gt(g, sc, iid, g.pick(sc.cats), W, H, lo=8, hi=30)
    scores = [0.2, 0.4, 0.6, 0.8, 0.95]
    for a in list(sc.anns):
        derive_dets(g, sc, a, per=g.ri(1, 3), lo_iou=0.2)
    for d in sc.dets:
        d["score"] = g.pick(scores)
    for _ in range(120):
        sc.fp(g, g.pick(ids), g.pick(sc.cats))
    for d in sc.dets:
        d["score"] = g.pick(scores)
    g.shuffle(sc.dets)
    return sc


def check_ties(sc, ref, text):
    assert len(sc.dets) >= 400 and len(sc.dets) <= 1500, len(sc.dets)
    assert len({d["score"] for d in sc.dets}) <= 5


def set_maxdets(g):
    sc = Scene()
    sc.cats = [1, 2]
    for iid in range(1, 7):
        W, H = g.ri(60, 100), g.ri(60, 100)
        sc.image(iid, W, H)
        mine = [poly_gt(g, sc, iid, 1, W, H, lo=8, hi=36) for _ in range(10)]
        n = g.ri(120, 150)
        for k in range(n):
            if k % 3 == 0:
                derive_dets(g, sc, g.pick(mine), per=1, lo_iou=0.25)
            else:
                sc.fp(g, iid, 1, lo=0.01, hi=0.99)
        a2 = poly_gt(g, sc, iid, 2, W, H, lo=8, hi=36)
        derive_dets(g, sc, a2, lo_iou=0.6)
    g.shuffle(sc.dets)
    return sc


def check_maxdets(sc, ref, text):
    per = {}
    for d in sc.dets:
        if d["category_id"] == 1:
            per[d["image_id"]] = per.get(d["image_id"], 0) + 1
    assert per and all(120 <= v <= 150 for v in per.values()), per
    assert len(sc.dets) <= 1500


def set_crowds(g):
    sc = Scene()
    ids = list(range(1, 41))
    sc.cats = [1, 2, 4]
    crowd_only = ids[-6:]
    for iid in ids:
        W, H = g.ri(48, 96), g.ri(48, 96)
        sc.image(iid, W, H)
        if iid in crowd_only:
            for _ in range(g.ri(1, 2)):
                x0, y0, x1, y1 = rand_rect(g, W, H, 20, 50)
                sc.gt(iid, g.pick(sc.cats), crowd_seg(H, W, rect_mask(H, W, x0, y0, x1, y1), g), crowd=1)
            continue
        for _ in range(g.ri(1, 3)):
            poly_gt(g, sc, iid, g.pick(sc.cats), W, H, lo=8, hi=30)
        for _ in range(g.ri(1, 2)):
            x0, y0, x1, y1 = rand_rect(g, W, H, 24, 60)
            sc.gt(iid, g.pick(sc.cats), crowd_seg(H, W, rect_mask(H, W, x0, y0, x1, y1), g), crowd=1)
    g.shuffle(sc.anns)
    for a in list(sc.anns):
        if a["crowd"]:
            crowd_dets(g, sc, a, g.ri(1, 4))
        elif g.f() < 0.8:
            derive_dets(g, sc, a)
    for _ in range(40):
        sc.fp(g, g.pick(ids), g.pick(sc.cats), lo=0.05, hi=0.9)
    g.shuffle(sc.dets)
    return sc


def check_crowds(sc, ref, text):
    n = len(sc.anns)
    assert sum(a["crowd"] for a in sc.anns) >= 0.3 * n, "crowd share"
    by_img = {}
    for a in sc.anns:
        by_img.setdefault(a["img"], []).append(a["crowd"])
    assert any(all(v) for v in by_img.values()), "no crowd-only image"
    inside = 0
    for d in sc.dets:
        dm = dec(d["segmentation"])
        for a in sc.anns:
            if a["crowd"] and a["img"] == d["image_id"] and a["cat"] == d["category_id"] and (dm & dec(a["rle"])).sum() == dm.sum() and dm.sum() > 0:
                inside += 1
                break
    assert inside > 10, inside
    assert len(sc.dets) <= 1500


def set_nogt(g):
    sc = Scene()
    sc.cats = [1, 2, 3]
    for iid in range(1, 11):
        sc.image(iid, 50, 40)
    for _ in range(25):
        sc.fp(g, g.ri(1, 10), g.pick(sc.cats), lo=0.05, hi=0.99)
    return sc


def check_nogt(sc, ref, text):
    assert ref["stats"] == [-1.0] * 12


def set_emptydets(g):
    sc = Scene()
    sc.cats = [2, 5, 7]
    for iid in range(1, 13):
        W, H = g.ri(40, 70), g.ri(40, 70)
        sc.image(iid, W, H)
        for _ in range(g.ri(1, 4)):
            if g.f() < 0.1:
                x0, y0, x1, y1 = rand_rect(g, W, H, 10, 30)
                sc.gt(iid, g.pick(sc.cats), crowd_seg(H, W, rect_mask(H, W, x0, y0, x1, y1), g), crowd=1)
            else:
                poly_gt(g, sc, iid, g.pick(sc.cats), W, H)
    return sc


def check_emptydets(sc, ref, text):
    assert text == "[\n]\n"
    assert any(v == 0.0 for v in ref["stats"]) and any(v == -1.0 for v in ref["stats"]) or ref["stats"][0] == 0.0


def set_catnogt(g):
    sc = Scene()
    ids = [1, 2, 3, 5, 8, 9, 12, 20, 21, 22, 30, 31]
    gt_imgs = [1, 2, 3, 5, 8, 9]
    dt_imgs = [1, 2, 3, 12, 20, 21]
    sc.cats = [1, 2, 3, 4, 5]
    for iid in ids:
        sc.image(iid, g.ri(40, 70), g.ri(40, 70))
    for iid in gt_imgs:
        W, H = sc.size[iid][1], sc.size[iid][0]
        for _ in range(g.ri(1, 3)):
            poly_gt(g, sc, iid, g.pick([1, 2, 3]), W, H, lo=8, hi=28)
    for a in list(sc.anns):
        if a["img"] in dt_imgs:
            derive_dets(g, sc, a, lo_iou=0.4)
    for iid in dt_imgs:
        sc.fp(g, iid, g.pick([1, 2, 3]), lo=0.1, hi=0.9)
        sc.fp(g, iid, 4, lo=0.1, hi=0.9)    # a category listed without annotation
        sc.fp(g, iid, 99, lo=0.1, hi=0.9)   # a category that is not listed: dropped
    g.shuffle(sc.dets)
    return sc


def check_catnogt(sc, ref, text):
    assert any(d["category_id"] == 99 for d in sc.dets)
    assert ref["stats"][0] != -1.0
    assert any(v == -1.0 for t, k, a, m, v in ref["recall"] if k in (3, 4))


def jitter_poly(g, p, s):
    return [v + (g.f() * 2 - 1) * s for v in p]


def set_polygons(g):
    sc = Scene()
    sc.cats = [1, 2, 3]
    ids = list(range(1, 31))
    polys_of = {}
    for iid in ids:
        W, H = g.ri(40, 90), g.ri(40, 90)
        sc.image(iid, W, H)
        for _ in range(g.ri(1, 3)):
            parts = []
            x0, y0, x1, y1 = rand_rect(g, W, H, 10, 36)
            kind = g.ri(0, 4)
            if kind == 0:   # long-digit fractional, one polygon
                parts.append(blob_poly(g, (x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
            elif kind == 1:  # overlapping parts
                parts.append(box_corners(g.rf(x0, x0 + 3), g.rf(y0, y0 + 3), g.rf(x1 - 8, x1), g.rf(y1 - 8, y1)))
                parts.append(box_corners(g.rf(x0 + 4, x0 + 9), g.rf(y0 + 4, y0 + 9), g.rf(x1 - 3, x1 + 2), g.rf(y1 - 3, y1 + 2)))
            elif kind == 2:  # parts outside the image
                parts.append(box_corners(g.rf(-6, 4), g.rf(-6, 4), g.rf(10, 30), g.rf(10, 30)))
                parts.append(box_corners(g.rf(W - 6, W), g.rf(H - 6, H), g.rf(W + 2, W + 12), g.rf(H + 2, H + 12)))
            elif kind == 3:  # repeated vertices
                q = box_corners(g.rf(x0, x0 + 4), g.rf(y0, y0 + 4), g.rf(x1 - 5, x1), g.rf(y1 - 5, y1))
                parts.append(q[:2] + q[:2] + q[2:6] + q[4:6] + q[6:] + q[6:])
            else:            # integer corners
                parts.append(box_corners(float(x0), float(y0), float(x1), float(y1)))
            if all(len(p) == 4 for p in parts):
                continue
            a = sc.gt(iid, g.pick(sc.cats), [[float(v) for v in p] for p in parts])
            polys_of[id(a)] = (a, parts)
    for a, parts in list(polys_of.values()):
        if g.f() < 0.85:
            h, w = sc.size[a["img"]]
            jp = [jitter_poly(g, p, g.rf(0.0, 2.5)) for p in parts]
            rle = str_rle(mu.merge(mu.frPyObjects(jp, h, w)))
            if rle["counts"]:
                m = dec(rle)
                sc.det(a["img"], a["cat"], round(g.rf(0.05, 0.99), 3), rle=rle)
    for _ in range(25):
        sc.fp(g, g.pick(ids), g.pick(sc.cats), lo=0.05, hi=0.9)
    g.shuffle(sc.dets)
    return sc


def check_polygons(sc, ref, text):
    assert all(type(a["seg"]) is list for a in sc.anns)
    assert any(len(a["seg"]) >= 2 for a in sc.anns)
    assert any(any(v < 0 or v > sc.size[a["img"]][1] for p in a["seg"] for v in p) for a in sc.anns)
    assert any(any(abs(v - round(v, 6)) > 0 for v in p) for a in sc.anns for p in a["seg"])
    assert 0 < ref["stats"][0] < 1


def set_boxmode(g):
    sc = Scene()
    sc.cats = [1, 2]
    ids = list(range(1, 25))
    for iid in ids:
        W, H = g.ri(48, 96), g.ri(48, 96)
        sc.image(iid, W, H)
        for _ in range(g.ri(1, 3)):
            poly_gt(g, sc, iid, g.pick(sc.cats), W, H, lo=10, hi=40, area_scale=g.rf(0.6, 3.0))
    first = True
    for a in list(sc.anns):
        h, w = sc.size[a["img"]]
        src = sc.gt_mask(a)
        m = perturb_mask(g, src)
        bb = a["bbox"]
        score = round(g.rf(0.2, 0.99), 3)
        if first:
            # the first detection fixes the mode: its bbox differs from the bbox of its mask
            sc.det(a["img"], a["cat"], score, mask=m, bbox=[bb[0] + 2.0, bb[1] + 1.0, bb[2] * 1.5 + 1.0, bb[3] * 0.5 + 1.0])
            first = False
            continue
        kind = g.ri(0, 3)
        box = [round(bb[0] + g.rf(-2, 2), 3), round(bb[1] + g.rf(-2, 2), 3), round(bb[2] + g.rf(-3, 3), 3), round(bb[3] + g.rf(-3, 3), 3)]
        if kind == 0:     # bbox only: the rectangle polygon
            sc.det(a["img"], a["cat"], score, bbox=box)
        elif kind == 1:   # a compressed mask and a bbox that is not its box
            sc.det(a["img"], a["cat"], score, mask=m, bbox=box)
        elif kind == 2:   # uncompressed counts (box mode accepts them)
            r = enc(m)
            sc.det(a["img"], a["cat"], score, rle={"size": [h, w], "counts": counts_of(r)}, bbox=box)
        else:             # bbox only, a box that sticks out of the image
            sc.det(a["img"], a["cat"], score, bbox=[round(bb[0] - 4.0, 3), round(bb[1] - 4.0, 3), round(bb[2] + 9.0, 3), round(bb[3] + 9.0, 3)])
    for _ in range(20):
        iid = g.pick(ids)
        W, H = sc.size[iid][1], sc.size[iid][0]
        x, y = g.rf(0, W * 0.6), g.rf(0, H * 0.6)
        sc.det(iid, g.pick(sc.cats), round(g.rf(0.01, 0.7), 3), bbox=[round(x, 3), round(y, 3), round(g.rf(3, W * 0.3), 3), round(g.rf(3, H * 0.3), 3)])
    return sc


def check_boxmode(sc, ref, text):
    d0 = sc.dets[0]
    assert d0["bbox"] and d0["bbox"] != [float(v) for v in mu.toBbox(d0["segmentation"])]
    assert any("segmentation" not in d for d in sc.dets)
    assert any("segmentation" in d and type(d["segmentation"]["counts"]) is list for d in sc.dets)
    assert all(d["bbox"] for d in sc.dets)
    assert 0 < ref["stats"][0] < 1


def set_jsonstyle(g):
    sc = Scene()
    ids = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 7, 8, 9, 11, 12, 13]
    sc.cats = [1, 2, 3]
    for iid in ids:
        W, H = g.ri(40, 90), g.ri(40, 90)
        sc.image(iid, W, H)
        for _ in range(g.ri(1, 4)):
            if g.f() < 0.1:
                x0, y0, x1, y1 = rand_rect(g, W, H, 10, 30)
                sc.gt(iid, g.pick(sc.cats), crowd_seg(H, W, rect_mask(H, W, x0, y0, x1, y1), g), crowd=1)
            else:
                poly_gt(g, sc, iid, g.pick(sc.cats), W, H)
    for a in list(sc.anns):
        if not a["crowd"] and g.f() < 0.85:
            derive_dets(g, sc, a, lo_iou=0.35)
            sc.dets[-1]["score"] = g.rf(0.05, 0.99)     # a full double
    for _ in range(25):
        sc.fp(g, g.pick(ids), g.pick(sc.cats), lo=0.01, hi=0.9)
        sc.dets[-1]["score"] = g.rf(0.01, 0.9)
    g.shuffle(sc.dets)
    return sc


def check_jsonstyle(sc, ref, text):
    assert "\\\\" in text and "\\u005c" in text, "counts with a backslash, plain and as the six-character escape"
    assert "e-05" in text and "\r\n" in text and "\t" in text and '"bbox": []' in text, "style features"
    first_size = [i for i in range(len(text)) if text.startswith('"size"', i)]
    assert any(text.find('"counts"', i - 90 if i > 90 else 0, i) >= 0 for i in first_size), "a size after counts"
    assert any(text.find('"size"', i - 90 if i > 90 else 0, i) >= 0 for i in [j for j in range(len(text)) if text.startswith('"counts"', j)]), \
        "a counts after size"
    assert "note" in text and "extra" in text
    assert 0 < ref["stats"][0] <= 1


def set_emptymask(g):
    sc = Scene()
    ids = list(range(1, 21))
    sc.cats = [1, 2]
    for iid in ids:
        W, H = g.ri(30, 60), g.ri(30, 60)
        sc.image(iid, W, H)
        for _ in range(g.ri(1, 3)):
            poly_gt(g, sc, iid, g.pick(sc.cats), W, H, lo=8, hi=24)
        if iid % 3 == 0:   # polygons that rasterise to nothing: inside one pixel, collinear, outside the image
            cx, cy = g.rf(2, W - 2), g.rf(2, H - 2)
            kind = g.ri(0, 2)
            if kind == 0:
                p = [cx, cy, cx + 0.05, cy, cx + 0.02, cy + 0.05]
            elif kind == 1:
                p = [cx, cy, cx + 3, cy + 3, cx + 6, cy + 6]
            else:
                p = [-9.0, -9.0, -3.0, -9.0, -3.0, -3.0]
            a = sc.gt(iid, g.pick(sc.cats), [p], area=round(g.rf(5, 500), 3))
            assert int(mu.area(a["rle"])) == 0
    for a in list(sc.anns):
        if int(mu.area(a["rle"])) == 0:
            h, w = sc.size[a["img"]]
            sc.det(a["img"], a["cat"], round(g.rf(0.2, 0.9), 3), mask=blank(h, w))       # an empty mask against an empty ground truth
            sc.det(a["img"], a["cat"], round(g.rf(0.2, 0.9), 3), mask=rect_mask(h, w, 3, 3, 12, 12))
        elif g.f() < 0.7:
            derive_dets(g, sc, a, lo_iou=0.4)
    for _ in range(10):   # empty masks on their own
        iid = g.pick(ids)
        h, w = sc.size[iid]
        sc.det(iid, g.pick(sc.cats), round(g.rf(0.2, 0.9), 3), mask=blank(h, w))
    g.shuffle(sc.dets)
    return sc


def check_emptymask(sc, ref, text):
    assert any(int(mu.area(a["rle"])) == 0 for a in sc.anns)
    assert any(int(mu.area(d["segmentation"])) == 0 for d in sc.dets)
    assert 0 < ref["stats"][0] < 1 or ref["stats"][0] == 0.0


# ---------------------------------------------------------------- detections text
def render_valid(dets):
    """json.dumps of each detection, in the layout of `darknet detector valid`: [ newline, rows, newline ] newline."""
    if not dets:
        return "[\n]\n"
    return "[\n" + ",\n".join(json.dumps(d) for d in dets) + "\n]\n"


def render_jsonstyle(dets, g):
    """json.dumps styles: size before or after counts, extra keys inside segmentation and in the object, bbox omitted,
    [] or present on later detections, 17-digit scores, whitespace of every kind, the backslash of counts plain and as
    the six-character escape."""
    parts = []
    for n, d in enumerate(dets):
        d = copy.deepcopy(d)
        seg = d["segmentation"]
        if n % 3 == 1:
            seg = {"counts": seg["counts"], "size": seg["size"]}       # counts before size
        if n % 4 == 0:
            seg["note"] = {"a": [1, 2, {"b": None}], "c": "x"}         # an extra key inside segmentation
        d["segmentation"] = seg
        if n % 5 == 1:
            d["extra"] = [True, False, None, "é\n\"q\""]
        if n == 3:
            d["bbox"] = []
        elif n % 5 == 2 and n > 0:
            d["bbox"] = [float(v) for v in mu.toBbox({"size": seg["size"], "counts": seg["counts"]})]
        d["image_id"] = float(d["image_id"]) if n % 7 == 3 else d["image_id"]
        sc_ = d.pop("score")
        d["score"] = sc_
        if n % 6 == 0:
            txt = json.dumps(d)
        elif n % 6 == 1:
            txt = json.dumps(d, indent=2)
        elif n % 6 == 2:
            txt = json.dumps(d, separators=(",", ":"))
        elif n % 6 == 3:
            txt = json.dumps(d, ensure_ascii=False)
        elif n % 6 == 4:
            items = list(d.items())
            items.reverse()
            txt = "{" + ", ".join("%s: %s" % (json.dumps(k), json.dumps(v)) for k, v in items) + "}"
        else:
            txt = json.dumps(d, sort_keys=True)
        if n % 8 == 5:
            txt = txt.replace("\\\\", "\\u005c")
        parts.append(txt)
    seps = [", ", ",\n", ",\r\n\t", " ,\t"]
    out = "[ "
    for n, p in enumerate(parts):
        out += p
        if n + 1 < len(parts):
            out += seps[n % len(seps)]
    return out + " \r\n]"


# ---------------------------------------------------------------- reference run
def versions_ok():
    gm.versions_ok()


def reference(dataset, dets_text, iou_type):
    """pycocotools on the in-memory dataset and the detections read back from their text."""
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
        ev = COCOeval(cgt, cdt, iou_type)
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


BUILDERS = {
    "masks_small": (set_masks_small, check_masks_small, 11001),
    "jitter": (set_jitter, check_jitter, 12002),
    "bounds": (set_bounds, check_bounds, 13003),
    "boundsbox": (set_boundsbox, check_boundsbox, 14004),
    "ties": (set_ties, check_ties, 15005),
    "maxdets": (set_maxdets, check_maxdets, 16006),
    "crowds": (set_crowds, check_crowds, 17007),
    "nogt": (set_nogt, check_nogt, 18008),
    "emptydets": (set_emptydets, check_emptydets, 19009),
    "catnogt": (set_catnogt, check_catnogt, 11010),
    "polygons": (set_polygons, check_polygons, 12011),
    "boxmode": (set_boxmode, check_boxmode, 13012),
    "jsonstyle": (set_jsonstyle, check_jsonstyle, 14013),
    "emptymask": (set_emptymask, check_emptymask, 15014),
}


def build_set(name):
    """(scene, tsv, dets text, reference). A set whose numbers sit within 1e-6 of a 3-decimal rounding boundary is
    rejected and the next seed is taken."""
    build, check, seed0 = BUILDERS[name]
    for attempt in range(64):
        g = Gen(seed0 + attempt)
        sc = build(g)
        dataset = sc.dataset()
        tsv = conv.convert(dataset, segm=True)
        if name == "jsonstyle":
            sc.dets.append(dict(copy.deepcopy(sc.dets[1]), score=0.00001))   # 1e-05 in the text
            text = render_jsonstyle(sc.dets, Gen(seed0 + attempt + 500))
        else:
            text = render_valid(sc.dets)
        json.loads(text)
        ref = reference(dataset, text, "segm")
        if any(gm.near_rounding_boundary(x) for x in ref["stats"]):
            continue
        check(sc, ref, text)
        return sc, tsv, text, ref
    raise AssertionError("set %s: no seed gave numbers away from the rounding boundaries" % name)


def bbox_view(sc):
    """The jitter set seen as boxes: one box-layout detection per mask detection, boxes from toBbox (statement 35)."""
    dets = []
    for d in sc.dets:
        dets.append({"image_id": d["image_id"], "category_id": d["category_id"], "bbox": [float(v) for v in mu.toBbox(d["segmentation"])],
                     "score": d["score"]})
    return gm.render_valid(dets)


# ---------------------------------------------------------------- the reader round trip (statement 38)
ROUNDTRIP = {
    "info": {"description": "mask reader round trip", "version": "1"},
    "licenses": [],
    "images": [
        {"id": 7, "width": 8, "height": 6, "file_name": "000000000007.jpg", "extra": [1, {"a": None}]},
        {"id": 3, "width": 12, "height": 5, "file_name": "000000000003.jpg"},
    ],
    "categories": [
        {"id": 18, "name": "dog", "supercategory": "animal"},
        {"id": 1, "name": "person", "supercategory": "person"},
    ],
    "annotations": [
        {"id": 11, "image_id": 7, "category_id": 18, "bbox": [1.0, 0.0, 6.0, 6.0], "area": 16.0, "iscrowd": 0,
         "segmentation": [[1, 1, 3, 1, 3, 3, 1, 3], [5, 0, 7, 0, 7, 2, 5, 2], [1, 4, 3, 4, 3, 6, 1, 6]], "extra_key": "x"},
        {"id": 12, "image_id": 3, "category_id": 1, "bbox": [0.5, 0.25, 9.5, 3.75], "area": 40.5, "iscrowd": 0,
         "segmentation": [[0.30000000000000004, 1e-05, 10, 1e-05, 10, 4.0, 0.30000000000000004, 4.0]]},
        {"id": 13, "image_id": 7, "category_id": 18, "bbox": [2.0, 0.0, 2.0, 6.0], "area": 12.0, "iscrowd": 1,
         "segmentation": {"counts": [12, 12, 24], "size": [6, 8]}},
        {"id": 14, "image_id": 3, "category_id": 1, "bbox": [0.0, 0.0, 1.0, 5.0], "area": 5.0, "iscrowd": 0,
         "segmentation": {"counts": "05g1", "size": [5, 12]}},
    ],
}

# what the reader must store for it, by hand (statement 38): (h, w, runs, bbox x y w h)
ROUNDTRIP_MASKS = [
    (6, 8, [7, 2, 1, 2, 1, 2, 1, 2, 12, 2, 4, 2, 10], [1, 0, 6, 6]),
    (5, 12, [0, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 11], [0, 0, 10, 4]),
    (6, 8, [12, 12, 24], [2, 0, 2, 6]),
    (5, 12, [0, 5, 55], [0, 0, 1, 5]),
]


def render_roundtrip_json():
    return json.dumps(ROUNDTRIP, indent=1) + "\n"


# ---------------------------------------------------------------- all files
def generate():
    """{relative path: bytes} of every golden file, the manifest included."""
    files = {}
    g = Gen(424242)
    files[GOLD_REL + "/rle_poly.txt"] = render_poly(poly_cases(Gen(1001))).encode("ascii")
    files[GOLD_REL + "/rle_mask.txt"] = render_mask(mask_cases(Gen(1002))).encode("ascii")
    files[GOLD_REL + "/rle_merge.txt"] = render_merge(merge_cases(Gen(1003))).encode("ascii")
    files[GOLD_REL + "/rle_iou.txt"] = render_iou(iou_cases(Gen(1004))).encode("ascii")
    files[GOLD_REL + "/rle_string.txt"] = render_string(string_cases(Gen(1005))).encode("ascii")
    rt_json = render_roundtrip_json()
    files[GOLD_REL + "/segm_roundtrip.json"] = rt_json.encode("utf-8")
    files[GOLD_REL + "/segm_roundtrip.tsv"] = conv.convert(json.loads(rt_json), segm=True).encode("ascii")
    for name in SETS:
        sc, tsv, text, ref = build_set(name)
        files["%s/segm_%s.tsv" % (GOLD_REL, name)] = tsv.encode("ascii")
        files["%s/segm_%s.json" % (GOLD_REL, name)] = text.encode("utf-8")
        files["%s/segm_%s.exp" % (GOLD_REL, name)] = gm.render_exp(ref).encode("ascii")
        if name == "jitter":
            v1 = conv.convert(sc.dataset())
            btext = bbox_view(sc)
            bref = reference(sc.dataset(), btext, "bbox")
            files[GOLD_REL + "/segm_jitter_v1.tsv"] = v1.encode("ascii")
            files[GOLD_REL + "/segm_jitter_bbox.json"] = btext.encode("utf-8")
            files[GOLD_REL + "/segm_jitter_bbox.exp"] = gm.render_exp(bref).encode("ascii")
    man = ["# written by tools/gen_segm_golden.py --write: do not edit"]
    man += ["set\t%s" % s for s in SETS]
    for tool in ("tools/gen_segm_golden.py", "tools/coco2tsv.py", "tools/gen_map_golden.py"):
        with open(os.path.join(ROOT, tool), "rb") as f:
            man.append("tool\t%s\t%016x" % (tool, fnv1a64(f.read())))
    for path in sorted(files):
        man.append("file\t%s\t%d\t%016x" % (path, len(files[path]), fnv1a64(files[path])))
    files[GOLD_REL + "/segm_manifest.txt"] = ("\n".join(man) + "\n").encode("ascii")
    total = sum(len(v) for v in files.values())
    assert total <= 2 * 1024 * 1024, "the golden files are %d bytes, over 2 MB" % total
    return files


def cmd_write():
    versions_ok()
    files = generate()
    os.makedirs(GOLD, exist_ok=True)
    for path, data in files.items():
        with open(os.path.join(ROOT, path), "wb") as f:
            f.write(data)
    print("wrote %d files under %s (%d bytes)" % (len(files), GOLD_REL, sum(len(v) for v in files.values())))
    return 0


def cmd_check():
    versions_ok()
    files = generate()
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
    on_disk = {n for n in os.listdir(GOLD) if n.startswith("rle_") or n.startswith("segm_")}
    for n in sorted(on_disk - {os.path.basename(p) for p in files}):
        print("not generated: %s/%s" % (GOLD_REL, n))
        bad += 1
    if bad:
        print("gen_segm_golden --check: FAIL (%d)" % bad)
        return 1
    print("gen_segm_golden --check: OK (%d files)" % len(files))
    return 0


# ---------------------------------------------------------------- selftest
def rle_c(counts, h, w):
    """An RLE (compressed, a dict with a str) from a run list, made by pycocotools' frUncompressedRLE."""
    return str_rle(pm.frUncompressedRLE([{"size": [h, w], "counts": list(counts)}], h, w)[0])


def poly_counts(p, h, w):
    return counts_of(poly_rle(p, h, w))


def selftest_hand():
    """The hand values of statements 1-13 against pycocotools (so the paper values of the spec are re-proved)."""
    n = 0

    def eq(what, got, want):
        nonlocal n
        assert got == want, "%s: pycocotools gives %r, the spec says %r" % (what, got, want)
        n += 1

    # 1 encode
    a = np.array([[0, 1, 0], [0, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=np.uint8)
    r = enc(a)
    eq("1 counts", counts_of(r), [2, 1, 1, 3, 2, 1, 2])
    eq("1 area", int(mu.area(r)), 5)
    eq("1 bbox", [int(v) for v in mu.toBbox(r)], [0, 0, 3, 3])
    eq("1 decode", dec(r).tolist(), a.tolist())
    eq("1 zero", counts_of(enc(np.zeros((3, 2)))), [6])
    eq("1 ones", counts_of(enc(np.ones((3, 2)))), [0, 6])
    eq("1 pixel", counts_of(enc(np.ones((1, 1)))), [0, 1])
    # 2 strings
    for c, s in (([7, 2, 4, 2, 4, 2, 27], "724000g0"), ([2, 1, 1, 3, 2, 1, 2], "21121N0"), ([5, 30, 5, 10, 8], "5n05\\O3"),
                 ([1000, 1, 1, 1, 1], "Xo01100"), ([4294967295], "oooooo3"), ([7, 2, 9, 2, 1], "7290H"), ([7, 2, 4, 2], "7240")):
        eq("2 string of %r" % (c,), sstr(pm.frUncompressedRLE([{"size": [1, 1], "counts": c}], 1, 1)[0]), s)
    # 4 poly_rect (P1 and P3) and the 100 x 100 square
    eq("4 rect", poly_counts([1, 1, 4, 1, 4, 3, 1, 3], 6, 8), [7, 2, 4, 2, 4, 2, 27])
    eq("4 frac 1.5", poly_counts(box_corners(1.5, 1.5, 3.5, 3.5), 6, 8), [14, 2, 4, 2, 26])
    eq("4 frac 1.2", poly_counts(box_corners(1.2, 1.2, 3.4, 2.8), 6, 8), [7, 2, 4, 2, 33])
    sq = poly_counts(box_corners(10, 10, 60, 60), 100, 100)
    eq("4 square", sq, [1010] + [50, 50] * 49 + [50, 4040])
    eq("4 square length", len(sq), 101)
    # 5 triangle
    eq("5 triangle", poly_counts([0, 0, 3, 0, 0, 3], 4, 4), [0, 2, 2, 1, 11])
    # 6 clip
    for p, want in ((box_corners(0, 0, 8, 6), [0, 48]), (box_corners(-3, -3, 20, 20), [0, 48]), (box_corners(-2, 1, 3, 4), [1, 3, 3, 3, 3, 3, 32]),
                    (box_corners(6, 1, 10, 3), [37, 2, 4, 2, 3]), (box_corners(1, 4, 4, 9), [10, 2, 4, 2, 4, 2, 24]),
                    (box_corners(1, -3, 4, 2), [6, 2, 4, 2, 4, 2, 28]), (box_corners(-5, -5, -1, -1), [48])):
        eq("6 clip %r" % (p,), poly_counts(p, 6, 8), want)
    # 7 closing edge
    eq("7 quad", poly_counts([0, 0, 4, 0, 4, 4, 1, 3], 6, 8), [0, 1, 5, 3, 3, 3, 3, 4, 26])
    # 8 degenerate
    for what, p in (("one point", [2.5, 2.5]), ("two points", [2.5, 2.5, 3.5, 3.5]), ("four equal", [2.5, 2.5] * 4), ("collinear", [1, 1, 2, 2, 3, 3, 4, 4]),
                    ("tiny", [2.0, 2.0, 2.1, 2.0, 2.1, 2.1, 2.0, 2.1])):
        eq("8 " + what, poly_counts(p, 6, 8), [48])
    base = [1, 1, 4, 1, 4, 3, 1, 3]
    for what, p in (("repeated first", [1, 1] + base), ("repeated last", base + [1, 3]), ("reversed", [1, 3, 4, 3, 4, 1, 1, 1]), ("9 numbers", base + [9])):
        eq("8 " + what, poly_counts(p, 6, 8), [7, 2, 4, 2, 4, 2, 27])
    eq("8 seven numbers", poly_counts([0, 0, 5, 0, 5, 5, 9], 6, 8), poly_counts([0, 0, 5, 0, 5, 5], 6, 8))
    # 9 fma (P4)
    eq("9 u-walk", poly_counts([3.5, 0.9, 0.9, 4.7, 0.7, 5.7], 6, 6), [36])
    eq("9 v-walk", poly_counts([5.9, 0.2, 4.2, 4.8, 0.4, 5.3], 6, 6), [10, 1, 4, 2, 3, 3, 2, 3, 8])
    eq("9 plain u-walk", port_frpoly([3.5, 0.9, 0.9, 4.7, 0.7, 5.7], 6, 6, False), [10, 1, 25])
    eq("9 plain v-walk", port_frpoly([5.9, 0.2, 4.2, 4.8, 0.4, 5.3], 6, 6, False), [10, 1, 4, 2, 3, 3, 3, 2, 8])
    # 10 bbox
    A = np.zeros((4, 4), dtype=np.uint8)
    A[0:2, 0:2] = 1
    B = np.zeros((4, 4), dtype=np.uint8)
    B[1:3, 1:3] = 1
    eq("10 A", [int(v) for v in mu.toBbox(enc(A))], [0, 0, 2, 2])
    eq("10 union", [int(v) for v in mu.toBbox(enc(A | B))], [0, 0, 3, 3])
    c = np.zeros((6, 2), dtype=np.uint8)
    c[4:6, 0] = 1
    c[0:2, 1] = 1
    eq("10 crossing counts", counts_of(enc(c)), [4, 4, 4])
    eq("10 crossing", [int(v) for v in mu.toBbox(enc(c))], [0, 0, 2, 6])
    eq("10 empty", [int(v) for v in mu.toBbox(enc(np.zeros((6, 8))))], [0, 0, 0, 0])
    eq("10 full", [int(v) for v in mu.toBbox(enc(np.ones((6, 8))))], [0, 0, 8, 6])
    last = np.zeros((6, 8), dtype=np.uint8)
    last[5, 7] = 1
    eq("10 last pixel", [int(v) for v in mu.toBbox(enc(last))], [7, 5, 1, 1])
    # 11 merge
    ra, rb = rle_c([0, 2, 2, 2, 10], 4, 4), rle_c([5, 2, 2, 2, 5], 4, 4)
    u = str_rle(mu.merge([ra, rb]))
    eq("11 union", counts_of(u), [0, 2, 2, 3, 2, 2, 5])
    eq("11 union area", int(mu.area(u)), 7)
    eq("11 union bbox", [int(v) for v in mu.toBbox(u)], [0, 0, 3, 3])
    eq("11 polygons", counts_of(str_rle(mu.merge(mu.frPyObjects([box_corners(0.0, 0.0, 2.0, 2.0), box_corners(4.0, 3.0, 6.0, 5.0)], 6, 8)))),
       [0, 2, 4, 2, 19, 2, 4, 2, 13])
    # 12 iou (P9)
    def iou(d, gt, crowd=0):
        v = mu.iou([d], [gt], [crowd])
        return float(v[0][0])
    eq("12 A B", iou(enc(A), enc(B)), 1 / 7)
    eq("12 A B crowd", iou(enc(A), enc(B), 1), 1 / 4)
    eq("12 identical", iou(enc(A), enc(A)), 1.0)
    A6 = np.zeros((6, 8), dtype=np.uint8)
    A6[0:2, 0:3] = 1
    full = np.ones((6, 8), dtype=np.uint8)
    eq("12 dt A, gt full crowd", iou(enc(A6), enc(full), 1), 1.0)
    eq("12 dt full, gt A crowd", iou(enc(full), enc(A6), 1), 0.125)
    col0, col1 = rle_c([0, 6, 42], 6, 8), rle_c([6, 6, 36], 6, 8)
    eq("12 touching", iou(col0, col1), 0.0)
    far = np.zeros((6, 8), dtype=np.uint8)
    far[0:2, 5:7] = 1
    eq("12 disjoint", iou(enc(A6), enc(far)), 0.0)
    z = enc(np.zeros((6, 8)))
    for crowd in (0, 1):
        eq("12 empty dt", iou(z, enc(A6), crowd), 0.0)
        eq("12 empty gt", iou(enc(A6), z, crowd), 0.0)
        eq("12 empty both", iou(z, z, crowd), 0.0)
    big = np.zeros((4, 4), dtype=np.uint8)
    big[0:2, 0:2] = 1
    eq("12 other size, boxes overlap", iou(enc(big), enc(A6)), -1.0)
    far4 = np.zeros((4, 4), dtype=np.uint8)
    far4[3, 3] = 1
    eq("12 other size, boxes disjoint", iou(enc(far4), enc(A6)), 0.0)
    # 13 frbbox
    for bb, want in (([1.0, 1.0, 3.0, 2.0], [7, 2, 4, 2, 4, 2, 27]), ([1.5, 1.5, 2.0, 2.0], [14, 2, 4, 2, 26]), ([1.0, 1.0, 0.0, 2.0], [48])):
        eq("13 frbbox %r" % (bb,), counts_of(str_rle(pm.frBbox(np.array([bb]), 6, 8)[0])), want)
    return n


def hand_run(gts, dets):
    """The 12 numbers of COCOeval 'segm' for a 100 x 100 image: gts (seg, area, crowd), dets as dicts."""
    ds = {"images": [{"id": 1, "width": 100, "height": 100}], "categories": [{"id": 1, "name": "c"}],
          "annotations": []}
    for n, (seg, area, crowd) in enumerate(gts):
        r = ann_rle(seg, 100, 100)
        ds["annotations"].append({"id": n + 1, "image_id": 1, "category_id": 1, "bbox": [float(v) for v in mu.toBbox(r)], "area": float(area),
                                  "iscrowd": crowd, "segmentation": seg})
    ref = reference(ds, json.dumps(dets), "segm")
    return ref["stats"]


def selftest_ap_hand():
    """Statements 24-31: the hand-derived AP numbers against pycocotools."""
    n = 0
    SQ = rle_c(poly_counts(box_corners(10, 10, 60, 60), 100, 100), 100, 100)
    SMALL = rle_c(poly_counts(box_corners(70, 70, 80, 80), 100, 100), 100, 100)
    EMPTY = rle_c([10000], 100, 100)
    gt_sq = [([box_corners(10.0, 10.0, 60.0, 60.0)], 2500.0, 0)]

    def check(what, gts, dets, want):
        nonlocal n
        got = hand_run(gts, dets)
        assert all(abs(a - b) <= 1e-12 for a, b in zip(got, want)) and len(got) == 12, "%s: pycocotools %r, the spec %r" % (what, got, want)
        n += 1

    def d(cat, seg, score, bbox=None):
        x = {"image_id": 1, "category_id": cat}
        if bbox is not None:
            x["bbox"] = bbox
        if seg is not None:
            x["segmentation"] = seg
        x["score"] = score
        return x

    P = [1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1, -1]
    HALF = [.5, .5, .5, -1, 1, -1, 0, 1, 1, -1, 1, -1]
    check("24 perfect", gt_sq, [d(1, SQ, .8)], P)
    check("25 mask area small", gt_sq, [d(1, SMALL, .9), d(1, SQ, .8)], HALF)
    check("25 mask area empty", gt_sq, [d(1, EMPTY, .9), d(1, SQ, .8)], HALF)
    check("26 box area", gt_sq, [d(1, SMALL, .9, [70, 70, 40, 40]), d(1, SQ, .8, [10, 10, 50, 50])], [.5, .5, .5, -1, .5, -1, 0, 1, 1, -1, 1, -1])
    check("27 box only", gt_sq, [d(1, None, .9, [70, 70, 10, 10]), d(1, None, .8, [10, 10, 50, 50])], HALF)
    check("28 gt area", [(gt_sq[0][0], 500.0, 0)], [d(1, SQ, .8)], [1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1])
    two = [box_corners(10.0, 10.0, 40.0, 40.0), box_corners(30.0, 30.0, 60.0, 60.0)]
    union = str_rle(mu.merge(mu.frPyObjects(two, 100, 100)))
    first = rle_c(poly_counts(box_corners(10, 10, 40, 40), 100, 100), 100, 100)
    inter = rle_c(poly_counts(box_corners(30, 30, 40, 40), 100, 100), 100, 100)
    check("29 union", [(two, 1700.0, 0)], [d(1, union, .8)], P)
    check("29 first only", [(two, 1700.0, 0)], [d(1, first, .8)], [.1, 1, 0, -1, .1, -1, .1, .1, .1, -1, .1, -1])
    check("29 intersection", [(two, 1700.0, 0)], [d(1, inter, .8)], [0, 0, 0, -1, 0, -1, 0, 0, 0, -1, 0, -1])
    two2 = [box_corners(10.0, 10.0, 40.0, 30.0), box_corners(50.0, 10.0, 60.0, 50.0)]
    union2 = str_rle(mu.merge(mu.frPyObjects(two2, 100, 100)))
    first2 = rle_c(poly_counts(box_corners(10, 10, 40, 30), 100, 100), 100, 100)
    S = [1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1]
    check("29 union 600+400", [(two2, 1000.0, 0)], [d(1, union2, .8)], S)
    check("29 first 600", [(two2, 1000.0, 0)], [d(1, first2, .8)], [.3, 1, 0, .3, -1, -1, .3, .3, .3, .3, -1, -1])
    crowd = {"size": [100, 100], "counts": [70, 30] * 100}
    c1 = rle_c(poly_counts(box_corners(5, 75, 25, 95), 100, 100), 100, 100)
    c2 = rle_c(poly_counts(box_corners(40, 72, 90, 98), 100, 100), 100, 100)
    check("30 crowd rle", gt_sq + [(crowd, 3000.0, 1)], [d(1, c1, .9), d(1, c2, .85), d(1, SQ, .8)], [1, 1, 1, -1, 1, -1, 0, 1, 1, -1, 1, -1])
    B = HALF
    first_d = d(99, SMALL, .95, [0, 0, 5, 5])
    check("31 first dt, category 99, with bbox", gt_sq, [first_d, d(1, SMALL, .9, [70, 70, 40, 40]), d(1, SQ, .8, [10, 10, 50, 50])],
          [.5, .5, .5, -1, .5, -1, 0, 1, 1, -1, 1, -1])
    check("31 first dt, category 99, no bbox", gt_sq, [d(99, SMALL, .95), d(1, SMALL, .9, [70, 70, 40, 40]), d(1, SQ, .8, [10, 10, 50, 50])], B)
    # a dt without a bbox in a box-mode file: pycocotools raises KeyError (the C reader refuses it)
    try:
        hand_run(gt_sq, [d(1, SMALL, .9, [70, 70, 40, 40]), d(1, SQ, .8)])
    except KeyError:
        n += 1
    else:
        raise AssertionError("pycocotools accepted a box-mode file with a dt without a bbox")
    # P6: in box mode the area is the bbox's even when a mask is given; in mask mode a list as segmentation raises TypeError
    try:
        hand_run(gt_sq, [d(1, [box_corners(10.0, 10.0, 60.0, 60.0)], .9)])
    except TypeError:
        n += 1
    else:
        raise AssertionError("pycocotools accepted a polygon as a mask-mode detection")
    return n


def selftest_roundtrip():
    """The hand constants of statement 38 against pycocotools."""
    ds = ROUNDTRIP
    sizes = {im["id"]: (im["height"], im["width"]) for im in ds["images"]}
    for a, (h, w, runs, bb) in zip(ds["annotations"], ROUNDTRIP_MASKS):
        assert sizes[a["image_id"]] == (h, w)
        r = ann_rle(a["segmentation"], h, w)
        rr = str_rle(r)
        assert counts_of(rr) == runs, (a["id"], counts_of(rr), runs)
        assert [int(v) for v in mu.toBbox(rr)] == bb, (a["id"], mu.toBbox(rr), bb)
    return len(ds["annotations"])


def dataset_ok():
    return {"images": [{"id": 5, "width": 10, "height": 20}, {"id": 2, "width": 7, "height": 9}],
            "categories": [{"id": 3, "name": "a"}],
            "annotations": [
                {"id": 1, "image_id": 2, "category_id": 3, "bbox": [1, 2.5, 3, 4], "area": 12, "iscrowd": 0, "segmentation": [[1, 1, 4, 1, 4, 3, 1, 3]]},
                {"id": 2, "image_id": 5, "category_id": 3, "bbox": [0.1, 0.2, 0.30000000000000004, 1e-05], "area": 0.5, "iscrowd": 0,
                 "segmentation": [[0, 0, 5, 0, 5, 5], [1.5, 1.5, 2.5, 1.5, 2.5, 2.5]]},
                {"id": 3, "image_id": 5, "category_id": 3, "bbox": [0, 0, 10, 20], "area": 200, "iscrowd": 1, "segmentation": {"size": [20, 10], "counts": [100, 50, 50]}},
                {"id": 4, "image_id": 2, "category_id": 3, "bbox": [0, 0, 7, 9], "area": 63, "iscrowd": 0, "segmentation": {"size": [9, 7], "counts": "724000g0"}},
            ]}


def selftest_converter():
    ok = dataset_ok()
    want = ("MAPGT\t2\t2\t1\t4\n"
            "5\t10\t20\n2\t7\t9\n3\n"
            "2\t3\t1.0\t2.5\t3.0\t4.0\t12.0\t0\tP1.0,1.0,4.0,1.0,4.0,3.0,1.0,3.0\n"
            "5\t3\t0.1\t0.2\t0.30000000000000004\t1e-05\t0.5\t0\tP0.0,0.0,5.0,0.0,5.0,5.0;1.5,1.5,2.5,1.5,2.5,2.5\n"
            "5\t3\t0.0\t0.0\t10.0\t20.0\t200.0\t1\tU20x10:100,50,50\n"
            "2\t3\t0.0\t0.0\t7.0\t9.0\t63.0\t0\tS9x7:724000g0\n")
    got = conv.convert(ok, segm=True)
    assert got == want, "exact text:\n%r\n%r" % (got, want)
    # without segm the output is the version 1 text of the same dataset, byte for byte
    v1 = conv.convert(ok)
    assert v1.startswith("MAPGT\t1\t2\t1\t4\n") and v1.count("\n") == 8 and all(line.count("\t") == 7 for line in v1.splitlines()[4:]), v1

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

    seg = ["annotations", 0, "segmentation"]
    seg2 = ["annotations", 1, "segmentation"]
    rle2 = ["annotations", 2, "segmentation"]
    rle4 = ["annotations", 3, "segmentation"]
    inf, nan = float("inf"), float("nan")
    rows = [   # (what, dataset, text the message must contain)
        ("no segmentation", mutate(delk(seg)), "annotation 1"),
        ("segmentation a number", mutate(setk(seg, 5)), "annotation 1"),
        ("segmentation null", mutate(setk(seg, None)), "annotation 1"),
        ("segmentation []", mutate(setk(seg, [])), "annotation 1"),
        ("segmentation [[]]", mutate(setk(seg, [[]])), "annotation 1"),
        ("polygon of 4", mutate(setk(seg, [[1, 2, 3, 4]])), "annotation 1"),
        ("polygon of 5", mutate(setk(seg, [[1, 2, 3, 4, 5]])), "annotation 1"),
        ("polygon of 7", mutate(setk(seg, [[1, 2, 3, 4, 5, 6, 7]])), "annotation 1"),
        ("second polygon of 4", mutate(setk(seg2, [[0, 0, 5, 0, 5, 5], [1, 2, 3, 4]])), "annotation 2"),
        ("polygon not a list", mutate(setk(seg, [5])), "annotation 1"),
        ("polygon with a bool", mutate(setk(seg, [[1, 1, 4, 1, 4, True]])), "annotation 1"),
        ("polygon with a string", mutate(setk(seg, [[1, 1, 4, 1, 4, "3"]])), "annotation 1"),
        ("polygon with NaN", mutate(setk(seg, [[1, 1, 4, 1, 4, nan]])), "annotation 1"),
        ("polygon with Infinity", mutate(setk(seg, [[1, 1, 4, 1, inf, 3]])), "annotation 1"),
        ("polygon with 10**7", mutate(setk(seg, [[1, 1, 4, 1, 4, 10 ** 7]])), "annotation 1"),
        ("polygon with a huge int", mutate(setk(seg, [[1, 1, 4, 1, 4, 10 ** 400]])), "annotation 1"),
        ("polygon with 2**20 + 1", mutate(setk(seg, [[1, 1, 4, 1, 4, 2 ** 20 + 1]])), "annotation 1"),
        ("size of 3 numbers", mutate(setk(rle2 + ["size"], [20, 10, 1])), "annotation 3"),
        ("size floats", mutate(setk(rle2 + ["size"], [20.0, 10.0])), "annotation 3"),
        ("size transposed", mutate(setk(rle2 + ["size"], [10, 20])), "annotation 3"),
        ("size of the wrong image", mutate(setk(rle4 + ["size"], [20, 10])), "annotation 4"),
        ("size missing", mutate(delk(rle2 + ["size"])), "annotation 3"),
        ("counts missing", mutate(delk(rle2 + ["counts"])), "annotation 3"),
        ("counts a string with a character of 47", mutate(setk(rle4 + ["counts"], "72/")), "annotation 4"),
        ("counts a string with a character of 112", mutate(setk(rle4 + ["counts"], "72p")), "annotation 4"),
        ("counts an empty string", mutate(setk(rle4 + ["counts"], "")), "annotation 4"),
        ("counts a number", mutate(setk(rle4 + ["counts"], 7)), "counts must be a list or a string"),
        ("counts a list with a float", mutate(setk(rle2 + ["counts"], [100, 50.0, 50])), "annotation 3"),
        ("counts a list with a bool", mutate(setk(rle2 + ["counts"], [100, True, 50])), "annotation 3"),
        ("counts a list with a negative", mutate(setk(rle2 + ["counts"], [100, -1, 50])), "annotation 3"),
        ("counts a list with 2**32", mutate(setk(rle2 + ["counts"], [100, 2 ** 32, 50])), "annotation 3"),
        ("image of 2**16 x 2**15", mutate(lambda d: d["images"][0].update(height=2 ** 16, width=2 ** 15)), "annotation 2"),
    ]
    for what, ds, needle in rows:
        try:
            conv.convert(ds, segm=True)
        except conv.Refusal as e:
            assert needle in str(e), "%s: message %r lacks %r" % (what, str(e), needle)
        else:
            raise AssertionError("%s: not refused" % what)
    # the limits of the C reader, with the constants lowered
    saved = (conv.MAX_POLYS, conv.MAX_POLY_NUMS)
    try:
        conv.MAX_POLYS = 1
        try:
            conv.convert(ok, segm=True)
        except conv.Refusal as e:
            assert "annotation 2" in str(e) and "polygons" in str(e), str(e)
        else:
            raise AssertionError("more polygons than the limit: not refused")
        conv.MAX_POLYS = saved[0]
        conv.MAX_POLY_NUMS = 4
        try:
            conv.convert(ok, segm=True)
        except conv.Refusal as e:
            assert "annotation 1" in str(e) and "numbers" in str(e), str(e)
        else:
            raise AssertionError("more numbers than the limit: not refused")
    finally:
        conv.MAX_POLYS, conv.MAX_POLY_NUMS = saved
    return len(rows) + 4


def selftest_main():
    """The command line with --segm: exit status, message, no output file on a refusal."""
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

        good = put("good.json", json.dumps(dataset_ok()).encode())
        out = os.path.join(d, "out.tsv")
        run(["--segm", good, out], 0)
        assert open(out, "rb").read().decode() == conv.convert(dataset_ok(), segm=True)
        run([good, out], 0)
        assert open(out, "rb").read().decode() == conv.convert(dataset_ok())
        bad = dict(dataset_ok())
        bad["annotations"] = [dict(bad["annotations"][0])]
        del bad["annotations"][0]["segmentation"]
        badp = put("bad.json", json.dumps(bad).encode())
        before = open(out, "rb").read()
        run(["--segm", badp, out], 1, "coco2tsv: annotation 1")
        assert open(out, "rb").read() == before, "a refusal touched the output file"
        fresh = os.path.join(d, "fresh.tsv")
        run(["--segm", badp, fresh], 1, "annotation 1")
        assert not os.path.exists(fresh)
        run([badp, fresh], 0)       # the same file without --segm is fine
        run(["--segm"], 2, "usage")
        run(["--segm", good], 2, "usage")
        run([good, out, "x"], 2, "usage")
        n += 8
    return n


def selftest_port():
    """The plain-arithmetic port of rleFrPoly against the polygons of rle_poly.txt, and the fused port."""
    cases = poly_cases(Gen(1001))
    plain_diff = fused_diff = zero_len = 0
    for h, w, p in cases:
        want = counts_of(poly_rle(p, h, w))
        plain_diff += port_frpoly(p, h, w, False) != want
        fused_diff += port_frpoly(p, h, w, True) != want
        zero_len += has_zero_length_edge(p)
    assert plain_diff >= 10, "only %d polygons that a plain-arithmetic port gets wrong" % plain_diff
    assert zero_len >= 20, "only %d polygons with a zero-length edge" % zero_len
    assert fused_diff == 0, "the fused port differs from pycocotools on %d polygons" % fused_diff
    return len(cases), plain_diff, zero_len


def cmd_selftest():
    versions_ok()
    n = selftest_hand()
    n2 = selftest_ap_hand()
    n3 = selftest_roundtrip()
    n4 = selftest_converter()
    n5 = selftest_main()
    npoly, plain_diff, zero_len = selftest_port()
    a = generate()
    b = generate()
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a), "two generations differ"
    print("gen_segm_golden --selftest: OK (%d RLE hand values, %d AP hand cases, %d round-trip masks, %d converter rows, %d command-line checks, "
          "%d polygons of which %d differ under plain arithmetic and %d have a zero-length edge, two identical generations of %d files)"
          % (n, n2, n3, n4, n5, npoly, plain_diff, zero_len, len(a)))
    return 0


def main(argv):
    if len(argv) == 2 and argv[1] == "--write":
        return cmd_write()
    if len(argv) == 2 and argv[1] == "--check":
        return cmd_check()
    if len(argv) == 2 and argv[1] == "--selftest":
        return cmd_selftest()
    sys.stderr.write("usage: gen_segm_golden.py --write | --check | --selftest\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
