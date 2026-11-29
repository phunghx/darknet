#!/usr/bin/env python3
"""Turn a COCO instances_*.json into the MAPGT text file that src/map.c reads.

    coco2tsv.py <instances.json> <out.tsv>

Standard library only. Format (MAPGT version 1: ASCII, LF line ends, TAB between fields):

    MAPGT <TAB> 1 <TAB> NI <TAB> NC <TAB> NA
    NI lines   image_id width height
    NC lines   category_id
    NA lines   image_id category_id x y w h area iscrowd      (the order of the JSON file)

Integers are written as 0 or [1-9][0-9]*, below 2**31. Reals use Python's repr of a float, which
round-trips a double. Kept from the JSON: images[].id, width, height; categories[].id;
annotations[].image_id, category_id, bbox, area, iscrowd (and id, only to check it).

The converter refuses what pycocotools would quietly mishandle, so no drop or merge hides in a
ground-truth file: an annotation of an image or a category that is not listed (pycocotools drops
it), an annotation id below 1 or repeated (pycocotools matches on the id, so id 0 turns a perfect
match into a miss), a bool or a float where an integer is needed, a NaN or an infinity, a box that
is not four finite numbers, an iscrowd other than 0 or 1. Exit status 1 and no output file on a
refusal: "coco2tsv: <message>" on stderr.
"""
import json
import math
import os
import sys
import tempfile

INT_LIM = 2 ** 31
MAX_IMAGES, MAX_CATS, MAX_ANNS = 1 << 24, 1 << 16, 1 << 26   # the limits of the C reader


class Refusal(Exception):
    pass


def _int(v, what, lo, hi):
    """An int (not a bool, not a float) with lo <= v < hi."""
    if type(v) is not int:
        raise Refusal("%s must be an integer, got %s" % (what, type(v).__name__))
    if not lo <= v < hi:
        raise Refusal("%s %d is outside [%d, %d)" % (what, v, lo, hi))
    return v


def _real(v, what):
    """A finite number (int or float, not a bool), written with repr of a float."""
    if type(v) not in (int, float):
        raise Refusal("%s must be a number, got %s" % (what, type(v).__name__))
    try:
        f = float(v)
    except OverflowError:
        raise Refusal("%s is not finite" % what)
    if not math.isfinite(f):
        raise Refusal("%s is not finite" % what)
    return repr(f)


def _list(ds, key):
    if key not in ds:
        raise Refusal("the key '%s' is missing" % key)
    if type(ds[key]) is not list:
        raise Refusal("'%s' must be a list, got %s" % (key, type(ds[key]).__name__))
    return ds[key]


def _obj(o, what):
    if type(o) is not dict:
        raise Refusal("%s must be an object, got %s" % (what, type(o).__name__))
    return o


def _key(o, key, what):
    if key not in o:
        raise Refusal("%s: the key '%s' is missing" % (what, key))
    return o[key]


def convert(dataset):
    """The MAPGT text of a COCO instances dataset (a dict), or Refusal."""
    if type(dataset) is not dict:
        raise Refusal("the top level must be an object, got %s" % type(dataset).__name__)
    images = _list(dataset, "images")
    cats = _list(dataset, "categories")
    anns = _list(dataset, "annotations")
    if len(images) > MAX_IMAGES or len(cats) > MAX_CATS or len(anns) > MAX_ANNS:
        raise Refusal("%d images, %d categories, %d annotations exceed the reader's limits %d, %d, %d"
                      % (len(images), len(cats), len(anns), MAX_IMAGES, MAX_CATS, MAX_ANNS))
    lines = []
    img_ids, cat_ids, ann_ids = set(), set(), set()
    for n, im in enumerate(images):
        im = _obj(im, "images[%d]" % n)
        iid = _int(_key(im, "id", "images[%d]" % n), "image id", 0, INT_LIM)
        if iid in img_ids:
            raise Refusal("duplicate image id %d" % iid)
        img_ids.add(iid)
        w = _int(_key(im, "width", "image %d" % iid), "image %d width" % iid, 1, INT_LIM)
        h = _int(_key(im, "height", "image %d" % iid), "image %d height" % iid, 1, INT_LIM)
        lines.append("%d\t%d\t%d" % (iid, w, h))
    for n, c in enumerate(cats):
        c = _obj(c, "categories[%d]" % n)
        cid = _int(_key(c, "id", "categories[%d]" % n), "category id", 0, INT_LIM)
        if cid in cat_ids:
            raise Refusal("duplicate category id %d" % cid)
        cat_ids.add(cid)
        lines.append("%d" % cid)
    for n, a in enumerate(anns):
        a = _obj(a, "annotations[%d]" % n)
        aid = _int(_key(a, "id", "annotations[%d]" % n), "annotation id", 1, 1 << 62)
        what = "annotation %d" % aid
        if aid in ann_ids:
            raise Refusal("duplicate annotation id %d" % aid)
        ann_ids.add(aid)
        iid = _int(_key(a, "image_id", what), what + " image_id", 0, INT_LIM)
        cid = _int(_key(a, "category_id", what), what + " category_id", 0, INT_LIM)
        if iid not in img_ids:
            raise Refusal("%s: image_id %d is not listed in images" % (what, iid))
        if cid not in cat_ids:
            raise Refusal("%s: category_id %d is not listed in categories" % (what, cid))
        bb = _key(a, "bbox", what)
        if type(bb) is not list or len(bb) != 4:
            raise Refusal("%s: bbox must be a list of 4 numbers" % what)
        box = [_real(v, what + " bbox value") for v in bb]
        area = _real(_key(a, "area", what), what + " area")
        crowd = _int(_key(a, "iscrowd", what), what + " iscrowd", 0, 2)
        lines.append("\t".join([str(iid), str(cid)] + box + [area, str(crowd)]))
    head = "MAPGT\t1\t%d\t%d\t%d" % (len(images), len(cats), len(anns))
    return head + "\n" + "\n".join(lines) + ("\n" if lines else "")


def _reject_constant(name):
    raise Refusal("the file contains %s, which is not JSON" % name)


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("usage: coco2tsv.py <instances.json> <out.tsv>\n")
        return 2
    src, dst = argv[1], argv[2]
    try:
        with open(src, "rb") as f:
            data = f.read()
        try:
            dataset = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
        except UnicodeDecodeError as e:
            raise Refusal("%s is not UTF-8: %s" % (src, e))
        except json.JSONDecodeError as e:
            raise Refusal("%s is not JSON: %s" % (src, e))
        text = convert(dataset)
    except Refusal as e:
        sys.stderr.write("coco2tsv: %s\n" % e)
        return 1
    except OSError as e:
        sys.stderr.write("coco2tsv: %s\n" % e)
        return 1
    try:
        fd, tmp = tempfile.mkstemp(prefix=".coco2tsv.", dir=os.path.dirname(os.path.abspath(dst)))
    except OSError as e:
        sys.stderr.write("coco2tsv: cannot write %s: %s\n" % (dst, e))
        return 1
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("ascii"))
        um = os.umask(0)
        os.umask(um)
        os.chmod(tmp, 0o666 & ~um)   # mkstemp makes the file 0600
        os.replace(tmp, dst)
    except OSError as e:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        sys.stderr.write("coco2tsv: cannot write %s: %s\n" % (dst, e))
        return 1
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
