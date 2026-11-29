#!/usr/bin/env python3
"""Turn a COCO instances_*.json into the MAPGT text file that src/map.c reads.

    coco2tsv.py [--segm] <instances.json> <out.tsv>

Standard library only. Format (MAPGT version 1: ASCII, LF line ends, TAB between fields):

    MAPGT <TAB> 1 <TAB> NI <TAB> NC <TAB> NA
    NI lines   image_id width height
    NC lines   category_id
    NA lines   image_id category_id x y w h area iscrowd      (the order of the JSON file)

Integers are written as 0 or [1-9][0-9]*, below 2**31. Reals use Python's repr of a float, which
round-trips a double. Kept from the JSON: images[].id, width, height; categories[].id;
annotations[].image_id, category_id, bbox, area, iscrowd (and id, only to check it).

With --segm the output is MAPGT version 2: the header says 2 and every annotation line has a 9th field,
the segmentation (one TAB-free field), so that mask AP (src/map.c, iou_type segm) can be evaluated:

    P poly (; poly)*       polygons of reals (repr of a float, comma separated; an even count, at least 6)
    U <h> x <w> : c0,c1,.. uncompressed RLE counts (canonical integers below 2**32), h and w the image's
    S <h> x <w> : chars    the compressed RLE string (bytes 48..111), h and w the image's

Without --segm the output is byte for byte what it always was.

The converter refuses what pycocotools would quietly mishandle, so no drop or merge hides in a
ground-truth file: an annotation of an image or a category that is not listed (pycocotools drops
it), an annotation id below 1 or repeated (pycocotools matches on the id, so id 0 turns a perfect
match into a miss), a bool or a float where an integer is needed, a NaN or an infinity, a box that
is not four finite numbers, an iscrowd other than 0 or 1. With --segm also: an annotation without
segmentation, a segmentation that is neither a non-empty list of polygons nor an object with size and
counts, a polygon that is not a list or has an odd length or fewer than 6 numbers or holds a bool, a
string, a non-finite number or |v| > 2**20, more than 2**16 polygons or 2**20 numbers, a size that is
not the two integers [height, width] of the image, counts that are not a list of canonical integers in
[0, 2**32) or a non-empty string of bytes 48..111, an image with height * width > 2**31 - 1 (the counts
are not otherwise validated here: the C reader does it). Exit status 1 and no output file on a refusal:
"coco2tsv: <message>" on stderr.
"""
import json
import math
import os
import sys
import tempfile

INT_LIM = 2 ** 31
MAX_IMAGES, MAX_CATS, MAX_ANNS = 1 << 24, 1 << 16, 1 << 26   # the limits of the C reader
MAX_COORD = 1 << 20          # |coordinate| of a polygon (RLE_MAX_COORD)
MAX_POLYS = 1 << 16          # polygons of one annotation
MAX_POLY_NUMS = 1 << 20      # numbers of one polygon
MAX_PIXELS = 2 ** 31 - 1     # height * width of an image that carries a mask (RLE_MAX_PIXELS)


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


def _segm(seg, what, h, w):
    """The 9th field of a version 2 annotation line for the segmentation `seg` of an annotation on a
    w x h image (what: how the message names the annotation)."""
    if h * w > MAX_PIXELS:
        raise Refusal("%s: the image is %d x %d, height * width is over %d" % (what, h, w, MAX_PIXELS))
    if type(seg) is list:
        if not seg:
            raise Refusal("%s: segmentation is an empty list of polygons" % what)
        if len(seg) > MAX_POLYS:
            raise Refusal("%s: %d polygons exceed the limit %d" % (what, len(seg), MAX_POLYS))
        polys = []
        for n, poly in enumerate(seg):
            if type(poly) is not list:
                raise Refusal("%s: polygon %d must be a list, got %s" % (what, n, type(poly).__name__))
            if len(poly) % 2 or len(poly) < 6:
                raise Refusal("%s: polygon %d has %d numbers (an even count of at least 6 is needed)" % (what, n, len(poly)))
            if len(poly) > MAX_POLY_NUMS:
                raise Refusal("%s: polygon %d has %d numbers, over the limit %d" % (what, n, len(poly), MAX_POLY_NUMS))
            vals = []
            for v in poly:
                if type(v) not in (int, float):
                    raise Refusal("%s: polygon %d holds a %s, not a number" % (what, n, type(v).__name__))
                try:
                    f = float(v)
                except OverflowError:
                    raise Refusal("%s: polygon %d holds a number that is not finite" % (what, n))
                if not math.isfinite(f):
                    raise Refusal("%s: polygon %d holds a number that is not finite" % (what, n))
                if abs(f) > MAX_COORD:
                    raise Refusal("%s: polygon %d holds %r, beyond +-%d" % (what, n, f, MAX_COORD))
                vals.append(repr(f))
            polys.append(",".join(vals))
        return "P" + ";".join(polys)
    if type(seg) is dict:
        if "size" not in seg or "counts" not in seg:
            raise Refusal("%s: segmentation object needs 'size' and 'counts'" % what)
        size, counts = seg["size"], seg["counts"]
        if (type(size) is not list or len(size) != 2 or type(size[0]) is not int or type(size[1]) is not int
                or size[0] != h or size[1] != w):
            raise Refusal("%s: size %r is not the image's [height, width] = [%d, %d]" % (what, size, h, w))
        if type(counts) is list:
            for c in counts:
                if type(c) is not int or not 0 <= c < 2 ** 32:
                    raise Refusal("%s: counts hold %r, not an integer in [0, 2**32)" % (what, c))
            return "U%dx%d:%s" % (h, w, ",".join(str(c) for c in counts))
        if type(counts) is str:
            if not counts or any(not 48 <= ord(ch) <= 111 for ch in counts):
                raise Refusal("%s: counts string is empty or holds a character outside bytes 48..111" % what)
            return "S%dx%d:%s" % (h, w, counts)
        raise Refusal("%s: counts must be a list or a string, got %s" % (what, type(counts).__name__))
    raise Refusal("%s: segmentation must be a list of polygons or an object, got %s" % (what, type(seg).__name__))


def convert(dataset, segm=False):
    """The MAPGT text of a COCO instances dataset (a dict), or Refusal. segm: version 2, with the segmentation."""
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
    img_hw = {}
    for n, im in enumerate(images):
        im = _obj(im, "images[%d]" % n)
        iid = _int(_key(im, "id", "images[%d]" % n), "image id", 0, INT_LIM)
        if iid in img_ids:
            raise Refusal("duplicate image id %d" % iid)
        img_ids.add(iid)
        w = _int(_key(im, "width", "image %d" % iid), "image %d width" % iid, 1, INT_LIM)
        h = _int(_key(im, "height", "image %d" % iid), "image %d height" % iid, 1, INT_LIM)
        img_hw[iid] = (h, w)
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
        fields = [str(iid), str(cid)] + box + [area, str(crowd)]
        if segm:
            h, w = img_hw[iid]
            fields.append(_segm(_key(a, "segmentation", what), what, h, w))
        lines.append("\t".join(fields))
    head = "MAPGT\t%d\t%d\t%d\t%d" % (2 if segm else 1, len(images), len(cats), len(anns))
    return head + "\n" + "\n".join(lines) + ("\n" if lines else "")


def _reject_constant(name):
    raise Refusal("the file contains %s, which is not JSON" % name)


def main(argv):
    args = list(argv[1:])
    segm = bool(args) and args[0] == "--segm"
    if segm:
        args = args[1:]
    if len(args) != 2:
        sys.stderr.write("usage: coco2tsv.py [--segm] <instances.json> <out.tsv>\n")
        return 2
    src, dst = args
    try:
        with open(src, "rb") as f:
            data = f.read()
        try:
            dataset = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
        except UnicodeDecodeError as e:
            raise Refusal("%s is not UTF-8: %s" % (src, e))
        except json.JSONDecodeError as e:
            raise Refusal("%s is not JSON: %s" % (src, e))
        text = convert(dataset, segm)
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
