#!/usr/bin/env python3
"""Turn a COCO instances_*.json into the packed label file (version 1) that the AYOLO_DATA loader of src/ayolo_data.c reads.

    coco2darknet.py [--segm] <instances.json> <out.ayl>
    coco2darknet.py --selftest

Standard library only (tools/coco2tsv.py is loaded by path for its checkers and limits; it stays unedited). The format (ASCII, LF line ends, TAB between
fields, canonical integers 0 or [1-9][0-9]*, reals as Python's repr of a float, which round-trips a double):

    AYL <TAB> 1 <TAB> SEGM <TAB> NI <TAB> NC <TAB> NO
    per image, by ascending image id:   I <TAB> file name <TAB> width <TAB> height <TAB> N
    then its N objects, by ascending annotation id:
        O <TAB> class <TAB> x1 <TAB> y1 <TAB> x2 <TAB> y2 <TAB> NP  and NP times  <TAB> x,y,x,y,...

SEGM is 0 or 1 (1 with --segm); the class is the rank of the category id among the sorted category ids (on COCO, class k = coco_ids[k] of
examples/detector.c); the box is the annotation's bbox clipped to the image (original pixels); a polygon part is not clipped. Without --segm the
segmentation is not read: SEGM and every NP are 0.

Policy (counted and printed): an annotation with iscrowd = 1 is dropped (only its id, image and category are checked); a box whose clip to the image has
width or height <= 0 is dropped; with --segm a polygon part of an EVEN number of values under 6 is dropped from its object; an object left without a
part, or with an empty segmentation, is KEPT with NP 0 (its box and class are trained, its mask is empty); an image without a kept object is kept with N 0.

Refused (exit 1, "coco2darknet: <message>" naming the id, no output file): an annotation of an image or a category that is not listed; a duplicate image,
category or annotation id; an annotation id below 1; a file_name that is missing, not a string, not 1 to 255 printable ASCII bytes, holds "/" or repeats;
no category at all; an image width or height outside 1..1048576; a bbox that is not four finite numbers; an iscrowd other than 0 and 1; a JSON constant
(NaN, Infinity); with --segm, for a non-crowd annotation: a segmentation that is not a list, a polygon that is not a list, a value that is a bool, a
string, not finite or beyond +-2**20, an ODD number of values, more than 2**16 polygons or 2**20 values, an RLE object.

Stdout, in order: images=, images_with_objects=, annotations=, objects=, dropped_crowd=, dropped_degenerate_box=, dropped_polygon_parts=,
objects_without_polygon=, classes=. The script checks annotations = objects + dropped_crowd + dropped_degenerate_box (compared, never hard-coded).
"""
import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = _load("coco2tsv")
Refusal = conv.Refusal

MAX_IMAGES = 1 << 24           # NI of the C reader
MAX_CLASSES = 65535            # NC
MAX_OBJECTS = 1 << 26          # NO
MAX_SIDE = 1048576             # image width and height
MAX_COORD = conv.MAX_COORD     # |polygon value|
MAX_POLYS = conv.MAX_POLYS     # polygons of one annotation (NP)
MAX_POLY_NUMS = conv.MAX_POLY_NUMS


def _name(v, iid):
    if type(v) is not str:
        raise Refusal("image %d: file_name must be a string, got %s" % (iid, type(v).__name__))
    if not 1 <= len(v) <= 255:
        raise Refusal("image %d: file_name has %d characters (1 to 255 are allowed)" % (iid, len(v)))
    for ch in v:
        if not 0x20 <= ord(ch) <= 0x7e:
            raise Refusal("image %d: file_name %r holds a character that is not printable ASCII" % (iid, v))
    if "/" in v:
        raise Refusal("image %d: file_name %r holds a '/'" % (iid, v))
    return v


def _fin(v, what):
    """A finite number (int or float, not a bool) as a float."""
    if type(v) not in (int, float):
        raise Refusal("%s must be a number, got %s" % (what, type(v).__name__))
    try:
        f = float(v)
    except OverflowError:
        raise Refusal("%s is not finite" % what)
    if not math.isfinite(f):
        raise Refusal("%s is not finite" % what)
    return f


def _parts(seg, what):
    """The polygon parts of a non-crowd segmentation: (parts to keep as lists of floats, number of parts dropped)."""
    if type(seg) is not list:
        raise Refusal("%s: segmentation must be a list of polygons, got %s" % (what, type(seg).__name__))
    if len(seg) > MAX_POLYS:
        raise Refusal("%s: %d polygons exceed the limit %d" % (what, len(seg), MAX_POLYS))
    keep, dropped = [], 0
    for n, poly in enumerate(seg):
        if type(poly) is not list:
            raise Refusal("%s: polygon %d must be a list, got %s" % (what, n, type(poly).__name__))
        if len(poly) > MAX_POLY_NUMS:
            raise Refusal("%s: polygon %d has %d numbers, over the limit %d" % (what, n, len(poly), MAX_POLY_NUMS))
        vals = []
        for v in poly:
            if type(v) not in (int, float):
                raise Refusal("%s: polygon %d holds a %s, not a number" % (what, n, type(v).__name__))
            f = _fin(v, "%s: polygon %d value" % (what, n))
            if abs(f) > MAX_COORD:
                raise Refusal("%s: polygon %d holds %r, beyond +-%d" % (what, n, f, MAX_COORD))
            vals.append(f)
        if len(vals) % 2:
            raise Refusal("%s: polygon %d has an odd number of values (%d)" % (what, n, len(vals)))
        if len(vals) < 6:
            dropped += 1
        else:
            keep.append(vals)
    return keep, dropped


def convert(dataset, segm=False):
    """(the packed text, the counts) of a COCO instances dataset (a dict), or Refusal."""
    if type(dataset) is not dict:
        raise Refusal("the top level must be an object, got %s" % type(dataset).__name__)
    images = conv._list(dataset, "images")
    cats = conv._list(dataset, "categories")
    anns = conv._list(dataset, "annotations")
    if len(images) > MAX_IMAGES or len(cats) > MAX_CLASSES or len(anns) > MAX_OBJECTS + (1 << 24):
        raise Refusal("%d images, %d categories, %d annotations exceed the limits %d, %d, %d" % (len(images), len(cats), len(anns), MAX_IMAGES, MAX_CLASSES, MAX_OBJECTS))
    if not cats:
        raise Refusal("the file lists no category: a class table cannot be built")
    cat_ids = []
    seen = set()
    for n, c in enumerate(cats):
        c = conv._obj(c, "categories[%d]" % n)
        cid = conv._int(conv._key(c, "id", "categories[%d]" % n), "category id", 0, conv.INT_LIM)
        if cid in seen:
            raise Refusal("duplicate category id %d" % cid)
        seen.add(cid)
        cat_ids.append(cid)
    rank = {cid: k for k, cid in enumerate(sorted(cat_ids))}
    img = {}
    names = set()
    for n, im in enumerate(images):
        im = conv._obj(im, "images[%d]" % n)
        iid = conv._int(conv._key(im, "id", "images[%d]" % n), "image id", 0, conv.INT_LIM)
        if iid in img:
            raise Refusal("duplicate image id %d" % iid)
        name = _name(conv._key(im, "file_name", "image %d" % iid), iid)
        if name in names:
            raise Refusal("image %d: duplicate file_name %r" % (iid, name))
        names.add(name)
        w = conv._int(conv._key(im, "width", "image %d" % iid), "image %d width" % iid, 1, MAX_SIDE + 1)
        h = conv._int(conv._key(im, "height", "image %d" % iid), "image %d height" % iid, 1, MAX_SIDE + 1)
        img[iid] = (name, w, h)
    objs = {iid: [] for iid in img}
    ann_ids = set()
    n_crowd = n_degenerate = n_parts_dropped = n_no_poly = n_obj = 0
    for n, a in enumerate(anns):
        a = conv._obj(a, "annotations[%d]" % n)
        aid = conv._int(conv._key(a, "id", "annotations[%d]" % n), "annotation id", 1, 1 << 62)
        what = "annotation %d" % aid
        if aid in ann_ids:
            raise Refusal("duplicate annotation id %d" % aid)
        ann_ids.add(aid)
        iid = conv._int(conv._key(a, "image_id", what), what + " image_id", 0, conv.INT_LIM)
        cid = conv._int(conv._key(a, "category_id", what), what + " category_id", 0, conv.INT_LIM)
        if iid not in img:
            raise Refusal("%s: image_id %d is not listed in images" % (what, iid))
        if cid not in rank:
            raise Refusal("%s: category_id %d is not listed in categories" % (what, cid))
        crowd = conv._int(conv._key(a, "iscrowd", what), what + " iscrowd", 0, 2)
        if crowd:
            n_crowd += 1
            continue
        bb = conv._key(a, "bbox", what)
        if type(bb) is not list or len(bb) != 4:
            raise Refusal("%s: bbox must be a list of 4 numbers" % what)
        x, y, w, h = [_fin(v, what + " bbox value") for v in bb]
        keep, dropped = [], 0
        if segm:
            keep, dropped = _parts(conv._key(a, "segmentation", what), what)
        W, H = img[iid][1], img[iid][2]
        x1, y1, x2, y2 = max(x, 0.0), max(y, 0.0), min(x + w, float(W)), min(y + h, float(H))
        if not (x2 > x1 and y2 > y1):
            n_degenerate += 1
            continue
        n_parts_dropped += dropped
        if not keep:
            n_no_poly += 1 if segm else 0
        n_obj += 1
        fields = ["O", str(rank[cid]), repr(x1), repr(y1), repr(x2), repr(y2), str(len(keep))]
        for vals in keep:
            fields.append(",".join(repr(v) for v in vals))
        objs[iid].append((aid, "\t".join(fields)))
    if n_obj > MAX_OBJECTS:
        raise Refusal("%d objects exceed the limit %d" % (n_obj, MAX_OBJECTS))
    n_anns = len(anns)
    if n_anns != n_obj + n_crowd + n_degenerate:
        raise Refusal("internal count mismatch: annotations %d != objects %d + crowd %d + degenerate %d" % (n_anns, n_obj, n_crowd, n_degenerate))
    lines = ["AYL\t1\t%d\t%d\t%d\t%d" % (1 if segm else 0, len(img), len(cats), n_obj)]
    with_objects = 0
    for iid in sorted(img):
        name, w, h = img[iid]
        lst = sorted(objs[iid], key=lambda t: t[0])
        if lst:
            with_objects += 1
        lines.append("I\t%s\t%d\t%d\t%d" % (name, w, h, len(lst)))
        lines.extend(line for _, line in lst)
    counts = [("images", len(img)), ("images_with_objects", with_objects), ("annotations", n_anns), ("objects", n_obj), ("dropped_crowd", n_crowd),
              ("dropped_degenerate_box", n_degenerate), ("dropped_polygon_parts", n_parts_dropped), ("objects_without_polygon", n_no_poly), ("classes", len(cats))]
    return "\n".join(lines) + "\n", counts


def _reject_constant(name):
    raise Refusal("the file contains %s, which is not JSON" % name)


def main(argv):
    args = list(argv[1:])
    if args == ["--selftest"]:
        return selftest()
    segm = bool(args) and args[0] == "--segm"
    if segm:
        args = args[1:]
    if len(args) != 2 or args[0].startswith("--"):
        sys.stderr.write("usage: coco2darknet.py [--segm] <instances.json> <out.ayl>\n       coco2darknet.py --selftest\n")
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
        text, counts = convert(dataset, segm)
    except Refusal as e:
        sys.stderr.write("coco2darknet: %s\n" % e)
        return 1
    except OSError as e:
        sys.stderr.write("coco2darknet: %s\n" % e)
        return 1
    try:
        fd, tmp = tempfile.mkstemp(prefix=".coco2darknet.", dir=os.path.dirname(os.path.abspath(dst)))
    except OSError as e:
        sys.stderr.write("coco2darknet: cannot write %s: %s\n" % (dst, e))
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
        sys.stderr.write("coco2darknet: cannot write %s: %s\n" % (dst, e))
        return 1
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    sys.stdout.write("".join("%s=%d\n" % kv for kv in counts))
    return 0


# ---------------------------------------------------------------- the self test
def selftest():
    import copy
    import random
    import shutil

    golden_path = os.path.join(HERE, "..", "tests", "golden", "ay_basic.json")
    with open(golden_path, "rb") as f:
        golden = json.loads(f.read().decode("utf-8"))
    tmpdir = tempfile.mkdtemp(prefix="coco2darknet.selftest.")
    bad = []

    def run(ds, segm, raw=None):
        """(exit status, stdout, stderr, the output file's bytes or None) of main on the dataset ds (or the raw JSON text)."""
        src = os.path.join(tmpdir, "in.json")
        dst = os.path.join(tmpdir, "out.ayl")
        if os.path.exists(dst):
            os.unlink(dst)
        with open(src, "wb") as f:
            f.write((raw if raw is not None else json.dumps(ds)).encode("utf-8"))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            st = main(["coco2darknet.py"] + (["--segm"] if segm else []) + [src, dst])
        data = None
        if os.path.exists(dst):
            with open(dst, "rb") as f:
                data = f.read()
        return st, out.getvalue(), err.getvalue(), data

    def refused(what, ds, segm, needles, raw=None):
        st, out, err, data = run(ds, segm, raw)
        ok = st == 1 and err.startswith("coco2darknet: ") and data is None and out == "" and all(n in err for n in needles)
        if not ok:
            bad.append("%s: exit %r, stderr %r, output file %s, wanted a refusal naming %r" % (what, st, err, "present" if data is not None else "absent", needles))

    def edit(fn):
        ds = copy.deepcopy(golden)
        fn(ds)
        return ds

    def ann(ds, aid):
        return next(a for a in ds["annotations"] if a["id"] == aid)

    def img(ds, iid):
        return next(i for i in ds["images"] if i["id"] == iid)

    # one refusal per D28 item
    refused("an annotation of an unlisted image", edit(lambda d: ann(d, 7).update(image_id=99)), True, ["annotation 7", "99"])
    refused("an annotation of an unlisted category", edit(lambda d: ann(d, 5).update(category_id=77)), True, ["annotation 5", "77"])
    refused("a duplicate image id", edit(lambda d: img(d, 30).update(id=10)), True, ["duplicate image id 10"])
    refused("a duplicate category id", edit(lambda d: d["categories"][1].update(id=3)), True, ["duplicate category id 3"])
    refused("a duplicate annotation id", edit(lambda d: ann(d, 4).update(id=2)), True, ["duplicate annotation id 2"])
    refused("an annotation id 0", edit(lambda d: ann(d, 4).update(id=0)), True, ["annotation id 0"])
    refused("a negative annotation id", edit(lambda d: ann(d, 4).update(id=-3)), True, ["annotation id -3"])
    refused("a missing file_name", edit(lambda d: img(d, 10).pop("file_name")), True, ["image 10", "file_name"])
    refused("a non-string file_name", edit(lambda d: img(d, 10).update(file_name=5)), True, ["image 10", "file_name"])
    refused("an empty file_name", edit(lambda d: img(d, 10).update(file_name="")), True, ["image 10"])
    refused("a file_name of 256 bytes", edit(lambda d: img(d, 10).update(file_name="n" * 256)), True, ["image 10", "256"])
    refused("a non-ASCII file_name", edit(lambda d: img(d, 10).update(file_name="é.jpg")), True, ["image 10"])
    refused("a control character in a file_name", edit(lambda d: img(d, 10).update(file_name="a\tb.jpg")), True, ["image 10"])
    refused("a file_name with a slash", edit(lambda d: img(d, 10).update(file_name="x/y.jpg")), True, ["image 10", "/"])
    refused("a duplicate file_name", edit(lambda d: img(d, 30).update(file_name="a.jpg")), True, ["image 30", "a.jpg"])
    refused("no categories", edit(lambda d: d.update(categories=[])), True, ["categor"])
    refused("an image width over 1048576", edit(lambda d: img(d, 10).update(width=1048577)), True, ["image 10", "width"])
    refused("an image height over 1048576", edit(lambda d: img(d, 10).update(height=1048577)), True, ["image 10", "height"])
    refused("an image width 0", edit(lambda d: img(d, 10).update(width=0)), True, ["image 10", "width"])
    refused("a bbox of 3 numbers", edit(lambda d: ann(d, 7).update(bbox=[1, 2, 3])), True, ["annotation 7", "bbox"])
    refused("a bbox holding a string", edit(lambda d: ann(d, 7).update(bbox=[1, 2, "3", 4])), True, ["annotation 7", "bbox"])
    refused("a bbox holding a bool", edit(lambda d: ann(d, 7).update(bbox=[1, 2, True, 4])), True, ["annotation 7", "bbox"])
    refused("a bbox that is not finite (an integer beyond a double)", edit(lambda d: ann(d, 7).update(bbox=[1, 2, 10 ** 400, 4])), True, ["annotation 7", "finite"])
    refused("a bbox that is not finite (1e999 in the text)", None, True, ["annotation 7", "finite"], raw=json.dumps(golden).replace('"bbox": [10, 8, 20, 16]', '"bbox": [10, 8, 1e999, 16]'))
    refused("iscrowd 2", edit(lambda d: ann(d, 7).update(iscrowd=2)), True, ["annotation 7", "iscrowd"])
    refused("iscrowd true", edit(lambda d: ann(d, 7).update(iscrowd=True)), True, ["annotation 7", "iscrowd"])
    refused("a NaN constant", None, True, ["NaN"], raw=json.dumps(golden).replace('"area": 320.0', '"area": NaN'))
    refused("an Infinity constant", None, True, ["Infinity"], raw=json.dumps(golden).replace('"area": 320.0', '"area": Infinity'))
    # segmentation, with --segm, on a non-crowd annotation
    refused("a segmentation that is a string", edit(lambda d: ann(d, 7).update(segmentation="x")), True, ["annotation 7", "segmentation"])
    refused("a missing segmentation", edit(lambda d: ann(d, 7).pop("segmentation")), True, ["annotation 7", "segmentation"])
    refused("a polygon that is not a list", edit(lambda d: ann(d, 7).update(segmentation=[5])), True, ["annotation 7", "polygon 0"])
    refused("a bool in a polygon", edit(lambda d: ann(d, 7).update(segmentation=[[1, 2, 3, 4, 5, True]])), True, ["annotation 7", "polygon 0"])
    refused("a string in a polygon", edit(lambda d: ann(d, 7).update(segmentation=[[1, 2, 3, 4, 5, "6"]])), True, ["annotation 7", "polygon 0"])
    refused("a polygon value that is not finite (an integer beyond a double)", edit(lambda d: ann(d, 7).update(segmentation=[[1, 2, 3, 4, 5, 10 ** 400]])), True, ["annotation 7", "finite"])
    refused("a polygon value that is not finite (1e999 in the text)", None, True, ["annotation 7", "finite"], raw=json.dumps(golden).replace("30, 8, 30, 24, 10, 24", "30, 8, 30, 24, 10, 1e999"))
    refused("a polygon value beyond 2**20", edit(lambda d: ann(d, 7).update(segmentation=[[1, 2, 3, 4, 5, 1048577]])), True, ["annotation 7", "1048576"])
    refused("a polygon of an odd number of values", edit(lambda d: ann(d, 7).update(segmentation=[[1, 2, 3, 4, 5, 6, 7]])), True, ["annotation 7", "odd"])
    refused("a polygon of 5 values", edit(lambda d: ann(d, 7).update(segmentation=[[1, 2, 3, 4, 5]])), True, ["annotation 7", "odd"])
    refused("an RLE on a non-crowd annotation", edit(lambda d: ann(d, 7).update(segmentation={"counts": "ab0", "size": [48, 64]})), True, ["annotation 7", "segmentation"])
    refused("a bad segmentation on an annotation whose box is degenerate", edit(lambda d: ann(d, 9).update(segmentation=[[1, 2, 3]])), True, ["annotation 9", "odd"])
    refused("a missing image list", edit(lambda d: d.pop("images")), True, ["images"])

    # accepted: the golden, with and without --segm
    segm_lines = ["AYL|1|1|3|3|5", "I|a.jpg|64|48|2", "O|0|0.0|0.0|8.0|8.0|1|0.0,0.0,8.0,0.0,8.0,8.0,0.0,8.0", "O|2|10.0|8.0|30.0|24.0|1|10.0,8.0,30.0,8.0,30.0,24.0,10.0,24.0",
                  "I|b.jpg|100|80|3", "O|1|90.0|70.0|100.0|80.0|1|90.0,70.0,120.0,70.0,120.0,100.0", "O|0|1.5|2.5|11.5|12.5|0",
                  "O|2|0.0|0.0|5.0|5.0|2|0.0,0.0,5.0,0.0,5.0,5.0|0.0,0.0,5.0,5.0,0.0,5.0", "I|c.jpg|32|32|0"]
    box_lines = ["AYL|1|0|3|3|5", "I|a.jpg|64|48|2", "O|0|0.0|0.0|8.0|8.0|0", "O|2|10.0|8.0|30.0|24.0|0", "I|b.jpg|100|80|3", "O|1|90.0|70.0|100.0|80.0|0",
                 "O|0|1.5|2.5|11.5|12.5|0", "O|2|0.0|0.0|5.0|5.0|0", "I|c.jpg|32|32|0"]
    segm_counts = "images=3\nimages_with_objects=2\nannotations=7\nobjects=5\ndropped_crowd=1\ndropped_degenerate_box=1\ndropped_polygon_parts=1\nobjects_without_polygon=1\nclasses=3\n"
    box_counts = "images=3\nimages_with_objects=2\nannotations=7\nobjects=5\ndropped_crowd=1\ndropped_degenerate_box=1\ndropped_polygon_parts=0\nobjects_without_polygon=0\nclasses=3\n"
    for segm, lines, want_counts in ((True, segm_lines, segm_counts), (False, box_lines, box_counts)):
        want = "".join(l.replace("|", "\t") + "\n" for l in lines).encode("ascii")
        st, out, err, data = run(golden, segm)
        if not (st == 0 and data == want and out == want_counts and err == ""):
            bad.append("the golden dataset %s: exit %r, file %s, stdout %r, stderr %r" % ("with --segm" if segm else "without --segm", st, "equal" if data == want else "differs", out, err))
        # the same dataset with images and annotations (and categories) shuffled gives the same bytes
        rnd = random.Random(7)
        for _ in range(3):
            ds = copy.deepcopy(golden)
            rnd.shuffle(ds["images"])
            rnd.shuffle(ds["annotations"])
            rnd.shuffle(ds["categories"])
            st2, out2, err2, data2 = run(ds, segm)
            if not (st2 == 0 and data2 == want and out2 == want_counts):
                bad.append("the shuffled golden dataset %s gives other bytes" % ("with --segm" if segm else "without --segm"))
    # categories shuffled change the class numbers only through the ids: the rank is by sorted id, so the file is the same (checked above)
    # a crowd annotation with a malformed RLE is dropped without a look (with and without --segm)
    ds = edit(lambda d: ann(d, 11).update(segmentation={"counts": 5, "size": "x"}))
    for segm, lines in ((True, segm_lines), (False, box_lines)):
        want = "".join(l.replace("|", "\t") + "\n" for l in lines).encode("ascii")
        st, out, err, data = run(ds, segm)
        if not (st == 0 and data == want):
            bad.append("a crowd annotation with a malformed RLE is not dropped without a look (%s): exit %r, stderr %r" % ("--segm" if segm else "no --segm", st, err))
    # an RLE on a non-crowd annotation: ignored without --segm
    ds = edit(lambda d: ann(d, 7).update(segmentation={"counts": "ab0", "size": [48, 64]}))
    want = "".join(l.replace("|", "\t") + "\n" for l in box_lines).encode("ascii")
    st, out, err, data = run(ds, False)
    if not (st == 0 and data == want):
        bad.append("an RLE on a non-crowd annotation is not ignored without --segm: exit %r, stderr %r" % (st, err))
    # a width-0 box is dropped (annotation 9), a list of an empty and a 4-number part gives NP 0 / drops the part: the golden already holds both
    ds = edit(lambda d: ann(d, 4).update(segmentation=[[1, 2, 3, 4]]))
    st, out, err, data = run(ds, True)
    if not (st == 0 and "dropped_polygon_parts=2\n" in out and "objects_without_polygon=1\n" in out and b"O\t0\t1.5\t2.5\t11.5\t12.5\t0\n" in (data or b"")):
        bad.append("a 4-number part only: exit %r, stdout %r" % (st, out))
    # an image with no object is kept; a crowd-only image too
    ds = edit(lambda d: d["annotations"].clear())
    st, out, err, data = run(ds, True)
    if not (st == 0 and data is not None and data.startswith(b"AYL\t1\t1\t3\t3\t0\n") and "annotations=0\n" in out):
        bad.append("a dataset without annotations: exit %r, stdout %r" % (st, out))
    # usage
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        st = main(["coco2darknet.py", "--segm", "only-one-argument"])
    if not (st == 2 and err.getvalue().startswith("usage: coco2darknet.py")):
        bad.append("usage: exit %r, stderr %r" % (st, err.getvalue()))
    # a missing input file: exit 1, no output file
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        st = main(["coco2darknet.py", os.path.join(tmpdir, "nonexistent.json"), os.path.join(tmpdir, "o.ayl")])
    if not (st == 1 and err.getvalue().startswith("coco2darknet: ") and not os.path.exists(os.path.join(tmpdir, "o.ayl"))):
        bad.append("a missing input: exit %r, stderr %r" % (st, err.getvalue()))
    shutil.rmtree(tmpdir, ignore_errors=True)
    if bad:
        for b in bad:
            sys.stderr.write("selftest FAIL: %s\n" % b)
        return 1
    sys.stdout.write("coco2darknet selftest: PASS\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
