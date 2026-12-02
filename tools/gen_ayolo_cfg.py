#!/usr/bin/env python3
"""Writes the ayolo model cfgs (M2d2, .planmcp/spec-m2d2-model-train.md D13 to D17).

ayolo-n, -s, -m and -s-seg are YOLOv8-shaped and DFL-free, written from the layers darknet has: [convolutional] with SiLU and batch
normalisation, [route] (concatenation and copy; there is no channel slice, so a C2f's cv1 is two 1x1 convolutions), [shortcut], [maxpool],
[upsample], [detect] and, for the segmentation net, [proto]. Absolute layer indices everywhere.

    tools/gen_ayolo_cfg.py                         write cfg/ayolo-{n,s,m,s-seg}.cfg and tests/golden/ayolo_manifest.txt
    tools/gen_ayolo_cfg.py --check                 regenerate in memory and compare byte for byte with those files (exit 0 equal, 1 different)
    tools/gen_ayolo_cfg.py --out DIR [overrides]   write to DIR only (no manifest); the overrides are listed by --help

Exit 0 on success, 1 on a refusal (message on stderr), 2 on a usage error. Standard library only.
"""
import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name -> (depth multiple, width multiple, max channels, segmentation, subdivisions of the committed cfg)
NETS = {
    "n": (0.33, 0.25, 1024, False, 1),
    "s": (0.33, 0.50, 1024, False, 2),
    "m": (0.67, 0.75, 768, False, 4),
    "s-seg": (0.33, 0.50, 1024, True, 2),
}
ORDER = ["n", "s", "m", "s-seg"]

# the [net] section of the committed cfgs (spec D16); the generator holds them in this one table
DEFAULTS = {
    "batch": 64,
    "width": 640,
    "classes": 80,
    "max_rows": 160,
    "max_batches": 185000,
    "burn_in": 5000,
    "lr": 0.001,
    "min_lr": 0.00001,
    "ema": 0.9999,
    "clip": 10,
}

# the windows of ground-truth sizes of the three heads (spec D4)
WINDOWS = [(None, 64), (64, 128), (128, None)]


def fmt(x):
    """A number as a plain decimal: 0.00001, 0.9999, 10."""
    s = ("%.10f" % x).rstrip("0").rstrip(".")
    return s if s else "0"


def ceil8(x):
    return int(math.ceil(x / 8.0)) * 8


def width_of(c, wm, max_ch):
    return ceil8(min(c, max_ch) * wm)


def depth_of(k, d):
    return max(int(math.floor(k * d + 0.5)), 1)


class Net:
    """The layer list of one net: text, output shape, parameters and multiply-adds of every layer."""

    def __init__(self, size):
        self.size = size
        self.layers = []

    def prev(self):
        if self.layers:
            return self.layers[-1]
        return {"c": 3, "h": self.size, "w": self.size}

    def last(self):
        return len(self.layers) - 1

    def add(self, lines, c, h, w, note, params=0, macs=0, conv=False):
        self.layers.append({"text": ["# %d %s" % (len(self.layers), note)] + lines, "c": c, "h": h, "w": w, "params": params, "macs": macs, "conv": conv})
        return len(self.layers) - 1

    def conv(self, filters, size, stride, bn=True, init_scale=None, init_bias=None, note="conv"):
        p = self.prev()
        pad = size // 2
        h = (p["h"] + 2 * pad - size) // stride + 1
        w = (p["w"] + 2 * pad - size) // stride + 1
        nweights = p["c"] * filters * size * size
        lines = ["[convolutional]"]
        if bn:
            lines.append("batch_normalize=1")
        lines += ["filters=%d" % filters, "size=%d" % size, "stride=%d" % stride, "pad=%d" % pad]
        if not bn:
            lines.append("batch_normalize=0")
        lines.append("activation=silu" if bn else "activation=linear")
        if init_scale is not None:
            lines.append("init_scale=%s" % fmt(init_scale))
        if init_bias is not None:
            lines.append("init_bias=%s" % fmt(init_bias))
        return self.add(lines, filters, h, w, "%s %dx%d s%d" % (note, size, size, stride), nweights + filters + (filters if bn else 0), nweights * h * w, True)

    def route(self, idx, note="route"):
        c = sum(self.layers[i]["c"] for i in idx)
        first = self.layers[idx[0]]
        return self.add(["[route]", "layers=" + ",".join(str(i) for i in idx)], c, first["h"], first["w"], note)

    def upsample(self):
        p = self.prev()
        return self.add(["[upsample]", "stride=2"], p["c"], p["h"] * 2, p["w"] * 2, "upsample")

    def maxpool(self):
        p = self.prev()
        return self.add(["[maxpool]", "size=5", "stride=1"], p["c"], p["h"], p["w"], "maxpool 5")

    def shortcut(self):
        p = self.prev()
        return self.add(["[shortcut]", "from=-3", "activation=linear"], p["c"], p["h"], p["w"], "shortcut")

    # YOLOv8's C2f with cv1 split in two 1x1 convolutions: a, a copy of the input (route), b, k bottlenecks, concatenation, 1x1
    def c2f(self, c2, k, sc):
        c = c2 // 2
        inp = self.last()
        a = self.conv(c, 1, 1, note="c2f a")
        self.route([inp], "c2f copy of the input")
        b = self.conv(c, 1, 1, note="c2f b")
        parts = [a, b]
        for _ in range(k):
            self.conv(c, 3, 1, note="c2f bottleneck")
            last = self.conv(c, 3, 1, note="c2f bottleneck")
            if sc:
                last = self.shortcut()
            parts.append(last)
        self.route(parts, "c2f concat")
        return self.conv(c2, 1, 1, note="c2f out")

    def sppf(self, c2):
        c = self.prev()["c"] // 2
        a = self.conv(c, 1, 1, note="sppf in")
        pools = [self.maxpool(), self.maxpool(), self.maxpool()]
        self.route([a] + pools, "sppf concat")
        return self.conv(c2, 1, 1, note="sppf out")


def build(name, size, classes, max_rows):
    d, wm, max_ch, seg, _ = NETS[name]
    ch = lambda c: width_of(c, wm, max_ch)
    dep = lambda k: depth_of(k, d)
    n = Net(size)
    n.conv(ch(64), 3, 2, note="stem")
    n.conv(ch(128), 3, 2, note="stage 1")
    n.c2f(ch(128), dep(3), True)
    n.conv(ch(256), 3, 2, note="stage 2")
    b3 = n.c2f(ch(256), dep(6), True)
    n.conv(ch(512), 3, 2, note="stage 3")
    b4 = n.c2f(ch(512), dep(6), True)
    n.conv(ch(1024), 3, 2, note="stage 4")
    n.c2f(ch(1024), dep(3), True)
    b5 = n.sppf(ch(1024))
    up = n.upsample()
    n.route([up, b4], "neck")
    h4 = n.c2f(ch(512), dep(3), False)
    up = n.upsample()
    n.route([up, b3], "neck")
    p3 = n.c2f(ch(256), dep(3), False)
    cv = n.conv(ch(256), 3, 2, note="neck down")
    n.route([cv, h4], "neck")
    p4 = n.c2f(ch(512), dep(3), False)
    cv = n.conv(ch(512), 3, 2, note="neck down")
    n.route([cv, b5], "neck")
    p5 = n.c2f(ch(1024), dep(3), False)
    c2 = max(16, ch(256) // 4, 64)
    c3 = max(ch(256), min(classes, 100))   # ultralytics Detect: max(ch[0], min(nc, 100))
    c4 = max(ch(256) // 4, 32)
    proto = None
    if seg:
        npr = ch(256)
        n.route([p3], "proto branch")
        n.conv(npr, 3, 1, note="proto")
        n.upsample()
        n.conv(npr, 3, 1, note="proto")
        n.conv(32, 1, 1, note="proto")
        p = n.prev()
        proto = n.add(["[proto]", "truth_block=1"], p["c"], p["h"], p["w"], "proto")
    heads = []
    for lvl, f in enumerate((p3, p4, p5)):
        n.route([f], "head %d" % lvl)
        n.conv(c2, 3, 1, note="box")
        n.conv(c2, 3, 1, note="box")
        box = n.conv(4, 1, 1, bn=False, init_scale=0.1, note="box out")
        n.route([f], "head %d" % lvl)
        n.conv(c3, 3, 1, note="class")
        n.conv(c3, 3, 1, note="class")
        # the class prior of YOLOv8: about 5 objects per image, spread over the cells of this level and the classes
        prior = round(math.log(5.0 / classes / (n.size / (8 << lvl)) ** 2), 4)
        cls = n.conv(classes, 1, 1, bn=False, init_scale=0.1, init_bias=prior, note="class out")
        outs = [box, cls]
        if seg:
            n.route([f], "head %d" % lvl)
            n.conv(c4, 3, 1, note="mask")
            n.conv(c4, 3, 1, note="mask")
            outs.append(n.conv(32, 1, 1, bn=False, note="mask out"))
        n.route(outs, "head %d concat" % lvl)
        p = n.prev()
        lines = ["[detect]", "classes=%d" % classes, "max=%d" % max_rows, "truth_block=0"]
        lo, hi = WINDOWS[lvl]
        if lo is not None:
            lines.append("min_side=%d" % lo)
        if hi is not None:
            lines.append("max_side=%d" % hi)
        if seg:
            lines += ["mask=32", "proto=%d" % proto]
        heads.append(n.add(lines, p["c"], p["h"], p["w"], "detect %d" % lvl))
    n.heads = heads
    n.proto = proto
    n.seg = seg
    n.rows = max_rows
    return n


def net_section(name, o):
    sub = o["subdivisions"] if o["subdivisions"] is not None else NETS[name][4]
    lines = [
        "[net]",
        "batch=%d" % o["batch"],
        "subdivisions=%d" % sub,
        "width=%d" % o["width"],
        "height=%d" % o["width"],
        "channels=3",
        "adamw=1",
        "learning_rate=%s" % fmt(o["lr"]),
        "decay=0.01",
        "B1=0.9",
        "B2=0.999",
        "policy=cosine",
        "power=1",
        "burn_in=%d" % o["burn_in"],
        "min_lr=%s" % fmt(o["min_lr"]),
        "max_batches=%d" % o["max_batches"],
        "grad_norm_clip=%s" % fmt(o["clip"]),
        "ema=%s" % fmt(o["ema"]),
    ]
    return lines


def cfg_text(name, o):
    n = build(name, o["width"], o["classes"], o["max_rows"])
    out = ["# ayolo-%s: written by tools/gen_ayolo_cfg.py, do not edit (spec M2d2 D13 to D17). YOLOv8-shaped, DFL-free." % name]
    out += net_section(name, o)
    for layer in n.layers:
        out.append("")
        out += layer["text"]
    return "\n".join(out) + "\n", n


def manifest_line(name, n):
    convs = sum(1 for l in n.layers if l["conv"])
    params = sum(l["params"] for l in n.layers)
    macs = sum(l["macs"] for l in n.layers)
    heads = ",".join("%dx%dx%d" % (n.layers[i]["c"], n.layers[i]["h"], n.layers[i]["w"]) for i in n.heads)
    if n.proto is None:
        proto = "none"
    else:
        p = n.layers[n.proto]
        proto = "%dx%dx%d" % (p["c"], p["h"], p["w"])
    truths = 5 * n.rows + ((n.size // 4) ** 2 if n.proto is not None else 0)
    return "ayolo-%s layers=%d convs=%d params=%d macs=%d heads=%s proto=%s truths=%d" % (name, len(n.layers), convs, params, macs, heads, proto, truths)


def read_file(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def write_file(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def refuse(msg):
    sys.stderr.write("gen_ayolo_cfg: %s\n" % msg)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(prog="gen_ayolo_cfg.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write to this directory only (no manifest)")
    ap.add_argument("--check", action="store_true", help="compare the defaults with cfg/ and the manifest")
    ap.add_argument("--name", action="append", choices=ORDER, help="a net to write (repeatable), default all four")
    ap.add_argument("--width", type=int, help="net width and height, a multiple of 32 (default 640)")
    ap.add_argument("--classes", type=int, help="classes of the heads (default 80)")
    ap.add_argument("--max-rows", type=int, dest="max_rows", help="ground-truth rows per image (default 160)")
    ap.add_argument("--batch", type=int, help="[net] batch (default 64)")
    ap.add_argument("--subdivisions", type=int, help="[net] subdivisions (default: n 1, s 2, m 4, s-seg 2)")
    ap.add_argument("--max-batches", type=int, dest="max_batches", help="[net] max_batches (default 185000)")
    ap.add_argument("--burn-in", type=int, dest="burn_in", help="[net] burn_in (default 5000)")
    ap.add_argument("--lr", type=float, help="[net] learning_rate (default 0.001)")
    ap.add_argument("--min-lr", type=float, dest="min_lr", help="[net] min_lr (default 0.00001)")
    ap.add_argument("--ema", type=float, help="[net] ema (default 0.9999)")
    ap.add_argument("--clip", type=float, help="[net] grad_norm_clip (default 10)")
    a = ap.parse_args()
    keys = ["name", "width", "classes", "max_rows", "batch", "subdivisions", "max_batches", "burn_in", "lr", "min_lr", "ema", "clip"]
    overridden = any(getattr(a, k) is not None for k in keys)
    if a.check and (overridden or a.out):
        ap.error("--check takes no other option")
    if overridden and not a.out:
        ap.error("overrides need --out DIR")
    o = dict(DEFAULTS)
    o["subdivisions"] = None
    for k in keys[1:]:
        if getattr(a, k) is not None:
            o[k] = getattr(a, k)
    if o["width"] % 32 != 0 or o["width"] <= 0:
        refuse("width must be a multiple of 32")
    for k in ("classes", "max_rows", "batch", "max_batches"):
        if o[k] < 1:
            refuse("%s must be positive" % k.replace("_", "-"))
    if o["subdivisions"] is not None and (o["subdivisions"] < 1 or o["batch"] % o["subdivisions"] != 0):
        refuse("subdivisions must divide the batch")
    if o["burn_in"] < 0 or not (0 <= o["min_lr"] <= o["lr"]) or not (0 <= o["ema"] < 1) or o["clip"] < 0:
        refuse("burn-in, min-lr, lr, ema or clip out of range")
    names = a.name if a.name else ORDER
    # a repeated --name is written once
    names = [n for i, n in enumerate(names) if n not in names[:i]]
    texts = {}
    mans = {}
    for name in names:
        t, net = cfg_text(name, o)
        texts[name] = t.encode("ascii")
        mans[name] = manifest_line(name, net)
    if a.check:
        bad = []
        for name in names:
            rel = "cfg/ayolo-%s.cfg" % name
            have = read_file(os.path.join(ROOT, rel))
            if have is None:
                bad.append("%s is missing" % rel)
            elif have != texts[name]:
                bad.append("%s differs from the generator" % rel)
        rel = "tests/golden/ayolo_manifest.txt"
        want = ("\n".join(mans[n] for n in names) + "\n").encode("ascii")
        have = read_file(os.path.join(ROOT, rel))
        if have is None:
            bad.append("%s is missing" % rel)
        elif have != want:
            bad.append("%s differs from the generator" % rel)
        if bad:
            for b in bad:
                sys.stderr.write("gen_ayolo_cfg: %s\n" % b)
            return 1
        print("gen_ayolo_cfg: ok")
        return 0
    if a.out:
        if not os.path.isdir(a.out):
            refuse("%s is not a directory" % a.out)
        for name in names:
            write_file(os.path.join(a.out, "ayolo-%s.cfg" % name), texts[name])
        return 0
    for name in names:
        write_file(os.path.join(ROOT, "cfg", "ayolo-%s.cfg" % name), texts[name])
    write_file(os.path.join(ROOT, "tests", "golden", "ayolo_manifest.txt"), ("\n".join(mans[n] for n in names) + "\n").encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
