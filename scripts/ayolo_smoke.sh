#!/usr/bin/env bash
# The smoke run of M2d2 (spec D28, statement 31): ayolo-n and ayolo-s-seg overfit 64 val2017 images; the CPU build against the GPU build on
# ayolo-n at 128 x 128. gpu-238 only (never gpu-239), inside the container:
#
#   scripts/remote.sh gpu-238 2 bash -c "scripts/ayolo_smoke.sh backup/m2d2_scratch"
#
# <scratch> is prepared on the Mac and copied to the server:
#   img/*.jpg                     the first 64 names (sorted) of val2017
#   val.ayl                       coco/darknet_val/val.ayl
#   instances_val2017.tsv, instances_val2017_segm.tsv
#   cfg/ayolo-{n,s-seg}.cfg       tools/gen_ayolo_cfg.py --out ... --name n --name s-seg --batch 16 --subdivisions 1 --max-batches 600
#                                 --burn-in 50 --lr 0.001 --min-lr 0.00001 --ema 0.99
#   cpu/ayolo-n.cfg               tools/gen_ayolo_cfg.py --out ... --name n --width 128 --batch 2 --subdivisions 1 --burn-in 0
#
# One attempt is 600 steps from seed S; up to three attempts S = 1, 2, 3; a net PASSES when one attempt meets all its bounds. The bounds are
# fixed: the mean loss of the last two log rows <= 0.5 x the first row's; AP50 of the EMA weights on the 64 images >= 0.03 for ayolo-n (box),
# for ayolo-s-seg box AP50 >= 0.03 and mask AP50 >= 0.02. CPU against GPU (3 steps, 2 images, same seed): step 1 within 2e-3 (CUDNN=1) or
# 2e-2 (CUDNN=0) relative, step 2 within 2e-2 or 5e-2, step 3 reported; up to three seeds.
#
# Environment: CUDNN (1), NETS ("n s-seg", empty = none), SEEDS ("1 2 3"), CPU_CHECK (1).
set -u
cd "$(dirname "$0")/.." || exit 1
S=${1:?usage: scripts/ayolo_smoke.sh <scratch directory>}
S=$(cd "$S" && pwd) || exit 1
C=${CUDNN:-1}
NETS=${NETS-"n s-seg"}
SEEDS=${SEEDS:-"1 2 3"}
CPU_CHECK=${CPU_CHECK:-1}
RUN="$S/smoke_cudnn$C"
rm -rf "$RUN"
mkdir -p "$RUN" || exit 1
for f in val.ayl instances_val2017.tsv instances_val2017_segm.tsv cfg/ayolo-n.cfg cfg/ayolo-s-seg.cfg cpu/ayolo-n.cfg; do
    [ -s "$S/$f" ] || { echo "smoke: $S/$f is missing" >&2; exit 1; }
done
echo "== smoke, CUDNN=$C; GPU of this container =="
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv

make clean > /dev/null
make GPU=1 CUDNN="$C" -j16 > "$RUN/build.log" 2>&1 || { echo "smoke: the GPU build failed" >&2; tail -20 "$RUN/build.log" >&2; exit 1; }
cp darknet "$RUN/darknet"
make clean > /dev/null
BIN="$RUN/darknet"

ls "$S"/img/*.jpg | sort | head -n 64 > "$RUN/val64.list"
echo "images: $(wc -l < "$RUN/val64.list")"

# watches the device memory and whether the validation child (a `detector map` process) runs: lines "<seconds> <child 0|1> <MiB used>"
monitor_start() {
    (
        while :; do
            child=0
            if cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\0' ' ' | grep -q '[d]etector map '; then child=1; fi
            echo "$(date +%s.%N) $child $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)"
            sleep 0.2
        done > "$1"
    ) &
    MON=$!
}
monitor_stop() { kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null; }

ge() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a != "" && a + 0 >= b + 0) }'; }
le() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a != "" && a + 0 <= b + 0) }'; }
bound() { if "$1" "$2" "$3"; then echo "PASS bound $4: $2 $5 $3"; return 0; else echo "FAIL bound $4: '$2' not $5 $3"; return 1; fi; }

smoke_attempt() {   # net seed; returns 0 when every bound is met
    local net=$1 seed=$2 d="$RUN/$1_seed$2" iou gt ok=0 t0 t1 rc first last ratio ap ap50 secs box50="" best_batch trainmem peak before
    mkdir -p "$d/bk"
    if [ "$net" = s-seg ]; then iou=segm; gt="$S/instances_val2017_segm.tsv"; else iou=bbox; gt="$S/instances_val2017.tsv"; fi
    cat > "$d/train.data" <<EOF
classes = 80
train = $RUN/val64.list
valid = $RUN/val64.list
packed = $S/val.ayl
gt = $gt
names = $PWD/data/coco.names
backup = $d/bk
seed = $seed
mosaic = 0
scale = 0
translate = 0
flip_lr = 0
hsv_h = 0
hsv_s = 0
hsv_v = 0
threads = 8
log_every = 20
val_every = 600
valid_max = 64
iou_type = $iou
EOF
    echo "== ayolo-$net seed $seed (600 steps)"
    monitor_start "$d/mem.log"
    t0=$(date +%s)
    "$BIN" detector train "$d/train.data" "$S/cfg/ayolo-$net.cfg" -i 0 > "$d/train.out" 2> "$d/train.err"
    rc=$?
    t1=$(date +%s)
    monitor_stop
    grep -e '^batch 20/' -e '^batch 600/' -e '^val ' -e '^train:' "$d/train.out"
    if [ $rc != 0 ]; then
        echo "FAIL attempt $net seed $seed: train exited $rc"
        grep -v '^Saving' "$d/train.err" | tail -15
        return 1
    fi
    first=$(awk -F, 'NR == 2 { print $3 }' "$d/bk/ayolo-${net}_log.csv")
    last=$(tail -n 2 "$d/bk/ayolo-${net}_log.csv" | awk -F, '{ s += $3; n += 1 } END { if (n == 2) printf "%.5f", s / n }')
    ratio=$(awk -v a="$last" -v b="$first" 'BEGIN { if (b > 0) printf "%.4f", a / b }')
    ap=$(tail -n 1 "$d/bk/ayolo-${net}_val.csv" | awk -F, '{ print $3 }')
    ap50=$(tail -n 1 "$d/bk/ayolo-${net}_val.csv" | awk -F, '{ print $4 }')
    secs=$(tail -n 1 "$d/bk/ayolo-${net}_val.csv" | awk -F, '{ print $5 }')
    best_batch=$(tail -n 1 "$d/bk/ayolo-${net}_val.csv" | awk -F, '{ print $1 }')
    trainmem=$(tail -n 1 "$d/bk/ayolo-${net}_log.csv" | awk -F, '{ print $11 }')
    peak=$(awk '$2 == 1 && $3 + 0 > m { m = $3 + 0 } END { print m + 0 }' "$d/mem.log")
    before=$(awk '$2 == 1 { exit } { v = $3 } END { print v + 0 }' "$d/mem.log")
    echo "numbers $net seed $seed: first_loss $first last2_loss $last ratio $ratio AP($iou) $ap AP50($iou) $ap50 validation batch $best_batch secs $secs train_wall_s $((t1 - t0))"
    echo "memory $net seed $seed: training (log, device-wide) $trainmem MiB; just before the validation child $before MiB; peak while it ran $peak MiB"
    if [ "$net" = s-seg ]; then
        cat > "$d/map_bbox.data" <<EOF
classes = 80
names = $PWD/data/coco.names
valid = $d/bk/ayolo-${net}_val.list
gt = $d/bk/ayolo-${net}_val.tsv
results = $d/bk
iou_type = bbox
EOF
        if "$BIN" detector map "$d/map_bbox.data" "$d/bk/ayolo-${net}_val.cfg" "$d/bk/ayolo-${net}_best.weights" -i 0 > "$d/map_bbox.out" 2> "$d/map_bbox.err"; then
            box50=$(sed -n 2p "$d/map_bbox.out" | awk -F'= *' '{ print $NF }')
            echo "numbers $net seed $seed: box AP $(sed -n 1p "$d/map_bbox.out" | awk -F'= *' '{ print $NF }') box AP50 $box50"
        else
            echo "the box map run failed"
            tail -5 "$d/map_bbox.err"
        fi
    fi
    bound le "$ratio" 0.5 "$net seed $seed loss ratio" "<=" || ok=1
    if [ "$net" = s-seg ]; then
        bound ge "$box50" 0.03 "$net seed $seed box AP50" ">=" || ok=1
        bound ge "$ap50" 0.02 "$net seed $seed mask AP50" ">=" || ok=1
    else
        bound ge "$ap50" 0.03 "$net seed $seed box AP50" ">=" || ok=1
    fi
    return $ok
}

summary=""
for net in $NETS; do
    result="FAIL"
    for seed in $SEEDS; do
        if smoke_attempt "$net" "$seed"; then
            result="PASS (seed $seed)"
            break
        fi
    done
    summary="$summary
smoke ayolo-$net CUDNN=$C: $result"
done

if [ "$CPU_CHECK" = 1 ]; then
    echo "== CPU build against GPU build (CUDNN=$C): ayolo-n 128x128, batch 2, 3 steps, 2 images"
    tree="$RUN/cpu_tree"
    mkdir -p "$tree"
    cp -r Makefile src include examples "$tree/"
    if make -C "$tree" GPU=0 -j16 > "$RUN/build_cpu.log" 2>&1; then
        head -n 2 "$RUN/val64.list" > "$RUN/val2.list"
        if [ "$C" = 1 ]; then t1=2e-3; t2=2e-2; else t1=2e-2; t2=5e-2; fi
        result="FAIL"
        for seed in $SEEDS; do
            for b in cpu gpu; do
                d="$RUN/cmp_${b}_seed$seed"
                mkdir -p "$d/bk"
                cat > "$d/train.data" <<EOF
classes = 80
train = $RUN/val2.list
packed = $S/val.ayl
backup = $d/bk
seed = $seed
mosaic = 0
scale = 0
translate = 0
flip_lr = 0
hsv_h = 0
hsv_s = 0
hsv_v = 0
threads = 2
log_every = 1
EOF
                if [ $b = cpu ]; then
                    "$tree/darknet" detector train "$d/train.data" "$S/cpu/ayolo-n.cfg" -steps 3 -nogpu > "$d/train.out" 2> "$d/train.err" || { echo "the $b run failed"; tail -5 "$d/train.err"; }
                else
                    "$BIN" detector train "$d/train.data" "$S/cpu/ayolo-n.cfg" -steps 3 -i 0 > "$d/train.out" 2> "$d/train.err" || { echo "the $b run failed"; tail -5 "$d/train.err"; }
                fi
            done
            ok=0
            for step in 1 2 3; do
                c=$(awk -F, -v s="$step" '$1 == s { print $3 }' "$RUN/cmp_cpu_seed$seed/bk/ayolo-n_log.csv")
                g=$(awk -F, -v s="$step" '$1 == s { print $3 }' "$RUN/cmp_gpu_seed$seed/bk/ayolo-n_log.csv")
                rel=$(awk -v a="$g" -v b="$c" 'BEGIN { if (a != "" && b != "" && b + 0 != 0) { d = (a - b) / b; if (d < 0) d = -d; printf "%.3e", d } }')
                echo "cpu-gpu seed $seed step $step: loss CPU $c GPU $g relative difference $rel"
                if [ $step = 1 ]; then bound le "$rel" $t1 "cpu-gpu seed $seed step 1" "<=" || ok=1; fi
                if [ $step = 2 ]; then bound le "$rel" $t2 "cpu-gpu seed $seed step 2" "<=" || ok=1; fi
            done
            if [ $ok = 0 ]; then
                result="PASS (seed $seed)"
                break
            fi
        done
        summary="$summary
smoke cpu-gpu CUDNN=$C: $result"
    else
        echo "the CPU build failed"
        tail -10 "$RUN/build_cpu.log"
        summary="$summary
smoke cpu-gpu CUDNN=$C: FAIL (build)"
    fi
fi
echo "== summary =="
echo "$summary"
