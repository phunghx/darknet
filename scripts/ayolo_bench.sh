#!/usr/bin/env bash
# darknet detector bench for ayolo-{n,s,m,s-seg} and the AYOLO loader (M2d2 spec D27, D28 and statement 30). gpu-238 only (never gpu-239),
# inside the container:
#
#   scripts/remote.sh gpu-238 2 bash -c "scripts/ayolo_bench.sh backup/m2d2_scratch"
#
# <scratch> holds img/*.jpg (a small val2017 subset, copied from the Mac) and val.ayl. The script builds GPU=1 CUDNN=1 and GPU=1 CUDNN=0
# binaries into <scratch>/bin, runs the benches on the first GPU of the container, and prints every bench line, then one table. A run that
# fails (out of memory) is retried with twice the subdivisions and the table says so. Nothing is saved or validated; no process is stopped.
#
# Environment: STEPS (timed steps, default 20), WARMUP (default 3), IMAGES (images in the list, default 64), SKIP_BUILD=1 (use the binaries
# of an earlier run).
set -u
cd "$(dirname "$0")/.." || exit 1
S=${1:?usage: scripts/ayolo_bench.sh <scratch directory>}
S=$(cd "$S" && pwd) || exit 1
STEPS=${STEPS:-20}
WARMUP=${WARMUP:-3}
IMAGES=${IMAGES:-64}
BIN="$S/bin"
OUT="$S/bench"
mkdir -p "$BIN" "$OUT" "$OUT/cfg" "$OUT/backup" || exit 1
[ -s "$S/val.ayl" ] || { echo "bench: $S/val.ayl is missing" >&2; exit 1; }

echo "== GPU of this container =="
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

if [ "${SKIP_BUILD:-0}" != 1 ]; then
    for c in 1 0; do
        make clean > /dev/null
        if ! make GPU=1 CUDNN=$c -j16 > "$OUT/build_cudnn$c.log" 2>&1; then
            echo "bench: the CUDNN=$c build failed" >&2
            tail -20 "$OUT/build_cudnn$c.log" >&2
            exit 1
        fi
        cp darknet "$BIN/darknet.cudnn$c"
    done
    make clean > /dev/null
fi

ls "$S"/img/*.jpg | sort | head -n "$IMAGES" > "$OUT/list.txt"
echo "list: $(wc -l < "$OUT/list.txt") images"
cat > "$OUT/bench.data" <<EOF
classes = 80
train = $OUT/list.txt
packed = $S/val.ayl
EOF

cfg_of() {   # net batch subdivisions -> a copy of the committed cfg with that batch
    local f="$OUT/cfg/ayolo-$1-b$2-s$3.cfg"
    sed -e "s/^batch=.*/batch=$2/" -e "s/^subdivisions=.*/subdivisions=$3/" "cfg/ayolo-$1.cfg" > "$f"
    echo "$f"
}

used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
field() { awk -v k="$1" -v i="$2" '$1 == "bench:" && $2 == k { print $i }' "$3"; }

TABLE="$OUT/table.tsv"
printf 'net\tbuild\ttf32\tbatch\tsubdiv\timages/s\tstep_s\twait_s\thost_loss_s\tother_s\tgpu_mem_mib\tused_before\thours_50\thours_100\n' > "$TABLE"

# run <net> <build> <tf32: default|off> <batch> <subdivisions> <steps>: one bench, retried with twice the subdivisions while it fails
run() {
    local net=$1 build=$2 tf=$3 batch=$4 sub=$5 steps=$6 cfg log before rc
    while :; do
        cfg=$(cfg_of "$net" "$batch" "$sub")
        log="$OUT/${net}_${build}_tf32${tf}_b${batch}_s${sub}.log"
        before=$(used_mib)
        echo "== $net $build tf32=$tf batch $batch subdivisions $sub (device memory used before: $before MiB)"
        if [ "$tf" = off ]; then
            NVIDIA_TF32_OVERRIDE=0 "$BIN/darknet.$build" detector bench "$OUT/bench.data" "$cfg" "$steps" -warmup "$WARMUP" -i 0 > "$log" 2> "$log.err"
        else
            "$BIN/darknet.$build" detector bench "$OUT/bench.data" "$cfg" "$steps" -warmup "$WARMUP" -i 0 > "$log" 2> "$log.err"
        fi
        rc=$?
        grep '^bench:' "$log"
        if [ $rc = 0 ] && grep -q '^bench: images_per_s' "$log"; then
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$net" "$build" "$tf" "$batch" "$sub" \
                "$(field images_per_s 3 "$log")" "$(field step_s 4 "$log")" "$(field wait_s 4 "$log")" "$(field host_loss_s 4 "$log")" "$(field other_s 4 "$log")" \
                "$(field gpu_mem_mib 3 "$log")" "$before" "$(field projected_hours 5 "$log")" "$(field projected_hours 8 "$log")" >> "$TABLE"
            return 0
        fi
        echo "FAILED (exit $rc): $(grep -i -m1 -e 'error' -e 'memory' "$log.err" "$log" | tail -1)"
        printf '%s\t%s\t%s\t%s\t%s\tfailed (exit %s)\t\t\t\t\t\t%s\t\t\n' "$net" "$build" "$tf" "$batch" "$sub" "$rc" "$before" >> "$TABLE"
        [ $((sub * 2)) -le "$batch" ] || return 1
        sub=$((sub * 2))
    done
}

# GPU memory per batch size, ayolo-n (one subdivision: the batch is on the device at once)
for b in 4 8 16 32 64; do run n cudnn1 default "$b" 1 5; done
# the four nets: the committed batch 64 and subdivisions, and batch 16
run n cudnn1 default 64 1 "$STEPS"
run s cudnn1 default 64 2 "$STEPS"
run m cudnn1 default 64 4 "$STEPS"
run s-seg cudnn1 default 64 2 "$STEPS"
for n in n s m s-seg; do run "$n" cudnn1 default 16 1 "$STEPS"; done
# TF32 (F7): CUDNN=0 runs im2col + cublasSgemm
run n cudnn0 default 16 1 "$STEPS"
run n cudnn0 off 16 1 "$STEPS"
run n cudnn1 off 16 1 "$STEPS"

echo "== loader alone (no GPU), ayolo-n shapes, batch 128, mosaic on"
cfg=$(cfg_of n 128 1)
"$BIN/darknet.cudnn1" detector bench "$OUT/bench.data" "$cfg" 12 -warmup 2 -loader 8,16,32,64,128 -nogpu > "$OUT/loader.log" 2> "$OUT/loader.log.err" || echo "FAILED: $(tail -3 "$OUT/loader.log.err")"
grep '^bench:' "$OUT/loader.log"
nproc

echo "== table =="
column -t -s "$(printf '\t')" "$TABLE" 2>/dev/null || cat "$TABLE"
