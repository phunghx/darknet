#!/usr/bin/env bash
# Sync this repo to a GPU server and run one command in a pinned-GPU container.
#
#   scripts/remote.sh <gpu-238|gpu-239|gpu-240> <gpu-index 0-3> <command...>
#
# Environment:
#   REMOTE_DRY_RUN=1          print the mkdir, rsync and container commands (prefix "DRY: "), run none
#   REMOTE_GPU_MODE=runtime   use --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=<gpu> instead of --gpus
#   REMOTE_DATA=1             also mount $HOME/yolo-data of the server, read only, at /yolo-data
#   REMOTE_IMAGE=<image>      run this image instead of the host's default (gpu-238, gpu-239: opencv-cuda:1.0; gpu-240: action-cuda:1.0,
#                             an image of that server with gcc 9.4, CUDA 11.8 and cuDNN 8.7, the same toolchain as opencv-cuda:1.0)
#
# The command is quoted word by word and runs without a shell wrapper; for shell
# syntax pass it as: bash -c '...'
set -euo pipefail

IMAGE="opencv-cuda:1.0"   # per host below; REMOTE_IMAGE overrides it
REMOTE_DIR="Research/YOLO"
WORK_DIR="/work/yolo"

usage() {
    echo "usage: $0 <gpu-238|gpu-239|gpu-240> <gpu-index 0-3> <command...>" >&2
    echo "  env: REMOTE_DRY_RUN=1 prints the commands, REMOTE_GPU_MODE=runtime swaps --gpus for --runtime=nvidia, REMOTE_IMAGE=<image>" >&2
    exit 2
}

[ "$#" -ge 3 ] || usage
HOST="$1"
GPU="$2"
shift 2
case "$HOST" in
    gpu-238|gpu-239) ;;
    gpu-240) IMAGE="action-cuda:1.0" ;;   # this server has no opencv-cuda:1.0; same CUDA 11.8 / cuDNN 8.7 / gcc 9.4
    *) usage ;;
esac
IMAGE="${REMOTE_IMAGE:-$IMAGE}"
case "$GPU" in
    [0-3]) ;;
    *) usage ;;
esac
[ -n "$1" ] || usage

GPU_MODE="${REMOTE_GPU_MODE:-gpus}"
case "$GPU_MODE" in
    gpus)    GPU_ARGS="--gpus \"device=$GPU\"" ;;
    runtime) GPU_ARGS="--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=$GPU" ;;
    *) echo "$0: REMOTE_GPU_MODE must be gpus or runtime" >&2; usage ;;
esac

# The repo root comes from this script's path, not from the current directory.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

NAME="phunghx2_yolo_${HOST}_${GPU}_$(date -u +%Y%m%dT%H%M%SZ)_$$"

EXCLUDES=(.git .planmcp .claude obj/ backup/ results/ data/cifar/ '*.o' '*.a' '*.so' '*.dSYM' darknet '*.weights' .DS_Store)
RSYNC_ARGS=(-az --delete)
for pat in "${EXCLUDES[@]}"; do
    RSYNC_ARGS+=("--exclude=$pat")
done

# Quote each word of the command so the remote shell hands the words on unchanged.
ARGV_Q=""
for word in "$@"; do
    ARGV_Q+=" $(printf '%q' "$word")"
done

# $(id -u), $(id -g) and $HOME stay unexpanded here and expand on the server.
# shellcheck disable=SC2016
RUN_TAIL='--entrypoint "" -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME/Research/YOLO:/work/yolo" -w /work/yolo'
# REMOTE_DATA=1 also mounts the datasets of the server, $HOME/yolo-data, read only at /yolo-data
if [ "${REMOTE_DATA:-}" = "1" ]; then
    # shellcheck disable=SC2016
    RUN_TAIL+=' -v "$HOME/yolo-data:/yolo-data:ro"'
fi
RUN_CMD="docker run --rm --name $NAME $GPU_ARGS $RUN_TAIL $IMAGE$ARGV_Q"

if [ "${REMOTE_DRY_RUN:-}" = "1" ]; then
    echo "DRY: ssh $HOST mkdir -p $REMOTE_DIR"
    printf 'DRY: rsync'
    printf ' %q' "${RSYNC_ARGS[@]}" "$ROOT/" "$HOST:$REMOTE_DIR/"
    printf '\n'
    echo "DRY: ssh $HOST $RUN_CMD"
    exit 0
fi

ssh "$HOST" mkdir -p "$REMOTE_DIR"
rsync "${RSYNC_ARGS[@]}" "$ROOT/" "$HOST:$REMOTE_DIR/"

# On INT or TERM stop this script's own container, and no other.
SSH_PID=""
on_signal() {
    code="$1"
    trap '' INT TERM
    if [ -n "$SSH_PID" ]; then
        kill "$SSH_PID" 2>/dev/null || true
    fi
    ssh -o ConnectTimeout=10 "$HOST" docker kill "$NAME" >/dev/null 2>&1 || true
    exit "$code"
}
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

# Run in the background and wait, so a signal is handled at once and not after ssh ends.
ssh "$HOST" "$RUN_CMD" &
SSH_PID=$!
status=0
wait "$SSH_PID" || status=$?
exit "$status"
