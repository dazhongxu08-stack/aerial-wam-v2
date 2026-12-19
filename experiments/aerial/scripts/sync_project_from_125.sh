#!/usr/bin/env bash
# Pull the aerial-wam-v2 project from 125 onto this Mac.
# One way only: code, configs, docs, and weight files.
# Skips files this Mac has edited. Does not delete local-only files.
# Does not pull eval videos, image dumps, or other non-weight artifact bulk.
set -euo pipefail

ROOT="/Users/xudazhong/Projects/aerial-wam-v2"
REMOTE_ROOT="/home/yao/aerial-wam-v2"
LOG="${HOME}/Library/Logs/sync-project-from-125.log"
LOCK="${HOME}/Library/Logs/sync-project-from-125.lockdir"
DRY="${DRY_RUN:-0}"

mkdir -p "$(dirname "$LOG")" "$ROOT"

if ! mkdir "$LOCK" 2>/dev/null; then
  OLD_PID="$(cat "$LOCK/pid" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "$(date '+%Y-%m-%d %H:%M:%S') skip: previous sync still running" >>"$LOG"
    exit 0
  fi
  echo "$(date '+%Y-%m-%d %H:%M:%S') stale lock removed" >>"$LOG"
  rm -rf "$LOCK"
  mkdir "$LOCK"
fi
echo $$ >"$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

exec >>"$LOG" 2>&1
echo "----- $(date '+%Y-%m-%d %H:%M:%S') -----"

if ssh -o BatchMode=yes -o ConnectTimeout=6 -o ConnectionAttempts=1 cursor-125 true >/dev/null 2>&1; then
  HOST="cursor-125"
else
  HOST="cursor-125-public"
fi
echo "host: $HOST"

DIRTY="$(mktemp)"
trap 'rm -f "$DIRTY"; rm -rf "$LOCK"' EXIT
git -C "$ROOT" status --porcelain -uall -z | python3 -c '
import sys
data = sys.stdin.buffer.read().split(b"\0")
i = 0
while i < len(data):
    rec = data[i]
    i += 1
    if not rec:
        continue
    if len(rec) >= 3 and rec[2:3] == b" ":
        status = rec[:2]
        path = rec[3:]
        paths = [path]
        if status[:1] in (b"R", b"C") and i < len(data):
            paths.append(data[i])
            i += 1
    else:
        paths = [rec]
    for path in paths:
        if not path or b"\n" in path:
            continue
        sys.stdout.buffer.write(b"/" + path + b"\n")
' >"$DIRTY"
echo "skip local edits: $(wc -l <"$DIRTY" | tr -d " ")"

RSYNC=(rsync -a -u --partial --human-readable --stats --timeout=180)
if [[ "$DRY" == "1" ]]; then
  RSYNC+=(--dry-run)
fi
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -o ConnectionAttempts=1)

echo "sync project files"
"${RSYNC[@]}" \
  --exclude-from="$DIRTY" \
  --exclude=".git/" \
  --exclude="__pycache__/" \
  --exclude="*.pyc" \
  --exclude=".pytest_cache/" \
  --exclude=".venv/" \
  --exclude="venv/" \
  --exclude="tmp_sync/" \
  --exclude="tmp_sync_ablation/" \
  --exclude="tmp_doc_sync/" \
  --exclude="experiments/aerial/rl/artifacts/" \
  --exclude="artifacts/" \
  -e "${SSH[*]}" \
  "${HOST}:${REMOTE_ROOT}/" "${ROOT}/"

pull_weights() {
  local rel="$1"
  echo "sync weights: $rel"
  mkdir -p "${ROOT}/${rel}"
  "${RSYNC[@]}" \
    --prune-empty-dirs \
    --include="*/" \
    --include="*.pt" \
    --include="*.pth" \
    --include="*.ckpt" \
    --include="*.safetensors" \
    --include="*.onnx" \
    --exclude="*" \
    -e "${SSH[*]}" \
    "${HOST}:${REMOTE_ROOT}/${rel}/" "${ROOT}/${rel}/"
}

pull_weights "experiments/aerial/rl/artifacts"
pull_weights "artifacts"

echo "done $(date '+%Y-%m-%d %H:%M:%S')"
