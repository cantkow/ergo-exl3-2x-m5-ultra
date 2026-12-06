#!/usr/bin/env bash
set -euo pipefail
WORK="/mnt/nvme8tb/ergo-quant/run-5bpw"
CACHE="$WORK/shard_cache"
STAGE="$CACHE/.curl_stage"
OUT="$WORK/out"
mkdir -p "$STAGE"

for n in $(seq 65 65); do
  shard=$(printf "model-%05d-of-00065.safetensors" "$n")
  if [ -s "$OUT/$shard" ] || [ -s "$CACHE/$shard" ]; then
    echo "[$(date -u +%H:%M:%S)] SKIP $shard (already present)"
    continue
  fi
  # Skip if quantizer's internal HF prefetcher already holds a fresh lock on this shard
  lockf="$CACHE/.cache/huggingface/download/${shard}.lock"
  if [ -f "$lockf" ] && [ $(( $(date +%s) - $(stat -c %Y "$lockf") )) -lt 900 ]; then
    echo "[$(date -u +%H:%M:%S)] SKIP $shard (quantizer already downloading)"
    continue
  fi
  url="https://huggingface.co/Amazon-FMR/Ergo-bf16/resolve/main/$shard"
  echo "[$(date -u +%H:%M:%S)] START $shard"
  t0=$(date +%s)
  while true; do
    if curl -L -f -sS -C - \
      --connect-timeout 15 --speed-limit 500000 --speed-time 30 \
      -H "Authorization: Bearer ${HF_TOKEN}" \
      -o "$STAGE/$shard" "$url"; then
      break
    fi
    echo "[$(date -u +%H:%M:%S)] RETRY $shard (resuming from $(stat -c %s "$STAGE/$shard" 2>/dev/null || echo 0) bytes)"
    sleep 2
  done
  mv -f "$STAGE/$shard" "$CACHE/$shard"
  dt=$(( $(date +%s) - t0 ))
  sz=$(stat -c "%s" "$CACHE/$shard")
  echo "[$(date -u +%H:%M:%S)] DONE  $shard ($((sz/1048576)) MiB in ${dt}s)"
done
echo "[$(date -u +%H:%M:%S)] ALL REMAINING SHARDS PREFETCHED"
