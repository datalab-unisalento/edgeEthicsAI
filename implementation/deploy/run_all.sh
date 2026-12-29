#!/usr/bin/env bash
# Copy the pilot to each edge device, run the paired evaluation there, and fetch results.
# Prerequisite: key-based SSH login for msaad on each host (ssh-copy-id), python3 with numpy.
# Usage:  bash deploy/run_all.sh [label ...]     (default: every label in hosts.tsv)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR='~/edge-ethics'
WANT=("$@")
while IFS=$'\t' read -r label host port _; do
  [[ -z "$label" || "$label" == \#* ]] && continue
  if [[ ${#WANT[@]} -gt 0 ]] && [[ ! " ${WANT[*]} " == *" $label "* ]]; then continue; fi
  echo "== $label ($host:$port)"
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 -p "$port" "msaad@$host" true 2>/dev/null; then
    echo "   SKIP: no key-based SSH login (run: ssh-copy-id -p $port msaad@$host)"; continue
  fi
  ssh -p "$port" "msaad@$host" "mkdir -p $REMOTE_DIR"
  rsync -a -e "ssh -p $port" --delete \
    "$HERE/edgeethics" "$HERE/scripts/run_device.py" "$HERE/models" "$HERE/data/cache/adult.npz" \
    "msaad@$host:$REMOTE_DIR/"
  mkdir -p "$HERE/results/$label"
  ssh -p "$port" "msaad@$host" "cd $REMOTE_DIR && mkdir -p scripts data/cache && \
    mv -f run_device.py scripts/ && mv -f adult.npz data/cache/ && \
    python3 -I scripts/run_device.py --label $label --out results/$label --models models --data data/cache/adult.npz"
  rsync -a -e "ssh -p $port" "msaad@$host:$REMOTE_DIR/results/$label/" "$HERE/results/$label/"
  echo "   fetched results/$label"
done < "$HERE/deploy/hosts.tsv"
