#!/usr/bin/env bash
# Run the CivilComments pilot on one edge device and fetch the results.
# Prerequisite: the device has python3 with numpy and onnxruntime (the Adult
# ORT runs already ran there), and ~2.5 GB of free disk for the models.
# Usage:  bash hf/deploy_hf.sh [user@host] [device-label]
# The ssh/scp calls prompt for the password in this terminal; nothing is stored.
set -euo pipefail
HOST=${1:-msaad@10.0.13.248}
LABEL=${2:-jetson-agx-orin}
REMOTE_DIR='~/edge-ethics'
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # implementation/
PACK=/tmp/hf_pilot_${LABEL}.tgz

echo "== packing models, data and runner (~1.8 GB; the pruned graphs compress well)"
tar czf "$PACK" -C "$HERE" \
  hf/models/ref.onnx hf/models/prune50.onnx hf/models/prune80.onnx \
  hf/models/ref_int8.onnx hf/models/prune80_int8.onnx hf/models/distilbert.onnx \
  hf/models/manifest.json hf/models/export_check.json \
  hf/data/civilcomments.npz hf/run_device_hf.py \
  edgeethics/__init__.py edgeethics/metrics.py edgeethics/model.py

echo "== copying to $HOST"
scp "$PACK" "$HOST:/tmp/"
rm -f "$PACK"

echo "== unpacking and starting the run on $HOST (logged to /tmp/hf_${LABEL}.log)"
ssh "$HOST" "mkdir -p $REMOTE_DIR/results/hf-$LABEL && tar xzf /tmp/hf_pilot_${LABEL}.tgz -C $REMOTE_DIR && \
  cd $REMOTE_DIR && rm -f results/hf-$LABEL/confirm.npz && \
  nohup python3 hf/run_device_hf.py --label $LABEL --out results/hf-$LABEL --record-hostname \
    > /tmp/hf_${LABEL}.log 2>&1 & echo started"

echo "== waiting for the run to finish (polls every 60 s; ~1-2 h on an Orin CPU)"
while ! ssh "$HOST" "test -f $REMOTE_DIR/results/hf-$LABEL/confirm.npz"; do sleep 60; done
ssh "$HOST" "tail -12 /tmp/hf_${LABEL}.log"

echo "== fetching results"
mkdir -p "$HERE/results/hf-$LABEL"
rsync -a -e ssh "$HOST:$REMOTE_DIR/results/hf-$LABEL/" "$HERE/results/hf-$LABEL/"
echo "fetched results/hf-$LABEL"
