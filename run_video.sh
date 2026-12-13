#!/usr/bin/env bash
# Extract features and run both probes for the two video models (each THINGS image as a still clip).
# Run from the repo root, in the probing-norms env, after add_video_models.py and a passed quick_test_video.py.
# Safe to re-run: models whose features exist are not extracted again. Only one copy can run at a time.

set -u
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p logs output/features-image
RESULTS=logs/video_results.txt
exec 9>logs/.run_video.lock
flock -n 9 || { echo "Another copy of run_video.sh is already running. Not starting."; exit 1; }

grep -q '"vjepa2-large-still"' probing_norms/extract_features_image.py \
  || { echo "Run 'python add_video_models.py' first"; exit 1; }

IMAGE=(videomae-large-still vjepa2-large-still)

probe_and_report() {  # $1 = feature type as predict.py knows it, $2 = log file
  local m=$1 log=$2
  python probing_norms/predict.py --feature-type "$m" --norms-type mcrae-x-things \
    --split-type repeated-k-fold --embeddings-level concept --classifier-type linear-probe >>"$log" 2>&1 &&
  python probing_norms/predict.py --feature-type "$m" --norms-type binder-dense \
    --split-type repeated-k-fold-simple --embeddings-level concept --classifier-type linear-regression >>"$log" 2>&1 &&
  (set -o pipefail; python probing_norms/get_results.py "paper-table-main-acl-camera-ready:$m" 2>>"$log" | tail -1 | tee -a "$RESULTS")
}

for f in "${IMAGE[@]}"; do
  log=logs/$f.log
  echo "$(date +%H:%M) image $f"
  if [ ! -f "output/features-image/things-$f.npz" ]; then
    python probing_norms/extract_features_image.py -d things -f "$f" >"$log" 2>&1 \
      || { echo "  FAILED extraction, see $log"; continue; }
  fi
  probe_and_report "$f" "$log" || echo "  FAILED probing, see $log"
done

echo "$(date +%H:%M) all done. Results:"
cat "$RESULTS"
