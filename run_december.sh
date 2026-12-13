#!/usr/bin/env bash
# Extract features and run both probes for the 13 December models.
# Run from the repo root, inside the probing-norms env, after add_december_models.py.
# Safe to re-run: models whose features already exist are not extracted again.
# One model failing does not stop the others; its log is in logs/<model>.log.

set -u
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p logs output/features-image output/features-text
RESULTS=logs/december_results.txt

python -c "import transformers as t; assert t.__version__.startswith('4.'), t.__version__" \
  || { echo "Wrong environment: run 'conda activate probing-norms' first"; exit 1; }
grep -q '"clap-text"' probing_norms/extract_features_text.py \
  || { echo "Run 'python add_december_models.py' first"; exit 1; }

# Quick ones first, so a problem shows up early.
IMAGE=(dino-v2-small dino-v2-base aimv2-large convnext-large-in22k siglip2-so400m-224
       metaclip-h14 webssl-dino1b dino-v2-giant)
TEXT=(clap-text
      qwen2.5-0.5b-contextual-50c-layers-9-to-16-seq-last
      qwen2.5-1.5b-contextual-50c-layers-10-to-18-seq-last
      qwen2.5-3b-contextual-50c-layers-13-to-24-seq-last
      qwen2.5-7b-contextual-50c-layers-10-to-18-seq-last
      qwen2.5-3b-contextual-50-layers-13-to-24-seq-last)

probe_and_report() {  # $1 = feature type as predict.py knows it, $2 = log file
  local m=$1 log=$2
  python probing_norms/predict.py --feature-type "$m" --norms-type mcrae-x-things \
    --split-type repeated-k-fold --embeddings-level concept --classifier-type linear-probe >>"$log" 2>&1 &&
  python probing_norms/predict.py --feature-type "$m" --norms-type binder-dense \
    --split-type repeated-k-fold-simple --embeddings-level concept --classifier-type linear-regression >>"$log" 2>&1 &&
  python probing_norms/get_results.py "paper-table-main-acl-camera-ready:$m" 2>>"$log" | tail -1 | tee -a "$RESULTS"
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

for f in "${TEXT[@]}"; do
  log=logs/$f.log
  echo "$(date +%H:%M) text $f"
  if [ ! -f "output/features-text/things-$f-word.npz" ]; then
    python probing_norms/extract_features_text.py -d things -f "$f" -m word >"$log" 2>&1 \
      || { echo "  FAILED extraction, see $log"; continue; }
  fi
  probe_and_report "$f-word" "$log" || echo "  FAILED probing, see $log"
done

echo "$(date +%H:%M) all done. Results:"
cat "$RESULTS"
