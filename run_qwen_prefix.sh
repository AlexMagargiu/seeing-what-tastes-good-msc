#!/usr/bin/env bash
# Re-run the five Qwen models with the fixed prefix "Here is a sentence:" and check that the huge
# dimensions are gone. Run from the repo root, inside the probing-norms env, after add_qwen_prefix.py.
# Stops by itself if a model still has huge dimensions, so a problem costs one model, not all five.

set -u
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p logs
RESULTS=logs/qwen_prefix_results.txt
# Only one copy may run: two copies fill the GPU and write the same result files at the same time.
exec 9>logs/.qwen_prefix.lock
flock -n 9 || { echo "Another copy of run_qwen_prefix.sh is already running. Not starting."; exit 1; }

grep -q -- "-prefix-layers-" probing_norms/extract_features_text.py \
  || { echo "Run 'python add_qwen_prefix.py' first"; exit 1; }

# 3B first: it is the model the start token did not fix. The 3B check on normal sentences is last
# and optional: if time is short, stop the run after 0.5B (kill the job) and nothing promised is missing.
TEXT=(qwen2.5-3b-contextual-50c-prefix-layers-13-to-24-seq-last
      qwen2.5-7b-contextual-50c-prefix-layers-10-to-18-seq-last
      qwen2.5-1.5b-contextual-50c-prefix-layers-10-to-18-seq-last
      qwen2.5-0.5b-contextual-50c-prefix-layers-9-to-16-seq-last
      qwen2.5-3b-contextual-50-prefix-layers-13-to-24-seq-last)

check_dims() {  # share of the variance in the 3 largest dimensions (Gemma: 3%). Fails above 15%.
  python - "$1" <<'EOF'
import sys, numpy as np
X = np.load(f"output/features-text/things-{sys.argv[1]}.npz")["X"].astype(float)
sd = X.std(0); top = np.argsort(-sd)[:3]
share = (sd[top]**2).sum() / (sd**2).sum()
print(f"  top-3 dims hold {share:.0%} of the variance, largest |value| {np.abs(X).max():.0f}")
sys.exit(1 if share > 0.15 else 0)
EOF
}

for f in "${TEXT[@]}"; do
  log=logs/$f.log
  echo "$(date +%H:%M) text $f"
  if [ ! -f "output/features-text/things-$f-word.npz" ]; then
    python probing_norms/extract_features_text.py -d things -f "$f" -m word >"$log" 2>&1 \
      || { echo "  FAILED extraction, see $log"; continue; }
  fi
  if ! (set -o pipefail; check_dims "$f-word" | tee -a "$RESULTS"); then
    echo "  STOPPED: $f still has huge dimensions. Send this log." | tee -a "$RESULTS"; exit 1
  fi
  m=$f-word
  { python probing_norms/predict.py --feature-type "$m" --norms-type mcrae-x-things \
      --split-type repeated-k-fold --embeddings-level concept --classifier-type linear-probe >>"$log" 2>&1 &&
    python probing_norms/predict.py --feature-type "$m" --norms-type binder-dense \
      --split-type repeated-k-fold-simple --embeddings-level concept --classifier-type linear-regression >>"$log" 2>&1 &&
    (set -o pipefail; python probing_norms/get_results.py "paper-table-main-acl-camera-ready:$m" 2>>"$log" | tail -1 | tee -a "$RESULTS"); } \
    || echo "  FAILED probing, see $log"
done

echo "$(date +%H:%M) all done. Results:"
cat "$RESULTS"
