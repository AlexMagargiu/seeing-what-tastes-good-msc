#!/usr/bin/env bash
# Re-run the five Qwen models with a start token, then check that the huge dimensions are gone.
# Run from the repo root, inside the probing-norms env, after add_qwen_start_token.py,
# and only once run_december.sh has finished (both use the GPU).

set -u
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p logs
RESULTS=logs/qwen_start_results.txt

grep -q -- "-start-layers-" probing_norms/extract_features_text.py \
  || { echo "Run 'python add_qwen_start_token.py' first"; exit 1; }

# 0.5B first: in about 15 minutes it shows whether the start token removes the huge dimensions.
# 7B second: it is the model whose score dropped.
TEXT=(qwen2.5-0.5b-contextual-50c-start-layers-9-to-16-seq-last
      qwen2.5-7b-contextual-50c-start-layers-10-to-18-seq-last
      qwen2.5-1.5b-contextual-50c-start-layers-10-to-18-seq-last
      qwen2.5-3b-contextual-50c-start-layers-13-to-24-seq-last
      qwen2.5-3b-contextual-50-start-layers-13-to-24-seq-last)

check_dims() {  # share of the variance held by the 3 largest dimensions (Gemma: 3%, Qwen without start token: 77-97%)
  python - "$1" <<'EOF'
import sys, numpy as np
X = np.load(f"output/features-text/things-{sys.argv[1]}.npz")["X"].astype(float)
sd = X.std(0); top = np.argsort(-sd)[:3]
print(f"  top-3 dims hold {(sd[top]**2).sum() / (sd**2).sum():.0%} of the variance, largest |value| {np.abs(X).max():.0f}")
EOF
}

for f in "${TEXT[@]}"; do
  log=logs/$f.log
  echo "$(date +%H:%M) text $f"
  if [ ! -f "output/features-text/things-$f-word.npz" ]; then
    python probing_norms/extract_features_text.py -d things -f "$f" -m word >"$log" 2>&1 \
      || { echo "  FAILED extraction, see $log"; continue; }
  fi
  check_dims "$f-word" | tee -a "$RESULTS"
  m=$f-word
  { python probing_norms/predict.py --feature-type "$m" --norms-type mcrae-x-things \
      --split-type repeated-k-fold --embeddings-level concept --classifier-type linear-probe >>"$log" 2>&1 &&
    python probing_norms/predict.py --feature-type "$m" --norms-type binder-dense \
      --split-type repeated-k-fold-simple --embeddings-level concept --classifier-type linear-regression >>"$log" 2>&1 &&
    python probing_norms/get_results.py "paper-table-main-acl-camera-ready:$m" 2>>"$log" | tail -1 | tee -a "$RESULTS"; } \
    || echo "  FAILED probing, see $log"
done

echo "$(date +%H:%M) all done. Results:"
cat "$RESULTS"
