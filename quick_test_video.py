"""Quick test for the video models (about 3 minutes, plus a first download of about 2.5 GB).

Run from the repo root after add_video_models.py:  python quick_test_video.py

For each model: loads it, runs 48 real THINGS images (spread over the dataset) through the same code
the full run uses, and prints the feature shape, whether all values are finite and distinct, the GPU
memory used, and how long the full run of 26,107 images will take.
"""
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from probing_norms.data import DATASETS
from probing_norms.extract_features_image import FEATURE_EXTRACTORS

N_FULL = 26107
for key in ["videomae-large-still", "vjepa2-large-still"]:
    fe = FEATURE_EXTRACTORS[key]()
    fe.eval().to("cuda")
    ds = DATASETS["things"](transform=fe.transform)
    idx = list(range(0, len(ds), len(ds) // 48))[:48]
    dl = DataLoader(Subset(ds, idx), batch_size=16, num_workers=3)
    torch.cuda.reset_peak_memory_stats()
    times, feats = [], []
    for batch in dl:
        t = time.time()
        with torch.no_grad():
            f = fe(batch["image"].to("cuda"))
            torch.cuda.synchronize()
        times.append(time.time() - t)
        feats.append(f.cpu().numpy())
    F = np.concatenate(feats)
    per_batch = np.mean(times[1:])  # the first batch includes warm-up
    print(f"{key}: features {F.shape} (want (48, {fe.feature_dim})), all finite: {np.isfinite(F).all()}, "
          f"distinct: {len(np.unique(F.round(4), axis=0))} of 48, largest |value| {np.abs(F).max():.1f}, "
          f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
          f"{per_batch:.2f} s per 16 images -> full run about {per_batch * N_FULL / 16 / 60:.0f} min")
    del fe
    torch.cuda.empty_cache()
