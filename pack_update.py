"""Pack only the 13 December additions (video and audio) into one zip, for the team group.

The group already has team_share_results.zip and team_share_vectors.zip (26 models, no video or audio).
This makes team_share_update_13dec.zip with only the new files, plus the three similarity tables,
which were recomputed with the video models added and replace the old ones.

Run from the repo root, in the probing-norms environment (CPU only, about a minute):
    python pack_update.py
"""
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from pack_for_team import concept_names, scores

OUT = Path("team_share_update")
ZIP = "team_share_update_13dec.zip"

VIDEO = [("VideoMAE-L (still clips)", "videomae-large-still"),
         ("V-JEPA 2-L (still clips)", "vjepa2-large-still")]
AUDIO = ["clap-audio", "ast-audioset"]
REPLACES = ["similarity_long.csv", "similarity_vice.csv", "convergence.csv"]
NEW_TABLES = ["video_by_type.csv", "audio_similarity.csv"]
SCRIPTS = ["add_video_models.py", "quick_test_video.py", "run_video.sh", "video_by_type.py", "similarity_all.py",
           "get_audio_data.sh", "prepare_audio.py", "embed_audio.py", "audio_similarity.py",
           "fsd50k_esc50_classes.csv", "bbc_clips.csv", "pack_update.py"]

README = """Update of 13 December: video and audio models (made with pack_update.py)

Add these to what is already in the group (team_share_results.zip and team_share_vectors.zip).

REPLACE the old copies of these three files (recomputed with the 2 video models added, 24 models now):
  similarity_long.csv   RSA, linear CKA and mutual 10-NN for every pair of concept spaces
  similarity_vice.csv   every model against human similarity (VICE), with its probe score
  convergence.csv       per model: probe score, mean RSA with the other models, RSA with VICE
  The convergence numbers changed. Probe score against agreement, Spearman, without the two outliers
  (ViT-MAE, CLAP text): 0.22 with the other models and 0.21 with VICE (before: 0.03 and -0.03).
  With all 24 models: 0.39 and 0.39. At most a weak link, and it depends on which weak models are in.
REPLACE our_changes_to_authors_code.patch (now also has the video model class).

NEW
results_video_models.csv
  The 2 video models, same columns as results_all_models.csv (section "video"). Add them to that table.
  VideoMAE-L 31.7 / 1.05, V-JEPA 2-L 35.7 / 1.17 (F1 selectivity / Binder RMSE).
video_by_type.csv
  Each video model against a similarly trained image model (VideoMAE vs ViT-MAE, V-JEPA 2 vs DINOv2-L),
  per attribute type, and whether video gains more on the 14 motion attributes (Mann-Whitney p).
  Result: no motion gain. VideoMAE: -5.5 on motion vs -3.5 on the rest (p = 0.97).
  V-JEPA 2: -8.0 vs -8.7 (p = 0.36).
audio_similarity.csv
  The 2 audio spaces against every other space, on the 176 concepts with recordings, with a random
  control and a clip-source control (one-hot of each concept's main source: FSD50K / ESC-50 / BBC).
  CLAP audio matches the source control most (RSA 0.58), more than its own text side (0.31): it mostly
  groups concepts by recording collection. AST is much less affected (0.20) and matches MetaCLIP (0.41)
  and human similarity (VICE, 0.41) most.
audio_clip_list.csv
  Which clip was used for which concept (source and clip id). The audio itself is not shared: BBC Sound
  Effects clips are under the RemArc licence, research use only.
scripts/   the scripts for the video and audio runs.

vectors/
  videomae-large-still.npz, vjepa2-large-still.npz
    X (1,854 concepts x dimensions, float32) and concepts (names, same order as X), like the other models.
  clap-audio.npz, ast-audioset.npz
    The same format, but only the 176 concepts with recordings.
  clips-clap-audio.npz, clips-ast-audioset.npz
    One vector per clip (2,342 clips) with its concept, source and clip id. Because of the source effect
    above, compare audio within one source (e.g. FSD50K's 77 concepts) using these files.

How the models were read
  Video (VideoMAE-L, V-JEPA 2-L): each THINGS image repeated as all 16 frames of a clip, each model's own
  resize and crop, mean of the last-layer tokens (V-JEPA 2: encoder only). So these are still clips, not
  real video.
  Audio (CLAP audio encoder; AST trained on AudioSet labels): up to 20 clips per concept for the 176
  THINGS concepts with recordings (FSD50K and ESC-50 classes matched by hand; BBC Sound Effects where the
  concept is the subject of the clip's caption, 2-30 s clips, 7 wrong-sense matches removed). First 10 s
  of each clip, mono; a concept's vector is the mean over its clips.

For the report
  Audio covers 176 concepts, not the 334 in Progress Report 2.
  Numbers on 176 concepts can't be compared directly with the main tables on 1,854.
  With only 176 concepts, linear CKA is inflated (random vectors reach about 0.7), so use RSA and
  nearest neighbours for audio.
"""


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "scripts").mkdir(parents=True)
    (OUT / "vectors").mkdir()
    problems = []

    rows = []
    for label, ft in VIDEO:
        f1, rmse = scores(ft)
        rows.append({"section": "video", "model": label, "group": "video", "input": "image",
                     "F1 selectivity": round(f1, 1), "Binder RMSE": round(rmse, 2),
                     "F1 selectivity (paper)": None, "Binder RMSE (paper)": None, "feature type": ft})
        print(f"  {label:30s} {f1:5.1f}  {rmse:.2f}")
    pd.DataFrame(rows).to_csv(OUT / "results_video_models.csv", index=False)

    for f in REPLACES + NEW_TABLES:
        if Path(f).exists():
            shutil.copy(f, OUT / f)
        else:
            problems.append(f)
    for f in SCRIPTS:
        if Path(f).exists():
            shutil.copy(f, OUT / "scripts" / f)
    diff = subprocess.run(["git", "diff"], capture_output=True, text=True, check=True).stdout
    (OUT / "our_changes_to_authors_code.patch").write_text(diff)
    pd.read_csv("data/audio/manifest.csv").drop(columns="path").to_csv(OUT / "audio_clip_list.csv", index=False)
    (OUT / "README_UPDATE.txt").write_text(README)

    names = concept_names()
    for _, ft in VIDEO:
        d = np.load(f"output/features-image/things-{ft}.npz")
        X, y = d["X"], d["y"].astype(int)
        labels = np.unique(y)
        C = np.stack([X[y == l].mean(0) for l in labels]).astype(np.float32)
        np.savez_compressed(OUT / "vectors" / f"{ft}.npz", X=C, concepts=np.array([names[l] for l in labels]))
        if len(labels) != 1854:
            problems.append(f"{ft}: {len(labels)} concepts, expected 1854")
    for key in AUDIO:
        d = np.load(f"output/features-audio/things-{key}.npz")
        np.savez_compressed(OUT / "vectors" / f"{key}.npz", X=d["X"].astype(np.float32), concepts=d["concepts"])
        c = np.load(f"output/features-audio/clips-{key}.npz")
        np.savez_compressed(OUT / "vectors" / f"clips-{key}.npz", X=c["X"].astype(np.float32),
                            concept=c["concept"], source=c["source"], clip=c["clip"])

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            z.write(p, p.relative_to(OUT))
    with zipfile.ZipFile(ZIP) as z:
        for i in z.infolist():
            if not i.is_dir():
                print(f"  {i.filename:45s} {i.file_size / 1e6:7.2f} MB")
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
    print(f"Made {ZIP} ({Path(ZIP).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
