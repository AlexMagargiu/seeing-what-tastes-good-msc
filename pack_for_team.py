"""Pack everything the team needs for the 17 December report into two zips.

Run from the repo root, in the probing-norms environment (CPU only, a few minutes):
    python pack_for_team.py

Makes (your other files are not touched):
  team_share_results.zip   results tables, similarity tables, code changes, README (small, for the group chat)
  team_share_vectors.zip   one vector per concept for every model (large, share it as a Drive link)
"""
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("team_share")
Q = "qwen2.5-{}-contextual-{}-layers-{}-seq-last-word"

# (section, label, group, modality, feature type as predict.py knows it, paper F1, paper Binder RMSE)
RUNS = [
    ("replication", "Random SigLIP (control)", "control", "image", "random-siglip", 15.4, 1.43),
    ("replication", "ViT-MAE-L", "image, no text", "image", "vit-mae-large", 35.6, 0.94),
    ("replication", "GloVe 840B", "text, static", "text", "glove-840b-300d-word", 39.1, 0.89),
    ("replication", "Numberbatch 19.08", "text, static", "text", "numberbatch-word", 44.1, 0.83),
    ("replication", "DINOv2-L", "image, no text", "image", "dino-v2", 44.5, 0.80),
    ("replication", "Swin-V2", "image, class labels", "image", "swin-v2-ssl", 47.0, 0.74),
    ("replication", "CLIP ViT-L/14 (image)", "image + text", "image", "clip", 48.4, 0.74),
    ("replication", "Gemma-2B", "text, language model", "text", "gemma-2b-contextual-layers-9-to-18-seq-last-word", 49.8, 0.67),
    ("replication", "SigLIP so400m", "image + text", "image", "siglip-224", 50.1, 0.71),
    ("addition", "DINOv3 ViT-L, CLS token", "image, no text", "image", "dino-v3-vitl16", None, None),
    ("addition", "DINOv3 ViT-L, CLS + patch tokens", "image, no text", "image", "dino-v3-vitl16-cls-patches", None, None),
    ("addition", "Human similarity (VICE)", "human", "text", "vice-word", None, None),
    ("december", "DINOv2-S", "image, no text", "image", "dino-v2-small", None, None),
    ("december", "DINOv2-B", "image, no text", "image", "dino-v2-base", None, None),
    ("december", "DINOv2-g", "image, no text", "image", "dino-v2-giant", None, None),
    ("december", "WebSSL-DINO 1B", "image, no text", "image", "webssl-dino1b", None, None),
    ("december", "ConvNeXt-L (ImageNet-22k)", "image, class labels", "image", "convnext-large-in22k", None, None),
    ("december", "MetaCLIP-H/14", "image + text", "image", "metaclip-h14", None, None),
    ("december", "SigLIP2 so400m", "image + text", "image", "siglip2-so400m-224", None, None),
    ("december", "AIMv2-L", "image + text", "image", "aimv2-large", None, None),
    ("december", "CLAP (text encoder)", "audio-text", "text", "clap-text-word", None, None),
    ("december", "Qwen2.5-0.5B", "text, language model", "text", Q.format("0.5b", "50c-prefix", "9-to-16"), None, None),
    ("december", "Qwen2.5-1.5B", "text, language model", "text", Q.format("1.5b", "50c-prefix", "10-to-18"), None, None),
    ("december", "Qwen2.5-3B", "text, language model", "text", Q.format("3b", "50c-prefix", "13-to-24"), None, None),
    ("december", "Qwen2.5-7B", "text, language model", "text", Q.format("7b", "50c-prefix", "10-to-18"), None, None),
    ("december", "Qwen2.5-3B, normal sentences (check)", "text, language model", "text", Q.format("3b", "50-prefix", "13-to-24"), None, None),
    ("video", "VideoMAE-L (still clips)", "video", "image", "videomae-large-still", None, None),
    ("video", "V-JEPA 2-L (still clips)", "video", "image", "vjepa2-large-still", None, None),
]
SCRIPTS = ["add_december_models.py", "add_qwen_start_token.py", "add_qwen_prefix.py", "run_december.sh",
           "run_qwen_prefix.sh", "similarity_all.py", "make_figure3.py", "env-freeze.txt",
           "add_video_models.py", "quick_test_video.py", "run_video.sh", "video_by_type.py",
           "get_audio_data.sh", "prepare_audio.py", "embed_audio.py", "audio_similarity.py",
           "fsd50k_esc50_classes.csv", "bbc_clips.csv"]
SIMILARITY = ["similarity_long.csv", "similarity_vice.csv", "convergence.csv", "video_by_type.csv", "audio_similarity.csv"]
AUDIO = ["clap-audio", "ast-audioset"]

README = """Results for the 17 December report (made with pack_for_team.py)

results_all_models.csv
  One row per model. "F1 selectivity" is on McRae x THINGS (higher is better), "Binder RMSE" on the
  Binder ratings (lower is better). Both come from the authors' code and data splits, computed the same
  way as their main table. "paper" columns: the numbers in Oneata et al. (2025), for the replicated models.
  Sections: replication (paper models we re-ran), addition (our first additions), december (the 13 new
  models), video (the 2 video models). Only the final, fixed Qwen runs are included.

similarity_long.csv   RSA, linear CKA and mutual 10-NN for every pair of concept spaces
similarity_vice.csv   every model against human similarity (VICE), with its probe score
convergence.csv       per model: probe score, mean RSA with the other models, RSA with VICE
video_by_type.csv     each video model against a similarly trained image model, per attribute type, and
                      whether video gains more on the 14 motion attributes (Mann-Whitney p)
audio_similarity.csv  the two audio spaces against every other space, on the 176 concepts with recordings,
                      with a random control and a clip-source control (FSD50K / ESC-50 / BBC)
audio_clip_list.csv   which clip was used for which concept (source and clip id; the audio itself is not
                      shared: BBC Sound Effects clips are under the RemArc licence, research use only)

our_changes_to_authors_code.patch
  Every change we made to the authors' code (git diff against their repo). scripts/ has our extra scripts.

How the new models were read
  Image models: the same pooling as the closest paper model (CLIP-like: projected CLS; SigLIP-like and
  DINO-like: mean of the last-layer tokens; ConvNeXt: timm pooled output, like Swin-V2), averaged over
  each concept's images.
  CLAP: the text encoder on the concept word on its own, like the paper's CLIP text baseline.
  Qwen2.5: middle third of the layers, at the concept word (last token), averaged over the 50 GPT-4o
  sentences that avoid the attributes, loaded in bfloat16. Every sentence starts with the fixed words
  "Here is a sentence:" and a line break. Qwen's tokenizer adds no start token, so without this the
  model's huge first-position values landed on the concept word whenever it opened a sentence. Three
  dimensions then held 77-97% of the variance (Gemma: 3%), and Qwen2.5-7B scored 43.2 instead of 49.2.
  With the prefix they hold 1-3%.
  DINOv3 counts once in the similarity tables (CLS + patch tokens, its better version).
  Video models (VideoMAE-L, V-JEPA 2-L): each THINGS image repeated as all 16 frames of a clip, each
  model's own resize and crop, mean of the last-layer tokens (V-JEPA 2: encoder only).
  Audio models (CLAP audio encoder, AST trained on AudioSet labels): up to 20 clips per concept for the
  176 THINGS concepts with recordings (FSD50K and ESC-50 classes matched by hand; BBC Sound Effects
  where the concept is the subject of the clip's caption, 2-30 s clips, 7 wrong-sense matches removed).
  First 10 s of each clip, mono; a concept's vector is the mean over its clips. With only 176 concepts,
  linear CKA is inflated (random vectors reach about 0.7), so use RSA and nearest neighbours for audio.
  Note: DINOv2 S, B and L were distilled from DINOv2-g, so they share a teacher.

team_share_vectors.zip (separate, large)
  vectors/<feature type>.npz with X (1,854 concepts x dimensions, float32) and concepts (names, same
  order as X). Image models are already averaged per concept. concepts.txt lists the 1,854 names.
  The two audio files (clap-audio.npz, ast-audioset.npz) have only the 176 concepts with recordings.
"""


def scores(ft):
    """Mean F1 selectivity and Binder RMSE, exactly as the authors' get_results main table computes them."""
    from probing_norms.get_results import COMPUTE_METRICS, add_metric, load_result_features
    out = []
    for s in [dict(classifier_type="linear-probe", embeddings_level="concept", split_type="repeated-k-fold",
                   norms_type="mcrae-x-things", metric="score-f1-selectivity"),
              dict(classifier_type="linear-regression", embeddings_level="concept",
                   split_type="repeated-k-fold-simple", norms_type="binder-dense", metric="score-rmse")]:
        metric = s.pop("metric")
        df = pd.DataFrame(load_result_features(feature_type=ft, **s))
        if metric in COMPUTE_METRICS:
            df = add_metric(df, metric, **s)
        out.append(float(df[metric].mean()))
    return out


def concept_names():
    from probing_norms.data import DATASETS
    return DATASETS["things"]().label_to_class


def npz_path(mod, ft):
    return Path(f"output/features-{mod}/things-{ft}.npz")


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "results").mkdir(parents=True)
    (OUT / "vectors").mkdir()

    rows, missing = [], []
    for section, label, group, mod, ft, p_f1, p_rmse in RUNS:
        if not npz_path(mod, ft).exists():
            missing.append(label); continue
        f1, rmse = scores(ft)
        rows.append({"section": section, "model": label, "group": group, "input": mod,
                     "F1 selectivity": round(f1, 1), "Binder RMSE": round(rmse, 2),
                     "F1 selectivity (paper)": p_f1, "Binder RMSE (paper)": p_rmse, "feature type": ft})
        print(f"  {label:45s} {f1:5.1f}  {rmse:.2f}")
    if missing:
        print("No features, left out:", ", ".join(missing))
    pd.DataFrame(rows).to_csv(OUT / "results" / "results_all_models.csv", index=False)

    for f in SIMILARITY:
        if Path(f).exists():
            shutil.copy(f, OUT / "results" / f)
        else:
            print("Not found (run similarity_all.py first?):", f)
    (OUT / "results" / "scripts").mkdir()
    for f in SCRIPTS:
        if Path(f).exists():
            shutil.copy(f, OUT / "results" / "scripts" / f)
    diff = subprocess.run(["git", "diff"], capture_output=True, text=True, check=True).stdout
    (OUT / "results" / "our_changes_to_authors_code.patch").write_text(diff)
    (OUT / "results" / "README.txt").write_text(README)
    if Path("data/audio/manifest.csv").exists():
        pd.read_csv("data/audio/manifest.csv").drop(columns="path").to_csv(OUT / "results" / "audio_clip_list.csv", index=False)

    names = concept_names()
    (OUT / "vectors" / "concepts.txt").write_text("\n".join(names[i] for i in range(len(names))) + "\n")
    for section, label, group, mod, ft, _, _ in RUNS:
        if not npz_path(mod, ft).exists():
            continue
        d = np.load(npz_path(mod, ft))
        X, y = d["X"], d["y"].astype(int)
        labels = np.unique(y)
        C = np.stack([X[y == l].mean(0) for l in labels]).astype(np.float32)
        np.savez_compressed(OUT / "vectors" / f"{ft}.npz", X=C, concepts=np.array([names[l] for l in labels]))

    for key in AUDIO:
        p = Path(f"output/features-audio/things-{key}.npz")
        if p.exists():
            d = np.load(p)
            np.savez_compressed(OUT / "vectors" / f"{key}.npz", X=d["X"].astype(np.float32), concepts=d["concepts"])
        else:
            print("No audio vectors (run embed_audio.py all first?):", p)

    for name, folder in [("team_share_results.zip", "results"), ("team_share_vectors.zip", "vectors")]:
        with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted((OUT / folder).rglob("*")):
                z.write(p, p.relative_to(OUT))
        print(f"Made {name} ({Path(name).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
