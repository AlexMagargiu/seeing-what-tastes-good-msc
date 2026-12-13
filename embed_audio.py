"""Embed the sound clips with two audio models: one vector per clip and one per concept.

Run from the repo root, in the probing-norms environment, after `python prepare_audio.py all`:
    python embed_audio.py quick   quick test: 3 clips from each source with both models (about 2 minutes)
    python embed_audio.py all     all clips in data/audio/manifest.csv (a few minutes)

Models
  clap-audio     CLAP audio encoder (laion/clap-htsat-unfused): learned from sounds with their text
                 descriptions, like CLIP for images; the same CLAP whose text side we already ran
  ast-audioset   AST (MIT/ast-finetuned-audioset-10-10-0.4593): trained on AudioSet's sound labels;
                 pooled output (mean of its two summary tokens)
Each clip: the first 10 s, mono, resampled to the model's rate (CLAP 48 kHz, AST 16 kHz).
A concept's vector is the mean over its clips.

Writes output/features-audio/things-<model>.npz   X (concepts x dims), y (THINGS labels), concepts (names)
       output/features-audio/clips-<model>.npz    X (clips x dims) and concept, source, clip for each row
"""
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

MODE = sys.argv[1] if len(sys.argv) > 1 else "quick"
MAX_SEC = 10.0
OUT = Path("output/features-audio")


def load(path, sr):
    """First 10 s of the clip, mono, at sample rate sr."""
    info = sf.info(path)
    x, file_sr = sf.read(path, frames=int(MAX_SEC * info.samplerate), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        g = gcd(int(file_sr), sr)
        x = resample_poly(x, sr // g, int(file_sr) // g).astype(np.float32)
    return x[: int(MAX_SEC * sr)]


class Clap:
    name, sr = "clap-audio", 48000

    def __init__(self):
        from transformers import ClapFeatureExtractor, ClapModel
        mid = "laion/clap-htsat-unfused"
        self.model = ClapModel.from_pretrained(mid).eval().to("cuda")
        self.fe = ClapFeatureExtractor.from_pretrained(mid)

    def __call__(self, waves):
        inp = self.fe(waves, sampling_rate=self.sr, return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        return self.model.get_audio_features(**inp)


class AST:
    name, sr = "ast-audioset", 16000

    def __init__(self):
        from transformers import ASTFeatureExtractor, ASTModel
        mid = "MIT/ast-finetuned-audioset-10-10-0.4593"
        self.model = ASTModel.from_pretrained(mid).eval().to("cuda")
        self.fe = ASTFeatureExtractor.from_pretrained(mid)

    def __call__(self, waves):
        inp = self.fe(waves, sampling_rate=self.sr, return_tensors="pt")
        return self.model(input_values=inp["input_values"].to("cuda")).pooler_output


def embed(model, paths, batch=16):
    feats = []
    for i in range(0, len(paths), batch):
        waves = [load(p, model.sr) for p in paths[i:i + batch]]
        with torch.no_grad():
            feats.append(model(waves).float().cpu().numpy())
    return np.concatenate(feats)


def same_vs_other(F, concepts):
    """Mean cosine between clips of the same concept and between clips of different concepts."""
    Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
    S = Fn @ Fn.T
    same = concepts[:, None] == concepts[None, :]
    off = ~np.eye(len(F), dtype=bool)
    return S[same & off].mean(), S[~same].mean()


def concept_labels():
    from probing_norms.data import DATASETS
    return DATASETS["things"]().class_to_label


def main():
    man = pd.read_csv("data/audio/manifest.csv", dtype={"clip": str})
    if MODE == "quick":
        man = man.groupby("source").head(3).reset_index(drop=True)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        c2l = concept_labels()
    names = man.concept.to_numpy(dtype=str)  # plain numpy strings (newer pandas returns its own array type)
    for M in [Clap, AST]:
        model = M()
        t = time.time()
        F = embed(model, list(man.path))
        dt = (time.time() - t) / len(F)
        if MODE == "quick":
            same, other = same_vs_other(F, names)
            print(f"{model.name}: {F.shape}, all finite: {np.isfinite(F).all()}, "
                  f"distinct: {len(np.unique(F.round(4), axis=0))} of {len(F)}, "
                  f"cosine same concept {same:.2f} vs other concepts {other:.2f} (want same > other), "
                  f"{dt:.2f} s per clip -> all 2,342 clips about {dt * 2342 / 60:.0f} min")
        else:
            np.savez(OUT / f"clips-{model.name}.npz", X=F, concept=names,
                     source=man.source.to_numpy(dtype=str), clip=man["clip"].to_numpy(dtype=str))
            concepts = sorted(set(names), key=lambda c: c2l[c])
            X = np.stack([F[names == c].mean(0) for c in concepts])
            y = np.array([c2l[c] for c in concepts])
            np.savez(OUT / f"things-{model.name}.npz", X=X, y=y, concepts=np.array(concepts))
            same, other = same_vs_other(F, names)
            print(f"{model.name}: {len(F)} clips -> {X.shape[0]} concepts x {X.shape[1]} dims, "
                  f"all finite: {np.isfinite(X).all()}, cosine same concept {same:.2f} vs other {other:.2f}")
        del model
        torch.cuda.empty_cache()
    if MODE == "all":
        print(f"Saved to {OUT}/")


if __name__ == "__main__":
    main()
