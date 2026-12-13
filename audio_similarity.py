"""Compare the two audio spaces with every other space, on the 176 concepts that have recordings.

Run from the repo root, in the probing-norms environment (CPU only, about a minute), after
`python embed_audio.py all`. Needs similarity_all.py in the same folder.
    python audio_similarity.py

Compared with: human similarity (VICE), every text, image and video model, CLAP's own text side,
and two controls: random vectors, and the clips' source (FSD50K, ESC-50 or BBC Sound Effects), so we
can see whether concepts look alike just because their clips come from the same collection.
Writes audio_similarity.csv (one row per audio space and other space).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import similarity_all as S

AUDIO = {"CLAP (audio)": "clap-audio", "AST (AudioSet)": "ast-audioset"}
EXTRA = {  # video models, run on 13 December
    "VideoMAE-L (still clips)": ("image", "videomae-large-still", "video"),
    "V-JEPA 2-L (still clips)": ("image", "vjepa2-large-still", "video"),
}
SKIP = {"DINOv3-L (CLS)", "DINOv3-L (patches)"}  # DINOv3 counts once (CLS + patches, its better version)
K = 10


def rsa(Sa, Sb):
    iu = np.triu_indices_from(Sa, k=1)
    a, b = rankdata(Sa[iu]), rankdata(Sb[iu])
    return float(np.corrcoef(a, b)[0, 1])


def knn(Sa, Sb, k=K):
    na, nb = S.neighbours(Sa, k), S.neighbours(Sb, k)
    return float(np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(na, nb)]))


def main():
    audio = {}
    for name, key in AUDIO.items():
        d = np.load(f"output/features-audio/things-{key}.npz")
        audio[name] = (d["X"].astype(np.float64), d["y"].astype(int), d["concepts"])
    y = audio["CLAP (audio)"][1]
    assert all(np.array_equal(v[1], y) for v in audio.values()), "the audio files list different concepts"
    names = audio["CLAP (audio)"][2]

    spaces, groups = {}, {}
    for name, (mod, ft, group) in {**S.MODELS, **EXTRA}.items():
        if name in SKIP or not Path(f"output/features-{mod}/things-{ft}.npz").exists():
            continue
        X, labels = S.concept_matrix(mod, ft)
        pos = {l: i for i, l in enumerate(labels)}
        spaces[name] = X[[pos[l] for l in y]]
        groups[name] = group
    spaces["Random (control)"] = np.random.default_rng(0).standard_normal((len(y), 300)); groups["Random (control)"] = "control"
    man = pd.read_csv("data/audio/manifest.csv")
    main_source = man.groupby("concept").source.agg(lambda s: s.value_counts().index[0])
    src = pd.get_dummies(main_source.reindex(names)).to_numpy(dtype=float)
    spaces["Clip source (control)"] = src; groups["Clip source (control)"] = "control"

    sims = {n: S.cos_sim(X) for n, X in spaces.items()}
    rows = []
    for aname, (A, _, _) in audio.items():
        Sa = S.cos_sim(A)
        others = {**{n: (sims[n], spaces[n], groups[n]) for n in spaces},
                  **{b: (S.cos_sim(B), B, "audio") for b, (B, _, _) in audio.items() if b != aname}}
        for n, (Sb, B, g) in others.items():
            rows.append({"audio space": aname, "other space": n, "group": g, "RSA": rsa(Sa, Sb),
                         "Linear CKA": float(S.linear_cka(A, B)), f"Mutual {K}-NN": knn(Sa, Sb)})
    df = pd.DataFrame(rows)
    df.round(3).to_csv("audio_similarity.csv", index=False)
    print(f"{len(y)} concepts with recordings. Chance for mutual {K}-NN: {K / (len(y) - 1):.3f}\n")
    for aname in audio:
        sub = df[df["audio space"] == aname].sort_values("RSA", ascending=False)
        print(f"{aname} against the other spaces (sorted by RSA):")
        print(sub.drop(columns="audio space").round(3).to_string(index=False), "\n")
    print("Saved audio_similarity.csv")


if __name__ == "__main__":
    main()
