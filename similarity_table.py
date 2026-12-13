"""RSA, linear CKA and mutual 10-NN between concept spaces, using the cached .npz vectors.

Run from the repo root, in the probing-norms environment:

    python similarity_table.py

Human similarity (VICE) is read from output/features-text/things-vice-word.npz, made with
    python probing_norms/extract_features_text.py -d things -f vice -m word   (after vice.patch)
Any space whose .npz is missing is skipped.
Writes similarity_long.csv (one row per pair of spaces) and prints the table.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MODELS = {  # label: (modality, feature type)
    "Human (VICE)": ("text", "vice-word"),
    "Numberbatch 19.08": ("text", "numberbatch-word"),
    "GloVe 840B": ("text", "glove-840b-300d-word"),
    "Gemma-2B": ("text", "gemma-2b-contextual-layers-9-to-18-seq-last-word"),
    "ViT-MAE-L": ("image", "vit-mae-large"),
    "DINOv2-L": ("image", "dino-v2"),
    "Swin-V2": ("image", "swin-v2-ssl"),
    "CLIP (image)": ("image", "clip"),
    "SigLIP": ("image", "siglip-224"),
}


def concept_matrix(modality, ft):
    d = np.load(f"output/features-{modality}/things-{ft}.npz")
    X, y = d["X"], d["y"].astype(int)
    labels = np.unique(y)
    return np.stack([X[y == l].mean(0) for l in labels]), labels


def cos_sim(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return Xn @ Xn.T


def rsa(Sa, Sb):
    iu = np.triu_indices_from(Sa, k=1)
    return spearmanr(Sa[iu], Sb[iu]).statistic


def linear_cka(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return np.linalg.norm(B.T @ A) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B))


def mutual_knn(Sa, Sb, k=10):
    def nn(S):
        S = S.copy(); np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    na, nb = nn(Sa), nn(Sb)
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(na, nb)])


def main():
    spaces, ref_labels = {}, None
    for name, (mod, ft) in MODELS.items():
        if not Path(f"output/features-{mod}/things-{ft}.npz").exists():
            print("skip (no file):", name); continue
        X, labels = concept_matrix(mod, ft)
        if ref_labels is None:
            ref_labels = labels
        assert np.array_equal(labels, ref_labels), f"concept order differs for {name}"
        spaces[name] = X

    rng = np.random.default_rng(0)
    spaces["Random (control)"] = rng.standard_normal((len(ref_labels), 300))
    sims = {n: cos_sim(X) for n, X in spaces.items()}

    rows = []
    for a, b in itertools.combinations(spaces, 2):
        rows.append({"space A": a, "space B": b, "RSA (Spearman)": rsa(sims[a], sims[b]),
                     "Linear CKA": linear_cka(spaces[a], spaces[b]),
                     "Mutual 10-NN": mutual_knn(sims[a], sims[b])})
        print(f"{a:18s} vs {b:18s}  RSA {rows[-1]['RSA (Spearman)']:.2f}  CKA {rows[-1]['Linear CKA']:.2f}  "
              f"kNN {rows[-1]['Mutual 10-NN']:.3f}")
    pd.DataFrame(rows).round(3).to_csv("similarity_long.csv", index=False)
    print("\nSaved similarity_long.csv. Chance level for mutual 10-NN is about", round(10 / (len(ref_labels) - 1), 4))


if __name__ == "__main__":
    main()
