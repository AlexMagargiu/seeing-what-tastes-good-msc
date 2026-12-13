"""Similarity between all concept spaces (RSA, linear CKA, mutual 10-NN) and the convergence test.

Run from the repo root, in the probing-norms environment (CPU only, about 2-4 minutes):

    python similarity_all.py

Any space whose .npz is missing is skipped (and listed). Of the DINOv3 versions found, the one with
the best probe score is used, so DINOv3 is counted once.

Writes:
  similarity_long.csv     one row per pair of spaces
  similarity_vice.csv     each model against human similarity (VICE), with its probe score
  convergence.csv         per model: probe score, mean RSA with the other models, RSA with VICE
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

Q = "contextual-50c-prefix-layers-{}-seq-last-word"
MODELS = {  # label: (modality, feature type, group)
    "Human (VICE)": ("text", "vice-word", "human"),
    "Numberbatch 19.08": ("text", "numberbatch-word", "text"),
    "GloVe 840B": ("text", "glove-840b-300d-word", "text"),
    "Gemma-2B": ("text", "gemma-2b-contextual-layers-9-to-18-seq-last-word", "text"),
    "Qwen2.5-0.5B": ("text", "qwen2.5-0.5b-" + Q.format("9-to-16"), "text"),
    "Qwen2.5-1.5B": ("text", "qwen2.5-1.5b-" + Q.format("10-to-18"), "text"),
    "Qwen2.5-3B": ("text", "qwen2.5-3b-" + Q.format("13-to-24"), "text"),
    "Qwen2.5-7B": ("text", "qwen2.5-7b-" + Q.format("10-to-18"), "text"),
    "CLAP (text)": ("text", "clap-text-word", "audio-text"),
    "ViT-MAE-L": ("image", "vit-mae-large", "image, no text"),
    "DINOv2-S": ("image", "dino-v2-small", "image, no text"),
    "DINOv2-B": ("image", "dino-v2-base", "image, no text"),
    "DINOv2-L": ("image", "dino-v2", "image, no text"),
    "DINOv2-g": ("image", "dino-v2-giant", "image, no text"),
    "WebSSL-DINO 1B": ("image", "webssl-dino1b", "image, no text"),
    "DINOv3-L (CLS)": ("image", "dino-v3-vitl16", "image, no text"),
    "DINOv3-L (patches)": ("image", "dino-v3-vitl16-patches", "image, no text"),
    "DINOv3-L (CLS + patches)": ("image", "dino-v3-vitl16-cls-patches", "image, no text"),
    "Swin-V2": ("image", "swin-v2-ssl", "image, class labels"),
    "ConvNeXt-L": ("image", "convnext-large-in22k", "image, class labels"),
    "CLIP (image)": ("image", "clip", "image + text"),
    "MetaCLIP-H": ("image", "metaclip-h14", "image + text"),
    "SigLIP": ("image", "siglip-224", "image + text"),
    "SigLIP2": ("image", "siglip2-so400m-224", "image + text"),
    "AIMv2-L": ("image", "aimv2-large", "image + text"),
    "VideoMAE-L (still clips)": ("image", "videomae-large-still", "video"),
    "V-JEPA 2-L (still clips)": ("image", "vjepa2-large-still", "video"),
}
OUTLIERS = ["ViT-MAE-L", "CLAP (text)"]


def concept_matrix(modality, ft):
    d = np.load(f"output/features-{modality}/things-{ft}.npz")
    X, y = d["X"].astype(np.float64), d["y"].astype(int)
    labels = np.unique(y)
    return np.stack([X[y == l].mean(0) for l in labels]), labels


def probe_score(ft):
    """Mean F1 selectivity on McRae x THINGS, from the saved predictions (same as the main table)."""
    from probing_norms.get_results import add_metric, load_result_features
    s = dict(classifier_type="linear-probe", embeddings_level="concept",
             split_type="repeated-k-fold", norms_type="mcrae-x-things")
    df = add_metric(pd.DataFrame(load_result_features(feature_type=ft, **s)), "score-f1-selectivity", **s)
    return float(df["score-f1-selectivity"].mean())


def cos_sim(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return Xn @ Xn.T


def linear_cka(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return np.linalg.norm(B.T @ A) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B))


def neighbours(S, k=10):
    S = S.copy(); np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :k]


def load_spaces(models):
    spaces, ref, missing = {}, None, []
    for name, (mod, ft, _) in models.items():
        if not Path(f"output/features-{mod}/things-{ft}.npz").exists():
            missing.append(name); continue
        X, labels = concept_matrix(mod, ft)
        if ref is None:
            ref = labels
        assert np.array_equal(labels, ref), f"concept order differs for {name}"
        spaces[name] = X
    return spaces, ref, missing


def centred_gram(X):
    Xc = X - X.mean(0)
    K = Xc @ Xc.T
    return K / np.linalg.norm(K)


def compare(spaces, k=10):
    iu = None
    ranks, nns, grams = {}, {}, {}
    for n, X in spaces.items():
        grams[n] = centred_gram(X)  # linear CKA = <Ka, Kb> / (|Ka| |Kb|), same value as linear_cka()
        S = cos_sim(X)
        if iu is None:
            iu = np.triu_indices_from(S, k=1)
        r = rankdata(S[iu]).astype(np.float64)
        ranks[n] = (r - r.mean()) / r.std()  # RSA = Spearman = Pearson on ranks
        nns[n] = neighbours(S, k)
    rows = []
    for a, b in itertools.combinations(spaces, 2):
        knn = np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(nns[a], nns[b])])
        rows.append({"space A": a, "space B": b,
                     "RSA (Spearman)": float(np.mean(ranks[a] * ranks[b])),
                     "Linear CKA": float(np.sum(grams[a] * grams[b])),
                     "Mutual 10-NN": float(knn)})
    return pd.DataFrame(rows)


def pair_value(df, a, b, col="RSA (Spearman)"):
    m = ((df["space A"] == a) & (df["space B"] == b)) | ((df["space A"] == b) & (df["space B"] == a))
    return float(df.loc[m, col].iloc[0])


def convergence(df, f1, names):
    rows = []
    for m in names:
        others = [o for o in names if o != m]
        rows.append({"model": m, "group": MODELS[m][2], "F1 selectivity": f1[m],
                     "mean RSA with the other models": np.mean([pair_value(df, m, o) for o in others]),
                     "RSA with VICE": pair_value(df, m, "Human (VICE)") if "Human (VICE)" in set(df["space A"]) | set(df["space B"]) else np.nan})
    return pd.DataFrame(rows).sort_values("F1 selectivity", ascending=False)


def correlations(conv):
    out = []
    for label, sub in [("all models", conv), ("without " + " and ".join(OUTLIERS), conv[~conv.model.isin(OUTLIERS)])]:
        for col in ["mean RSA with the other models", "RSA with VICE"]:
            s = sub.dropna(subset=[col])
            if len(s) < 4:
                continue
            out.append({"models": label, "n": len(s), "probe score vs": col,
                        "Spearman": spearmanr(s["F1 selectivity"], s[col]).statistic,
                        "Pearson": pearsonr(s["F1 selectivity"], s[col]).statistic})
    return pd.DataFrame(out)


def main():
    spaces, ref, missing = load_spaces(MODELS)
    if missing:
        print("Skipped (no features):", ", ".join(missing))
    # probe scores first, so a problem shows up before the slow part
    f1 = {}
    for name in spaces:
        if name != "Human (VICE)":
            f1[name] = probe_score(MODELS[name][1])
    dino3 = [n for n in spaces if n.startswith("DINOv3")]
    if len(dino3) > 1:
        keep = max(dino3, key=f1.get)
        print("DINOv3 versions found:", ", ".join(f"{n} {f1[n]:.1f}" for n in dino3), "-> using", keep)
        for n in dino3:
            if n != keep:
                spaces.pop(n); f1.pop(n)
    print(f"{len(spaces)} spaces loaded. Probe scores:")
    for n, v in sorted(f1.items(), key=lambda x: -x[1]):
        print(f"  {n:22s} {v:5.1f}")

    spaces["Random (control)"] = np.random.default_rng(0).standard_normal((len(ref), 300))
    df = compare(spaces)
    df.round(3).to_csv("similarity_long.csv", index=False)

    if "Human (VICE)" in spaces:
        vice = pd.DataFrame([{"model": n, "group": MODELS[n][2] if n in MODELS else "control",
                              "RSA": pair_value(df, n, "Human (VICE)"),
                              "Linear CKA": pair_value(df, n, "Human (VICE)", "Linear CKA"),
                              "Mutual 10-NN": pair_value(df, n, "Human (VICE)", "Mutual 10-NN"),
                              "F1 selectivity": f1.get(n, np.nan)}
                             for n in spaces if n != "Human (VICE)"]).sort_values("RSA", ascending=False)
        vice.round(3).to_csv("similarity_vice.csv", index=False)
        print("\nEach model against human similarity (VICE):")
        print(vice.round(3).to_string(index=False))

    names = [n for n in spaces if n not in ("Human (VICE)", "Random (control)")]
    conv = convergence(df, f1, names)
    conv.round(3).to_csv("convergence.csv", index=False)
    print("\nDo models that probe better agree more with the others and with humans?")
    print(correlations(conv).round(2).to_string(index=False))
    rand = df[(df["space A"] == "Random (control)") | (df["space B"] == "Random (control)")]
    print(f"\nRandom control: RSA {rand['RSA (Spearman)'].abs().max():.3f} at most, "
          f"CKA {rand['Linear CKA'].min():.2f} to {rand['Linear CKA'].max():.2f}, "
          f"10-NN {rand['Mutual 10-NN'].max():.4f} at most (chance {10 / (len(ref) - 1):.4f})")
    print("Saved similarity_long.csv, similarity_vice.csv, convergence.csv")


if __name__ == "__main__":
    main()
