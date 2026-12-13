"""Figure 3: mean F1 selectivity per McRae x THINGS attribute type, for up to three models.

Run from the repo root, in the probing-norms environment, after predict.py has run for each model:

    python make_figure3.py numberbatch-word="Numberbatch 19.08" glove-840b-300d-word="GloVe 840B" siglip-224="SigLIP"

The first model sets the row order and gets its values printed. Writes figure3.png, plus
figure3_per_type.csv and figure3_per_attribute.csv (the numbers behind the figure), and prints
the numbers needed to update the text under the figure.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

TYPE_LABELS = {
    "taste": "taste", "visual-motion": "visual: motion", "taxonomic": "taxonomic",
    "encyclopaedic": "encyclopaedic", "sound": "sound", "function": "function",
    "visual-form_and_surface": "visual: form/surface", "tactile": "tactile", "smell": "smell",
    "visual-colour": "visual: colour",
}
COLORS = ["#257de0", "#f47230", "#00b894"]  # validated: all pairs pass CVD and normal-vision checks
MARKERS = ["o", "s", "^"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def per_attribute_scores(feature_type):
    from probing_norms.get_results import add_metric, load_result_features

    settings = dict(classifier_type="linear-probe", embeddings_level="concept",
                    split_type="repeated-k-fold", norms_type="mcrae-x-things")
    df = pd.DataFrame(load_result_features(feature_type=feature_type, **settings))
    df = add_metric(df, "score-f1-selectivity", **settings)
    return df.set_index("feature")["score-f1-selectivity"]


def plot(per_type, counts, labels, path):
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": next(f for f in ["Calibri", "Carlito", "DejaVu Sans"] if f in have),
        "font.size": 9, "axes.edgecolor": "#bdbdbd", "xtick.color": TEXT2, "ytick.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "savefig.dpi": 300,
    })
    order = per_type[labels[0]].sort_values(ascending=True).index
    fig, ax = plt.subplots(figsize=(6.3, 0.36 * len(order) + 0.9))
    y = np.arange(len(order))
    vals = per_type.loc[order, labels]
    ax.hlines(y, vals.min(axis=1), vals.max(axis=1), color="#cfcfcf", linewidth=1.2, zorder=1)
    for i, lab in enumerate(labels):
        ax.scatter(vals[lab], y, s=42, marker=MARKERS[i], color=COLORS[i], edgecolor="white",
                   linewidth=0.8, zorder=3 + (len(labels) - i), label=lab)
    for yi, (t, row) in zip(y, vals.iterrows()):  # value of the first model, just above its marker
        ax.text(row[labels[0]], yi + 0.2, f"{row[labels[0]]:.1f}", ha="center", va="bottom",
                fontsize=7, color=TEXT2)
    ax.set_yticks(y, [f"{TYPE_LABELS.get(t, t)} ({counts[t]})" for t in order])
    lo = min(0, np.floor(vals.values.min() / 10) * 10)
    ax.set_xlim(lo, np.ceil((vals.values.max() + 3) / 10) * 10)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlabel("mean F1 selectivity per attribute type (higher is better)", color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels), frameon=False,
              handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(args):
    pairs = [a.split("=", 1) for a in args]
    if not 1 <= len(pairs) <= 3:
        sys.exit("give 1 to 3 models as feature_type=Label")
    from probing_norms.get_results import load_taxonomy_mcrae_x_things

    taxonomy = load_taxonomy_mcrae_x_things()
    scores = pd.DataFrame({label: per_attribute_scores(ft) for ft, label in pairs})
    labels = list(scores.columns)
    scores["type"] = scores.index.map(taxonomy)
    per_type = scores.groupby("type")[labels].mean()
    counts = scores.groupby("type").size()
    scores.to_csv("figure3_per_attribute.csv")
    per_type.assign(n=counts).round(1).to_csv("figure3_per_type.csv")
    plot(per_type, counts, labels, "figure3.png")

    print("Overall mean F1 selectivity (should match the main table):")
    print(scores[labels].mean().round(1).to_string())
    print("\nPer type (n = attributes):")
    print(per_type.assign(n=counts).sort_values(labels[0], ascending=False).round(1).to_string())
    if len(labels) > 1:
        print("\nCorrelation across attributes (Pearson r):")
        print(scores[labels].corr().round(2).to_string())
        for other in labels[1:]:
            d = (scores[other] - scores[labels[0]]).sort_values()
            print(f"\n{other} minus {labels[0]}: largest gains")
            print(d.tail(5)[::-1].round(1).to_string())
            print(f"{other} minus {labels[0]}: largest losses")
            print(d.head(5).round(1).to_string())
    print("\nSaved figure3.png, figure3_per_type.csv, figure3_per_attribute.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
