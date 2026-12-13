"""Do the video models do relatively better on motion attributes? (CPU only, seconds)

Run from the repo root, in the probing-norms environment, after run_video.sh. Needs make_figure3.py
in the same folder (it only borrows its score-reading function; your Figure 3 files are not touched).
    python video_by_type.py

Each video model is compared with an image model trained in a similar way:
  VideoMAE-L (still clips)  vs  ViT-MAE-L   (both learn by filling in hidden patches)
  V-JEPA 2-L (still clips)  vs  DINOv2-L    (both learn without labels or text)
For each pair: per-type mean F1 selectivity, and whether "video minus image" is larger on the 14 motion
attributes than on the other attributes (Mann-Whitney U test). Writes video_by_type.csv.
"""
import pandas as pd
from scipy.stats import mannwhitneyu

from make_figure3 import per_attribute_scores

PAIRS = [("VideoMAE-L (still clips)", "videomae-large-still", "ViT-MAE-L", "vit-mae-large"),
         ("V-JEPA 2-L (still clips)", "vjepa2-large-still", "DINOv2-L", "dino-v2")]


def main():
    from probing_norms.get_results import load_taxonomy_mcrae_x_things
    taxonomy = load_taxonomy_mcrae_x_things()
    rows = []
    for vname, vkey, iname, ikey in PAIRS:
        v, im = per_attribute_scores(vkey), per_attribute_scores(ikey)
        df = pd.DataFrame({"video": v, "image": im}).dropna()
        df["type"] = df.index.map(taxonomy)
        df["diff"] = df["video"] - df["image"]
        per_type = df.groupby("type").agg(n=("diff", "size"), video=("video", "mean"), image=("image", "mean"),
                                         video_minus_image=("diff", "mean"))
        print(f"\n{vname} vs {iname}  (overall {df.video.mean():.1f} vs {df.image.mean():.1f})")
        print(per_type.sort_values("video_minus_image", ascending=False).round(1).to_string())
        motion = df["type"] == "visual-motion"
        p = mannwhitneyu(df.loc[motion, "diff"], df.loc[~motion, "diff"], alternative="greater").pvalue
        print(f"Video minus image on motion attributes: {df.loc[motion, 'diff'].mean():+.1f}, "
              f"on all other attributes: {df.loc[~motion, 'diff'].mean():+.1f} "
              f"(one-sided Mann-Whitney p = {p:.3f}; a small p means video gains more on motion)")
        for t, r in per_type.iterrows():
            rows.append({"video model": vname, "image model": iname, "type": t, "n attributes": int(r.n),
                         "video F1 selectivity": round(r.video, 2), "image F1 selectivity": round(r.image, 2),
                         "video minus image": round(r.video_minus_image, 2),
                         "motion vs other (Mann-Whitney p)": round(p, 4) if t == "visual-motion" else None})
    pd.DataFrame(rows).to_csv("video_by_type.csv", index=False)
    print("\nSaved video_by_type.csv")


if __name__ == "__main__":
    main()
