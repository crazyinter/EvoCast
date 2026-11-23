"""Build monthly RBD mutation-frequency trajectories from the open tree."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.tree_data import build_frequency_table, extract_tips  # noqa: E402


def main() -> None:
    tree_path = os.path.join(ROOT, "data", "raw", "ncov_open_global.json")
    with open(tree_path, encoding="utf-8") as fh:
        data = json.load(fh)

    tips = extract_tips(data["tree"])
    print("extracted tips:", len(tips))
    freq_df, bin_df = build_frequency_table(tips, min_total=20)

    out_dir = os.path.join(ROOT, "data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    freq_df.to_csv(os.path.join(out_dir, "rbd_frequencies.csv"), index=False)
    bin_df.to_csv(os.path.join(out_dir, "monthly_counts.csv"), index=False)

    print("usable bins:", int((bin_df["total"] >= 20).sum()), "/", len(bin_df))
    print("frequency rows:", len(freq_df))
    print("positions covered:",
          freq_df["position"].nunique())
    # Show the trajectory of a few well-known mutations.
    for pos in [501, 484, 452, 478]:
        sub = freq_df[(freq_df["position"] == pos)].sort_values("date")
        if len(sub):
            alleles = sub.groupby("allele")["frequency"].max().sort_values(
                ascending=False)
            print(f"site {pos} top alleles:",
                  {a: round(float(v), 2) for a, v in alleles.head(3).items()})


if __name__ == "__main__":
    main()
