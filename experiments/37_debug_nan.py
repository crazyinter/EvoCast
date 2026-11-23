"""Debug NaN in the epistasis design."""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vs = pd.read_csv(os.path.join(ROOT, "data", "raw", "rbd_variants",
                              "final_variant_scores.csv"))
for col in ["delta_bind", "delta_expr"]:
    print(col, "NaN count:", int(vs[col].isna().sum()), "of", len(vs))
base = vs[vs.target == "Wuhan-Hu-1"].set_index(["position", "mutant"])
print("Wuhan base duplicated index:", int(base.index.duplicated().sum()))
print("Wuhan base NaN delta_bind:", int(base["delta_bind"].isna().sum()))
# Check one background merge.
sub = vs[vs.target == "N501Y"]
merged = sub.merge(base[["delta_bind"]], on=["position", "mutant"],
                   suffixes=("", "_wuhan"))
print("merged rows:", len(merged),
      "NaN in wuhan delta:", int(merged["delta_bind_wuhan"].isna().sum()))
print(merged[["delta_bind", "delta_bind_wuhan"]].head())
