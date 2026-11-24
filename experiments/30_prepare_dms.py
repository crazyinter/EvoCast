"""Prepare the external DMS data needed by the mainline experiments.

Downloads the Bloom-lab RBD antibody-escape table and derives the
120-condition reference table ``escape.csv`` used by the mechanism-fitness
builder. Both outputs are large and excluded from git, so run this once after
cloning. The script is idempotent: an existing ``escape_data.csv`` is reused.
"""
import os

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_URL = ("https://raw.githubusercontent.com/jbloomlab/"
           "SARS2_RBD_Ab_escape_maps/main/processed_data/escape_data.csv")
P_START, P_END, MAX_CONDITIONS = 331, 531, 120
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


def _zscore(series):
    """Population standard deviation; flat conditions map to zeros."""
    std = series.std(ddof=0)
    if std < 1e-9:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def main():
    raw_dir = os.path.join(ROOT, "data", "raw", "rbd_variants")
    os.makedirs(raw_dir, exist_ok=True)
    raw_path = os.path.join(raw_dir, "escape_data.csv")
    if os.path.exists(raw_path):
        print("using existing escape_data.csv")
    else:
        resp = requests.get(RAW_URL, timeout=300)
        resp.raise_for_status()
        with open(raw_path, "wb") as fh:
            fh.write(resp.content)
        print("downloaded escape_data.csv", len(resp.content), "bytes")

    df = pd.read_csv(raw_path, low_memory=False)
    df = df[df["site"].between(P_START, P_END)]
    df = df[df["mutation"].isin(list(AA_ORDER))]
    keep = df["condition"].drop_duplicates().head(MAX_CONDITIONS)
    df = df[df["condition"].isin(keep)].copy()
    # Within-condition standardisation of the raw escape score.
    df["escape_z"] = df.groupby("condition")["mut_escape"].transform(_zscore)
    df["rel_index"] = df["site"] - P_START
    out_path = os.path.join(ROOT, "data", "processed_ref", "escape.csv")
    df.to_csv(out_path, index=False)
    print("saved escape.csv:", df["condition"].nunique(),
          "conditions,", len(df), "rows")


if __name__ == "__main__":
    main()
