"""Train the EvoWorld model (full run or a short debug run)."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.trainer import train_model  # noqa: E402


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=-1)
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        config = json.load(fh)
    if args.epochs > 0:
        config["training"]["epochs"] = args.epochs
    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = EvoWorldData(ROOT, config)
    print("device:", device, "training for",
          config["training"]["epochs"], "epochs")
    model, environment, history = train_model(data, config, device)

    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "environment": environment.state_dict()},
               os.path.join(ckpt_dir, f"evoworld_{args.tag}.pt"))
    pd.DataFrame({"epoch": range(len(history)), "loss": history}).to_csv(
        os.path.join(ROOT, "results", "tables",
                     f"history_{args.tag}.csv"), index=False)
    print("first/last loss:", round(history[0], 4), round(history[-1], 4))


if __name__ == "__main__":
    main()
