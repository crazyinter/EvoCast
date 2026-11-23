"""Train a deep ensemble with distinct seeds for uncertainty quantification."""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evoworld.dataset import EvoWorldData  # noqa: E402
from evoworld.trainer import train_model  # noqa: E402


def main() -> None:
    with open(os.path.join(ROOT, "configs", "config.json")) as fh:
        base_config = json.load(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble_size = base_config["training"]["ensemble_size"]

    for member in range(ensemble_size):
        seed = base_config["seed"] + member * 1000
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        config = json.loads(json.dumps(base_config))
        config["seed"] = seed
        data = EvoWorldData(ROOT, config)
        print(f"=== ensemble member {member} seed {seed} ===")
        model, environment, history = train_model(
            data, config, device, verbose=False)
        torch.save({"model": model.state_dict(),
                    "environment": environment.state_dict(),
                    "seed": seed},
                   os.path.join(ROOT, "checkpoints",
                                f"ensemble_{member}.pt"))
        print("member", member, "final loss", round(history[-1], 4))


if __name__ == "__main__":
    main()
