"""Rolling-origin prospective evaluation and fixation-event metrics."""
from __future__ import annotations

import numpy as np
import torch

from .dynamics import build_mutation_matrix
from .trainer import window_rollout


def free_rollout(model, environment, data, config, device,
                 start_index: int, horizon: int,
                 intervention=None) -> torch.Tensor:
    """Roll out without teacher forcing from an observed state."""
    model_config = config["model"]
    q = build_mutation_matrix(
        config["dynamics"]["mutation_rate"], config["n_amino"], device)
    dates_norm = ((data.dates - data.dates.mean()) / data.dates.std()).to(device)
    target_dates = dates_norm[start_index + 1:start_index + 1 + horizon]
    initial = data.panel[start_index].to(device)
    return window_rollout(
        model, environment, data.contact.to(device),
        data.seq_onehot.to(device), initial, target_dates, q,
        model_config["temperature"], intervention)


def define_fixation_events(panel: torch.Tensor, start: int, horizon: int,
                           low: float = 0.15, high: float = 0.5
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Binary events: rare at the cut point, dominant by the horizon."""
    present = panel[start].numpy()
    future_idx = min(start + horizon, panel.shape[0] - 1)
    future = panel[future_idx].numpy()
    wildtype = np.argmax(panel[start].numpy(), axis=-1)
    events, scores = [], []
    for site in range(panel.shape[1]):
        for allele in range(panel.shape[2]):
            if allele == wildtype[site]:
                continue
            if present[site, allele] < low and future[site, allele] >= high:
                events.append(1)
            elif present[site, allele] < low:
                events.append(0)
            else:
                continue
            scores.append(future[site, allele])
    return np.array(events), np.array(scores)


def predicted_event_scores(pred: torch.Tensor, panel: torch.Tensor,
                           start: int) -> tuple[np.ndarray, np.ndarray]:
    """Predicted probability increase for each candidate rare mutation."""
    present = panel[start].numpy()
    final_pred = pred[-1].detach().cpu().numpy()
    wildtype = np.argmax(panel[start].numpy(), axis=-1)
    predicted, observed = [], []
    for site in range(panel.shape[1]):
        for allele in range(panel.shape[2]):
            if allele == wildtype[site]:
                continue
            if present[site, allele] >= 0.15:
                continue
            predicted.append(final_pred[site, allele])
            observed.append(panel[min(start + pred.shape[0],
                                      panel.shape[0] - 1)].numpy()[site, allele])
    return np.array(predicted), np.array(observed)


def frequency_trajectory_error(pred: torch.Tensor, target: torch.Tensor
                               ) -> dict[str, float]:
    """RMSE and Pearson correlation between predicted and observed frequencies."""
    p = pred.detach().cpu().numpy().flatten()
    t = target.cpu().numpy().flatten()
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    corr = float(np.corrcoef(p, t)[0, 1])
    return {"rmse": rmse, "pearson": corr}
