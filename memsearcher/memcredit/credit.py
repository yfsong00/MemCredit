"""Prompt-turn centering, robust scaling, and bounded memory credit."""
from collections import defaultdict

import torch


def _project_zero_sum_box(values, bound):
    """Project onto sum(x)=0 with each coordinate in [-bound, bound]."""
    if values.numel() <= 1 or bound <= 0:
        return torch.zeros_like(values)
    low, high = float(values.min()) - bound, float(values.max()) + bound
    for _ in range(64):
        midpoint = (low + high) / 2
        if torch.clamp(values - midpoint, -bound, bound).sum().item() > 0:
            low = midpoint
        else:
            high = midpoint
    result = torch.clamp(values - (low + high) / 2, -bound, bound)
    free = result.abs() < bound - 1e-7
    if free.any():
        result[free] -= result.sum() / free.sum()
    return result


def normalize_memory_gains(raw_gain, prompt_ids, turn_ids, search_rows, clip_c=2.0):
    groups = defaultdict(list)
    for row, active in enumerate(search_rows.tolist()):
        if active:
            groups[(prompt_ids[row], int(turn_ids[row]))].append(row)
    centered = torch.zeros_like(raw_gain, dtype=torch.float32)
    valid_rows = []
    for rows in groups.values():
        if len(rows) >= 2:
            values = raw_gain[rows].float()
            centered[rows] = values - values.mean()
            valid_rows.extend(rows)
    normalized = torch.zeros_like(centered)
    scale = 0.0
    if len(valid_rows) >= 2:
        values = centered[valid_rows]
        scale = 1.4826 * float((values - values.median()).abs().median())
        if scale > 0:
            for rows in groups.values():
                if len(rows) >= 2:
                    normalized[rows] = _project_zero_sum_box(centered[rows] / scale, clip_c)
    return normalized, scale


def apply_memory_credit(advantages, raw_gain, prompt_ids, turn_ids, search_rows,
                        loss_mask, lambda_value=0.1, clip_c=2.0):
    if lambda_value == 0:
        return advantages.clone(), {"credit/lambda": 0.0}
    normalized, scale = normalize_memory_gains(raw_gain, prompt_ids, turn_ids, search_rows, clip_c)
    mask = loss_mask.bool() & search_rows.bool().unsqueeze(-1)
    shaped = torch.where(mask, advantages.float() + lambda_value * normalized.unsqueeze(-1), advantages)
    metrics = {
        "credit/lambda": float(lambda_value),
        "credit/robust_scale": scale,
        "credit/search_rows": float(search_rows.sum()),
        "credit/raw_gain_mean": float(raw_gain[search_rows].mean()) if search_rows.any() else 0.0,
    }
    return shaped, metrics
