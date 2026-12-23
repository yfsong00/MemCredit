import math


def lr_factor(step, start, total, floor):
    if start is None or not 0 <= start < total:
        raise ValueError("decay_start must be in [0, total_training_steps)")
    if floor is None or not 0 <= floor <= 1:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if step <= start:
        return 1.0
    progress = min(1.0, (step - start) / (total - start))
    return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * progress)) / 2.0
