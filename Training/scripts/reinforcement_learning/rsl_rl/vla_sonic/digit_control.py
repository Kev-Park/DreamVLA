"""Reference-centered closure commands, one per DreamControl finger."""
from __future__ import annotations

import torch


FINGER_NAMES = tuple(f"{side}_hand_{digit}_{j}_joint"
                     for side in ("left", "right")
                     for digit, count in (("thumb", 3), ("index", 2), ("middle", 2))
                     for j in range(count))
DIGIT_GROUPS = ((0, 1, 2), (3, 4), (5, 6), (7, 8, 9), (10, 11), (12, 13))
HAND_REWARD_WEIGHT = 1.0
OBJECT_REWARD_WEIGHT = 2.0


def closure_residual_targets(reference, commands, lower, upper):
    """Expand six continuous corrections into 14 named joint targets.

    Thumb opposition follows its reference. Thumb flexion and each two-joint
    finger move together. Positive means closing on either mirrored hand.
    Zero commands preserve the reference wherever it is inside joint limits.
    """
    if reference.shape[-1] != 14 or commands.shape != reference.shape[:-1] + (6,):
        raise ValueError("Expected (...,14) reference and (...,6) commands")
    basis = reference.new_zeros((6, 14))
    for i, group in enumerate(DIGIT_GROUPS):
        # thumb_0 is the separate opposition axis.
        cols = group[1:] if i % 3 == 0 else group
        sign = (1. if i % 3 == 0 else -1.) * (1. if i < 3 else -1.)
        basis[i, list(cols)] = sign
    delta = .25 * torch.tanh(commands) @ basis
    return torch.maximum(torch.minimum(reference + delta, upper), lower)


def finger_tracking_reward(actual, reference):
    """Average six bounded digit rewards so total hand reward remains <= 1."""
    if actual.shape != reference.shape or actual.shape[-1] != 14:
        raise ValueError("Expected matching (...,14) finger arrays")
    error = (actual - reference).square()
    digits = [torch.exp(-error[..., list(group)].mean(-1) / .2**2)
              for group in DIGIT_GROUPS]
    return torch.stack(digits, dim=-1).mean(-1)
