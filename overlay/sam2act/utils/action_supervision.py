"""Masked imitation targets for causal recovery trajectories."""
import torch


def weighted_action_loss(per_frame_loss, weights):
    if weights is None:
        return per_frame_loss.mean()
    weights = weights.reshape(-1).to(per_frame_loss)
    if (weights.shape != per_frame_loss.shape
            or not bool(torch.isfinite(weights).all())
            or bool((weights < 0).any()) or not bool(weights.sum() > 0)):
        raise ValueError('Action weights must be finite, nonnegative, match frames, and have positive sum')
    # Zero-weight historical actions explain how the robot reached this state;
    # they are not expert targets. Their observations remain in causal memory.
    return (per_frame_loss * weights).sum() / weights.sum()
