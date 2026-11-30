"""Explicit heatmap representation, preserving existing gt/pred protocols."""
import torch


def memory_heatmap(logits, source, training, gt=None):
    if source not in ('gt','pred','pred_softmax'):
        raise ValueError(source)
    if source=='gt' and training:
        if gt is None:raise ValueError('Ground-truth memory writes require a target')
        return gt
    if source=='pred':
        return logits
    if source=='gt':
        # Preserve legacy inference, including autocast's output dtype.
        return torch.softmax(logits.detach().flatten(-2),dim=-1).reshape_as(logits)
    # Legacy gt inference already uses detached probabilities. The new mode
    # uses normalized probabilities during both training and inference.
    return torch.softmax(logits.detach().float().flatten(-2),dim=-1).reshape_as(logits).to(logits.dtype)
