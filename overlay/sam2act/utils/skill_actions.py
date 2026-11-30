"""Explicit skill routing of complete heatmap decoders, not soft FiLM nudges."""
import copy

import torch
from torch import nn

ACTION_SKILLS = ('move_to_center', 'press_down', 'approach_or_release', 'return_block')


def decode_convex(decoder, feature, skip0, skip1):
    conv1, ln1, act1, conv2, ln2, act2, up, conv3 = decoder
    x = act1(ln1(conv1(feature.float()) + skip1.float()))
    x = act2(ln2(conv2(x) + skip0.float()))
    return conv3(up(x))


class SkillHeatmapDecoders(nn.Module):
    """Same geometry, independent trained weights for each action skill.

    All branches start as exact copies of the legacy decoder. A skill chooses
    the complete coarse/fine translation decoder; no object pose is scripted.
    Rotation and gripper heads remain the existing learned heads in this pilot.
    """
    def __init__(self, legacy, views):
        super().__init__()
        self.views = views
        self.branches = nn.ModuleList([copy.deepcopy(legacy) for _ in ACTION_SKILLS])

    def initialize_from_legacy(self, legacy):
        for branch in self.branches:
            branch.load_state_dict(legacy.state_dict(), strict=True)

    def forward(self, feature, skip0, skip1, skill_ids):
        ids = skill_ids.reshape(-1).long()
        if feature.shape[0] != len(ids) * self.views or bool(((ids<0)|(ids>=len(self.branches))).any()):
            raise ValueError('One valid skill per observation is required')
        image_ids = ids.repeat_interleave(self.views)
        outputs = []; indices = []
        for skill, decoder in enumerate(self.branches):
            selected = torch.where(image_ids == skill)[0]
            if len(selected):
                outputs.append(decode_convex(decoder, feature[selected], skip0[selected], skip1[selected]))
                indices.append(selected)
        order=torch.cat(indices)
        return torch.cat(outputs)[torch.argsort(order)]


def expert_action_skills(meta):
    """Offline labels for next actions; never inferred from simulator at eval."""
    keys = meta['keyframes']
    # Every cycle consists of approach/press, followed by a distinct release.
    labels = [0] * len(keys)
    first_approach=keys.index(meta['cycles'][0]['press_keyframes'][0])-1
    last_release=keys.index(meta['cycles'][-1]['release_keyframes'][0])
    for i in range(first_approach,last_release+1):labels[i]=2
    # The repeated approach can be omitted by keypoint discovery because it is
    # identical to the preceding release pose. Never relabel that release.
    for cycle in meta['cycles']:
        # Every contact-confirmed keyframe is a DOWN target; all remaining
        # above-button keyframes are UP targets. Mixing them caused hovering.
        for frame in cycle['press_keyframes']:labels[keys.index(frame)]=1
    for i in range(last_release+1,len(keys)):labels[i]=3
    return labels
