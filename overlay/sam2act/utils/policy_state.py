"""State supervision and optional learned action conditioning, without oracle inputs."""
import re
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F


PHASE_NAMES = ('move_to_center', 'press_button', 'return_block')
BUTTON_SUBPHASE_NAMES = ('outside_button', 'press_or_approach', 'release')


class PolicyStateHeads(nn.Module):
    def __init__(self, input_dim, count_classes=4, phase_classes=3,
                 phase_goal_conditioning=False, phase_count_conditioning=False,
                 count_calibration=False, button_subphase=False):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 128), nn.GELU())
        self.count = nn.Linear(128, count_classes)
        self.phase = nn.Linear(128, phase_classes)
        self.phase_goal_adapter = None
        self.last_phase_probabilities_by_goal = None
        self.phase_count_goal_adapter = None
        self.count_calibrator = None
        self.button_subphase_head = None
        if count_calibration:
            self.count_calibrator = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, count_classes))
            nn.init.zeros_(self.count_calibrator[-1].weight)
            nn.init.zeros_(self.count_calibrator[-1].bias)
        if button_subphase:
            if not phase_goal_conditioning:
                raise ValueError('Button subphase head requires instruction-conditioned phase head')
            self.button_subphase_head = nn.Sequential(
                nn.Linear(128 + count_classes + phase_classes + 3, 128), nn.GELU(), nn.Linear(128, 3))
        if phase_count_conditioning and not phase_goal_conditioning:
            raise ValueError('Count-conditioned phase prediction requires instruction K')
        if phase_goal_conditioning:
            # K changes what should happen next, not how many presses happened.
            # A residual preserves every legacy logit at initialization.
            self.phase_goal_adapter = nn.Sequential(
                nn.Linear(128 + 3, 128), nn.GELU(), nn.Linear(128, phase_classes))
            nn.init.zeros_(self.phase_goal_adapter[-1].weight)
            nn.init.zeros_(self.phase_goal_adapter[-1].bias)
        if phase_count_conditioning:
            self.phase_count_goal_adapter = nn.Sequential(
                nn.Linear(128 + count_classes + 3, 128), nn.GELU(), nn.Linear(128, phase_classes))
            nn.init.zeros_(self.phase_count_goal_adapter[-1].weight)
            nn.init.zeros_(self.phase_count_goal_adapter[-1].bias)

    def forward(self, features, required_presses=None):
        hidden = self.trunk(features)
        count_logits = self.count(hidden)
        if self.count_calibrator is not None:
            count_logits = count_logits + self.count_calibrator(hidden)
        phase_logits = self.phase(hidden)
        if self.phase_goal_adapter is not None:
            if required_presses is None:
                raise ValueError('Goal-conditioned phase head requires instruction K')
            goals = required_presses.to(hidden.device).reshape(-1)
            if (len(goals) != len(hidden) or not bool(torch.isfinite(goals).all())
                    or bool(((goals < 1) | (goals > 3) | (goals != goals.long())).any())):
                raise ValueError('Phase head requires one integer instruction K (1..3) per observation')
            goal = F.one_hot(goals.long() - 1, 3).to(hidden)
            phase_logits = phase_logits + self.phase_goal_adapter(torch.cat((hidden, goal), dim=-1))
            if self.phase_count_goal_adapter is not None:
                # Read predicted count probabilities, never simulator labels.
                # Keep the count estimator independent of phase supervision.
                counts = count_logits.float().softmax(-1).detach().to(hidden)
                phase_logits = phase_logits + self.phase_count_goal_adapter(torch.cat((hidden, counts, goal), dim=-1))
            if not self.training:
                # Passive audit: change K only at this head, keeping this exact
                # visual-memory feature fixed. Never replace the policy output.
                with torch.no_grad():
                    same_hidden = hidden.detach()[:, None, :].expand(-1, 3, -1)
                    all_goals = torch.eye(3, device=hidden.device, dtype=hidden.dtype)[None].expand(len(hidden), -1, -1)
                    by_goal = self.phase(hidden.detach())[:, None, :] + self.phase_goal_adapter(
                        torch.cat((same_hidden, all_goals), dim=-1))
                    if self.phase_count_goal_adapter is not None:
                        all_counts = counts.detach()[:, None, :].expand(-1, 3, -1)
                        by_goal = by_goal + self.phase_count_goal_adapter(torch.cat((same_hidden, all_counts, all_goals), dim=-1))
                    self.last_phase_probabilities_by_goal = by_goal.float().softmax(-1).detach()
        result = {'aux_count_logits': count_logits, 'aux_phase_logits': phase_logits}
        if self.button_subphase_head is not None:
            result['aux_button_logits'] = self.button_subphase_head(torch.cat((
                hidden, count_logits.softmax(-1).detach(), phase_logits.softmax(-1).detach(), goal), dim=-1))
        return result


def required_presses_from_text(text):
    """Read the requested goal from the instruction, never task metadata."""
    matches=re.findall(r'\bpress\s+the\s+button\s+(1|2|3|one|two|three)\s+times?\b',str(text).lower())
    if len(matches)!=1:
        raise ValueError(f'Expected exactly one supported button-count instruction: {text!r}')
    return {'one':1,'two':2,'three':3,'1':1,'2':2,'3':3}[matches[0]]


@lru_cache(maxsize=1)
def _instruction_tokenizer():
    from clip.simple_tokenizer import SimpleTokenizer
    return SimpleTokenizer()


def required_presses_from_tokens(tokens):
    tokenizer=_instruction_tokenizer()
    rows=tokens.detach().cpu().reshape(-1,tokens.shape[-1]).tolist()
    return [required_presses_from_text(tokenizer.decode([t for t in row if 0<t<49406])) for row in rows]


class StateActionConditioner(nn.Module):
    """Smooth per-view FiLM residual driven by predicted state probabilities.

    The last layer starts at zero, so legacy action heatmaps are preserved at
    initialization. There is no argmax gate, simulator feedback, or hard rule.
    """
    def __init__(self,channels=128,views=3,use_predictions=True,button_subphase=False):
        super().__init__()
        self.channels=channels;self.views=views;self.use_predictions=use_predictions
        self.net=nn.Sequential(nn.Linear(10,128),nn.GELU(),nn.Linear(128,2*views*channels))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.button_adapter = None
        if button_subphase:
            self.button_adapter = nn.Sequential(nn.Linear(6,128),nn.GELU(),nn.Linear(128,2*views*channels))
            nn.init.zeros_(self.button_adapter[-1].weight);nn.init.zeros_(self.button_adapter[-1].bias)

    def forward(self,features,count_logits,phase_logits,required_presses,button_logits=None):
        goals=required_presses.reshape(-1).long()
        bs=len(goals)
        if features.shape[0]!=bs*self.views or bool(((goals<1)|(goals>3)).any()):
            raise ValueError('Conditioner requires one instruction goal (1..3) per observation')
        counts=count_logits.float().softmax(-1)
        phases=phase_logits.float().softmax(-1)
        if not self.use_predictions:
            # Matched control: structured goal K only; retain the same heads,
            # loss, parameter count and adapter, but remove predicted-state input.
            counts=torch.full_like(counts,1/counts.shape[-1])
            phases=torch.full_like(phases,1/phases.shape[-1])
        goal=F.one_hot(goals-1,3).to(counts)
        context=torch.cat((counts,phases,goal),dim=-1)
        film=self.net(context)
        if self.button_adapter is not None:
            if button_logits is None:
                raise ValueError('Button-conditioned actions require predicted subphase logits')
            button = button_logits.float().softmax(-1)
            if not self.use_predictions:
                button = torch.full_like(button, 1/3)
            film = film + self.button_adapter(torch.cat((button, goal),dim=-1))
        film=film.reshape(bs,self.views,2,self.channels)
        scale=.1*torch.tanh(film[:,:,0]).reshape(bs*self.views,self.channels,1,1)
        bias=.1*torch.tanh(film[:,:,1]).reshape(bs*self.views,self.channels,1,1)
        conditioned=features.float()*(1+scale)+bias
        delta=(conditioned.detach()-features.detach().float()).square().mean(dim=(1,2,3)).reshape(bs,self.views).mean(-1).sqrt()
        return conditioned,delta


def configure_state_conditioner_optimizer(optimizer, network):
    """Let zero-initialized residual output layers leave zero under bnb LAMB.

    Its parameter-norm update clipping otherwise clips a zero-norm parameter's
    first update to zero. Override only the new output weight and bias; leave
    the legacy policy and all other optimizer settings unchanged.
    """
    overridden = []
    if (getattr(optimizer, 'optimizer_name', None) == 'lamb'
            and hasattr(optimizer, 'mng')):
        for name, module in network.named_modules():
            output = None
            output_name = None
            if isinstance(module, StateActionConditioner):
                output, output_name = module.net[-1], 'net.2'
            elif isinstance(module, PolicyStateHeads) and module.phase_goal_adapter is not None:
                output, output_name = module.phase_goal_adapter[-1], 'phase_goal_adapter.2'
            if output is not None:
                for parameter in ('weight', 'bias'):
                    optimizer.mng.register_module_override(
                        output, parameter, {'max_unorm': 0., 'optim_bits': 32})
                    overridden.append(f'{name}.{output_name}.{parameter}')
            if isinstance(module, StateActionConditioner) and module.button_adapter is not None:
                for parameter in ('weight', 'bias'):
                    optimizer.mng.register_module_override(module.button_adapter[-1], parameter,
                        {'max_unorm': 0., 'optim_bits': 32})
                    overridden.append(f'{name}.button_adapter.2.{parameter}')
            if isinstance(module, PolicyStateHeads) and module.phase_count_goal_adapter is not None:
                for parameter in ('weight', 'bias'):
                    optimizer.mng.register_module_override(module.phase_count_goal_adapter[-1], parameter,
                        {'max_unorm': 0., 'optim_bits': 32})
                    overridden.append(f'{name}.phase_count_goal_adapter.2.{parameter}')
    return {'optimizer_class': f'{type(optimizer).__module__}.{type(optimizer).__name__}',
            'bnb_lamb_zero_norm_clipping_disabled_for': overridden,
            'scope': 'Only zero-initialized state-conditioner and phase-goal adapter output weight/bias'}


def labels_at_frames(trace, frames):
    """Use the physical state at the input frame, never its next-action outcome."""
    counts, phases = [], []
    for frame in frames:
        row = trace[int(frame)]
        if row['frame'] != int(frame):
            raise ValueError('Expert trace frame alignment mismatch')
        count = int(row['count'])
        stage = row['stage']
        if count not in range(4) or stage not in (*PHASE_NAMES, 'complete'):
            raise ValueError(f'Unsupported expert state {count}, {stage}')
        counts.append(count)
        # Complete is terminal; any last sampled input is still a return action.
        phases.append(PHASE_NAMES.index(stage) if stage != 'complete' else 2)
    return counts, phases


def balanced_class_weights(labels, classes):
    frequency = torch.bincount(torch.as_tensor(labels).long(), minlength=classes).float()
    weights = frequency.clamp_min(1).rsqrt()
    return weights / weights.mean()


def state_loss(logits, labels, class_weights=None, sample_weights=None):
    labels = labels.reshape(-1).long()
    if logits.ndim != 2 or len(labels) != len(logits):
        raise ValueError('State labels must match the decision batch')
    if bool(((labels < 0) | (labels >= logits.shape[1])).any()):
        raise ValueError('State label outside configured classes')
    weights = None if class_weights is None else class_weights.to(logits).reshape(-1)
    if sample_weights is None:
        return F.cross_entropy(logits.float(), labels, weight=None if weights is None else weights.float())
    per_sample = sample_weights.to(logits.device).float().reshape(-1)
    if (len(per_sample) != len(labels) or not bool(torch.isfinite(per_sample).all())
            or bool((per_sample < 0).any()) or not bool(per_sample.sum() > 0)):
        raise ValueError('State sample weights must be finite, nonnegative and have positive total')
    losses = F.cross_entropy(logits.float(), labels, weight=None if weights is None else weights.float(), reduction='none')
    denominator = per_sample if weights is None else per_sample * weights.float()[labels]
    return (losses * per_sample).sum() / denominator.sum()


def expanded_checkpoint_state(source, target):
    """Preserve every legacy tensor; expand temporal ages and initialize only new heads."""
    result, expanded, initialized = {}, [], []
    unexpected = set(source) - set(target)
    if unexpected:
        raise ValueError(f'Unexpected checkpoint keys: {sorted(unexpected)}')
    for key, tensor in target.items():
        if key not in source:
            if '.aux_state_heads.' not in key and '.state_action_conditioner.' not in key:
                raise ValueError(f'Missing non-auxiliary parameter {key}')
            result[key] = tensor
            initialized.append(key)
            continue
        old = source[key]
        if old.shape == tensor.shape:
            result[key] = old
        elif key.endswith('maskmem_tpos_enc') and old.shape[1:] == tensor.shape[1:] and len(old) < len(tensor):
            new = old[-1:].expand_as(tensor).clone()
            new[:len(old)] = old
            result[key] = new
            expanded.append({'key': key, 'old_ages': len(old), 'new_ages': len(tensor),
                             'initialization': 'preserve old ages; copy oldest encoding to new, independently trainable ages'})
        else:
            raise ValueError(f'Unapproved shape change {key}: {old.shape} -> {tensor.shape}')
    return result, {'expanded_temporal_parameters': expanded, 'new_auxiliary_parameters': initialized}


def button_subphase_label(stage, button_state=None, displacement=None):
    """Input-state labels only. Transition-band observations remain unlabelled.

    Expert traces expose the debounced physical state. Rollout sidecars expose
    displacement only, so use its conservative outer thresholds, not an invented
    internal counter state. A pressed button must be released before another press.
    """
    if stage != 'press_button':
        if stage not in (*PHASE_NAMES, 'complete'):
            raise ValueError(f'Unknown stage {stage}')
        return 0
    if button_state == 'pressed': return 2
    if button_state == 'released': return 1
    if button_state is not None: return -1
    if displacement is None: return -1
    if displacement > .003: return 2
    if displacement < .001: return 1
    return -1
