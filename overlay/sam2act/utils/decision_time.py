"""Match the observation's time feature to completed policy decisions."""
import numpy as np


def with_decision_time(observation, decision_index, episode_length):
    if episode_length < 2 or decision_index < 0:
        raise ValueError('Invalid decision index or episode horizon')
    result = dict(observation)
    low_dim = np.array(observation['low_dim_state'], copy=True)
    low_dim[..., -1] = 1. - 2. * decision_index / (episode_length - 1)
    result['low_dim_state'] = low_dim
    return result
