"""SBI raw-flow centres from an MJ1 conditional flow."""

import numpy as np


RAW_FLOW_DRAWS = 1024


def raw_flow_center(flow, observation: np.ndarray, *, seed: int = 0, draws: int = RAW_FLOW_DRAWS) -> np.ndarray:
    """Return the coordinate-wise median of fixed-count raw flow draws."""
    import torch

    if observation.shape != (1, 100) or observation.dtype != np.float32:
        raise ValueError("observation must be float32 with shape (1, 100)")
    if draws != RAW_FLOW_DRAWS:
        raise ValueError(f"development center requires exactly {RAW_FLOW_DRAWS} draws")
    torch.manual_seed(seed)
    with torch.no_grad():
        values = flow.sample(draws, context=torch.from_numpy(observation))
    array = values.detach().cpu().numpy()
    if array.size != draws * 11 or not np.isfinite(array).all():
        raise ValueError("raw flow returned invalid 11D draws")
    return np.median(array.reshape(draws, 11), axis=0).astype(np.float32)
