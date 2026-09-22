import numpy as np
import torch

from calibration.mj1_flow_center import raw_flow_center


def test_raw_flow_center_uses_all_draws_without_support_filtering():
    class Flow:
        def __init__(self):
            self.calls = []

        def sample(self, count, context):
            self.calls.append((count, context.clone()))
            values = torch.arange(count * 11, dtype=torch.float32).reshape(1, count, 11)
            return values

    flow = Flow()
    observation = np.zeros((1, 100), dtype=np.float32)
    center = raw_flow_center(flow, observation, seed=0, draws=1024)

    assert flow.calls[0][0] == 1024
    assert flow.calls[0][1].shape == (1, 100)
    np.testing.assert_allclose(center, np.arange(11) + 5626.5)
