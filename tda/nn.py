import torch
import torch.nn as nn


_OP_ALIASES = {'mean': torch.mean, 'sum': torch.sum}


def _resolve_op(op):
    if op is None or callable(op):
        return op
    if isinstance(op, str) and op in _OP_ALIASES:
        return _OP_ALIASES[op]
    raise ValueError(f'op must be callable, None, or one of {list(_OP_ALIASES)}; got {op!r}')


class TDA(nn.Module):
    def __init__(self, time_window, scaling_factor):
        super(TDA, self).__init__()
        self.time_window = time_window
        self.scaling_factor = scaling_factor

    def forward(self, x):
        t = torch.arange(x.shape[2], dtype=torch.float32, device=x.device)
        weights = self.scaling_factor * torch.exp(-t / self.time_window)
        weights = weights.view(1, 1, -1).expand_as(x)
        weighted_x = x * weights
        return weighted_x


class TDAClip(nn.Module):
    def __init__(self, max_value, op=torch.mean):
        super(TDAClip, self).__init__()
        self.max_value = max_value
        self.op = _resolve_op(op)

    def forward(self, x):
        clamped_x = torch.clamp(x, min=0, max=self.max_value)
        if self.op:
            return self.op(clamped_x, dim=2)
        else:
            return clamped_x
