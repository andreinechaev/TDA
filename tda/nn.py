import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_OP_ALIASES = {'mean': torch.mean, 'sum': torch.sum}


def _resolve_op(op):
    if op is None or callable(op):
        return op
    if isinstance(op, str) and op in _OP_ALIASES:
        return _OP_ALIASES[op]
    raise ValueError(f'op must be callable, None, or one of {list(_OP_ALIASES)}; got {op!r}')


def _softplus_inv(v: float) -> torch.Tensor:
    v = float(v)
    if v <= 0:
        raise ValueError(f'value must be positive; got {v}')
    # softplus_inv(v) = log(exp(v) - 1); use log1p+expm1 for numerical stability
    return torch.tensor(math.log(math.expm1(v)) if v < 20 else v, dtype=torch.float32)


class TDA(nn.Module):
    def __init__(self, time_window, scaling_factor, freeze: bool = False):
        super(TDA, self).__init__()
        self._time_window_raw = nn.Parameter(_softplus_inv(time_window), requires_grad=not freeze)
        self._scaling_factor_raw = nn.Parameter(_softplus_inv(scaling_factor), requires_grad=not freeze)

    @property
    def time_window(self) -> torch.Tensor:
        return F.softplus(self._time_window_raw)

    @property
    def scaling_factor(self) -> torch.Tensor:
        return F.softplus(self._scaling_factor_raw)

    def forward(self, x):
        t = torch.arange(x.shape[2], dtype=torch.float32, device=x.device)
        weights = self.scaling_factor * torch.exp(-t / self.time_window)
        weights = weights.view(1, 1, -1).expand_as(x)
        return x * weights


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
