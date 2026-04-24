import pytest
import torch

from tda import TDA, TDAClip, TDAActivation


BATCH, CHANNELS, STEPS = 4, 3, 16


def _input():
    torch.manual_seed(0)
    return torch.randn(BATCH, CHANNELS, STEPS)


class TestTDA:
    def test_forward_shape(self):
        layer = TDA(time_window=STEPS, scaling_factor=1.0)
        y = layer(_input())
        assert y.shape == (BATCH, CHANNELS, STEPS)

    def test_decay_weights_monotone_non_increasing(self):
        layer = TDA(time_window=STEPS, scaling_factor=1.0)
        ones = torch.ones(1, 1, STEPS)
        y = layer(ones).squeeze()
        diffs = y[1:] - y[:-1]
        assert torch.all(diffs <= 1e-6)

    def test_scaling_factor_scales_output(self):
        x = _input()
        base = TDA(time_window=STEPS, scaling_factor=1.0)(x)
        doubled = TDA(time_window=STEPS, scaling_factor=2.0)(x)
        assert torch.allclose(doubled, 2.0 * base, atol=1e-5)

    def test_gradient_flows(self):
        x = _input().requires_grad_(True)
        layer = TDA(time_window=STEPS, scaling_factor=1.0)
        y = layer(x).sum()
        y.backward()
        assert x.grad is not None
        assert torch.all(torch.isfinite(x.grad))

    def test_parameters_are_learnable_by_default(self):
        layer = TDA(time_window=STEPS, scaling_factor=1.0)
        params = list(layer.parameters())
        assert len(params) == 2
        assert all(p.requires_grad for p in params)
        x = _input()
        layer(x).sum().backward()
        for p in params:
            assert p.grad is not None
            assert torch.all(torch.isfinite(p.grad))
            assert not torch.all(p.grad == 0)

    def test_freeze_disables_gradients(self):
        layer = TDA(time_window=STEPS, scaling_factor=1.0, freeze=True)
        assert all(not p.requires_grad for p in layer.parameters())

    def test_forward_stable_under_training_step(self):
        layer = TDA(time_window=STEPS, scaling_factor=1.0)
        opt = torch.optim.SGD(layer.parameters(), lr=0.01)
        for _ in range(3):
            opt.zero_grad()
            y = layer(_input()).sum()
            y.backward()
            opt.step()
        assert layer.time_window.item() > 0
        assert layer.scaling_factor.item() > 0


class TestTDAClip:
    def test_forward_shape_with_mean(self):
        layer = TDAClip(max_value=1.0, op=torch.mean)
        y = layer(_input())
        assert y.shape == (BATCH, CHANNELS)

    def test_forward_shape_without_op(self):
        layer = TDAClip(max_value=1.0, op=None)
        y = layer(_input())
        assert y.shape == (BATCH, CHANNELS, STEPS)

    def test_clamp_bounds_respected(self):
        x = torch.tensor([[[-5.0, 0.0, 0.5, 2.0, 10.0]]])
        layer = TDAClip(max_value=1.0, op=None)
        y = layer(x)
        assert torch.all(y >= 0.0)
        assert torch.all(y <= 1.0)

    def test_op_string_alias(self):
        a = TDAClip(max_value=1.0, op='mean')(_input())
        b = TDAClip(max_value=1.0, op=torch.mean)(_input())
        assert torch.allclose(a, b)

    def test_op_invalid_string_raises(self):
        with pytest.raises(ValueError):
            TDAClip(max_value=1.0, op='banana')

    def test_gradient_flows(self):
        x = _input().requires_grad_(True)
        layer = TDAClip(max_value=1.0, op=torch.mean)
        layer(x).sum().backward()
        assert x.grad is not None


class TestTDAActivation:
    def test_forward_shape(self):
        layer = TDAActivation(time_window=STEPS, max_value=1.0, scaling_factor=1.0)
        y = layer(_input())
        assert y.shape == (BATCH, CHANNELS)

    def test_op_string_and_callable_match(self):
        x = _input()
        a = TDAActivation(STEPS, 1.0, 1.0, op='sum')(x)
        b = TDAActivation(STEPS, 1.0, 1.0, op=torch.sum)(x)
        assert torch.allclose(a, b)

    def test_clamp_bounds_respected(self):
        x = torch.full((1, 1, STEPS), 100.0)
        layer = TDAActivation(time_window=STEPS, max_value=0.5, scaling_factor=1.0, op='mean')
        y = layer(x)
        assert torch.all(y <= 0.5 + 1e-6)
        assert torch.all(y >= 0.0)

    def test_op_invalid_raises(self):
        with pytest.raises(ValueError):
            TDAActivation(STEPS, 1.0, 1.0, op='banana')

    def test_gradient_flows(self):
        x = _input().requires_grad_(True)
        layer = TDAActivation(STEPS, 10.0, 1.0, op='mean')
        layer(x).sum().backward()
        assert x.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestCuda:
    def test_tda_cuda(self):
        x = _input().cuda()
        layer = TDA(time_window=STEPS, scaling_factor=1.0)
        y = layer(x)
        assert y.device.type == 'cuda'

    def test_tda_clip_cuda(self):
        x = _input().cuda()
        layer = TDAClip(max_value=1.0, op=torch.mean)
        y = layer(x)
        assert y.device.type == 'cuda'
