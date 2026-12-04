"""Unified tracking shape, gradients, and training CLI contracts."""
import math
import sys

import pytest
import torch

from superreach.urdf import __main__ as cli
from superreach.urdf.gpu_learn import train_cuda
from superreach.urdf.learn import log_charb, score, tracking_config, train


class LinearTCP:
    n = 1

    def fk(self, q, jac):
        zeros = torch.zeros_like(q)
        xyz = torch.cat((q, zeros, zeros), -1)
        ones = torch.ones_like(q)
        rot = torch.cat((ones, zeros, zeros, zeros), -1)
        jacobian = torch.cat((ones, zeros, zeros), -1)[..., None]
        return xyz, rot, jacobian, None


def rates(q, tcp, angle, joint, modes, **tracking):
    zeros = torch.zeros_like(q)
    state = torch.stack((q, zeros), -1)
    goal = torch.stack((tcp, zeros, zeros, (angle/2).cos(), (angle/2).sin(), zeros, zeros), -1)
    command = zeros[:, None]
    recipe = dict(disable_away=True, command_slew=0., command_accel=0., **tracking)
    return score(LinearTCP(), state, state, command, [command, command], joint[:, None], command,
                 goal, goal, modes, False, .02, recipe, zeros[:1])/.02


@pytest.mark.parametrize('scale', (.003, .006))
def test_log_multiscale_modes_and_maxima(scale):
    mode = torch.arange(3).repeat(2)
    zero = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    errors = torch.tensor([0., 0., 0., .02, .02, .02], dtype=zero.dtype)
    reward = rates(zero, errors, 3*errors, 2*errors, mode,
                   tracking_reward='log-multiscale', tracking_log_scale=scale)

    def term(x, eps, s, ref):
        return 1-math.log1p((math.sqrt(x*x+eps*eps)-eps)/s)/math.log1p(ref/s)

    p = term(.02, .0005, scale, .10)
    r = term(.06, .002, .015*(scale/.003), .35)
    j = term(.04, .0005, .010*(scale/.003), .35)
    approach = -.8*math.tanh(3*.02/.35)**2
    maxima = [7., 7.5, 8.]
    torch.testing.assert_close(reward, reward.new_tensor(maxima + [5*p+2*r+approach, 7.5*p+approach, 7*j+p]))
    assert (reward[3:] < reward[:3]).all()
    reward.sum().backward()
    assert torch.isfinite(zero.grad).all() and torch.count_nonzero(zero.grad[:3]) == 0


def test_log_charb_shape_and_tracking_gradients():
    x = torch.tensor([0., .0005, .001, .002, .005, .10, .101, 1e6], requires_grad=True)
    y = log_charb(x, .0005, .003, .10)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    assert y[0] == 1 and x.grad[0] == 0
    assert (y.diff() < 0).all() and (x.grad[1:] < 0).all()
    # The specified normalizer puts the zero at C(x) == d_ref, not x == d_ref.
    crossing = math.sqrt(.10*(.10+2*.0005))
    assert log_charb(torch.tensor(crossing, dtype=torch.float64), .0005, .003, .10).item() == pytest.approx(0.)

    offsets = x.detach()[1:6].repeat(3).requires_grad_()
    q = torch.zeros_like(offsets)
    modes = torch.arange(3).repeat_interleave(5)
    baseline = rates(q, offsets, q, q, modes)
    legacy = rates(q, offsets, q, q, modes, tracking_reward='legacy', tracking_log_scale=float('nan'))
    assert torch.equal(baseline, legacy)
    unified = rates(q, offsets, q, q, modes, tracking_reward='log-multiscale', tracking_log_scale=.003)
    g_old, = torch.autograd.grad(legacy.sum(), offsets)
    g_new, = torch.autograd.grad(unified.sum(), offsets)
    assert torch.isfinite(g_new).all() and (g_new < 0).all()
    assert (g_new.view(3, 5)[:, 3] < g_old.view(3, 5)[:, 3]).all()


@pytest.mark.parametrize('trainer', (train, train_cuda))
@pytest.mark.parametrize('reward', ('log-multiscale', 'linear-log'))
@pytest.mark.parametrize('scale', (0., -1., 1e-7, 1.01, float('inf'), float('nan')))
def test_invalid_log_scale_is_rejected_before_training(trainer, reward, scale, tmp_path):
    out = tmp_path/'out'
    with pytest.raises(ValueError, match='--tracking-log-scale'):
        trainer(tmp_path/'missing', out, tracking_reward=reward, tracking_log_scale=scale)
    assert not out.exists()


@pytest.mark.parametrize('flag', ('--tracking-log-scale', '--tracking-log-weight'))
def test_invalid_cli_tracking_before_creating_run(tmp_path, monkeypatch, capsys, flag):
    out = tmp_path/'out'
    monkeypatch.setattr(sys, 'argv', ['superreach-urdf', 'run-e2e', '--urdf', 'unused.urdf',
                                    '--output', str(out), '--tracking-reward', 'linear-log', flag, '0'])
    with pytest.raises(SystemExit, match='2'):
        cli.main()
    assert f'{flag} must be finite' in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize('weight', (0., -1., 101., float('inf'), float('nan')))
def test_log_weight_validation_only_for_linear_log(weight):
    with pytest.raises(ValueError, match='--tracking-log-weight'):
        tracking_config('linear-log', .003, weight)
    assert tracking_config('legacy', float('nan'), weight) == {}
    assert tracking_config('log-multiscale', .003, weight) == dict(
        tracking_reward='log-multiscale', tracking_log_scale=.003)


@pytest.mark.parametrize('scale,weight', ((.003, 2.), (.002, 3.)))
def test_linear_log_formula_and_maxima(scale, weight):
    modes = torch.arange(3).repeat(2)
    zero = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    x = torch.tensor([0., 0., 0., .02, .02, .02], dtype=zero.dtype)
    reward = rates(zero, x, 3*x, 2*x, modes, **tracking_config('linear-log', scale, weight))
    p = math.hypot(.02, .0005)-.0005
    r = math.hypot(.06, .002)-.002
    j = math.hypot(.04, .0005)-.0005
    lp = math.log1p(p/scale)
    lr = math.log1p(r/(.015*scale/.003))
    lj = math.log1p(j/(.010*scale/.003))
    approach = -.8*math.tanh(3*.02/.35)**2
    expected = [3.5*(1-p/.10)-.75*weight*lp+2*(1-r/.35)-.4*weight*lr+approach,
                5.5*(1-p/.10)-weight*lp+approach,
                5.5*(1-j/.35)-.75*weight*lj-.5*weight*lp]
    torch.testing.assert_close(reward, reward.new_tensor([5.5]*3+expected))
    assert (reward <= 5.5).all()
    reward.sum().backward()
    assert torch.isfinite(zero.grad).all() and torch.count_nonzero(zero.grad[:3]) == 0


def linear_log_gradient_probe(errors, mode):
    zero = torch.zeros_like(errors)
    tcp = torch.where(mode == 1, errors, zero)
    joint = torch.where(mode == 2, errors, zero)
    reward = rates(zero, tcp, zero, joint, mode, **tracking_config('linear-log', .003))
    gradient, = torch.autograd.grad(reward.sum(), errors)
    return reward, gradient


def test_linear_log_gradients():
    errors = torch.tensor([0., .0005, .001, .005, 1.5], requires_grad=True)
    reward, grad = linear_log_gradient_probe(errors, torch.tensor([1, 1, 1, 1, 2]))
    x = errors.detach()
    radius = torch.hypot(x, torch.full_like(x, .0005))
    cprime = x/radius
    c = radius-.0005
    t = torch.tanh(3*x/.35)
    xyz = -(55+2/(.003+c))*cprime - 1.6*t*(1-t.square())*(3/.35)
    joint = -(5.5/.35+1.5/(.010+c))*cprime
    torch.testing.assert_close(grad, torch.cat((xyz[:4], joint[4:])))
    assert torch.isfinite(reward).all() and torch.isfinite(grad).all()
    assert grad[0] == 0 and (grad[1:3] < 0).all()
    assert grad[3] < -300. and grad[4] <= -15.7


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA graphs')
def test_linear_log_cuda_graph_forward_and_backward():
    cpu = torch.tensor([0., .0005, .001, .005, 1.5])
    modes = torch.tensor([1, 1, 1, 1, 2])
    cuda_modes = modes.cuda()
    errors = cpu.cuda().requires_grad_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        linear_log_gradient_probe(errors, cuda_modes)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = linear_log_gradient_probe(errors, cuda_modes)
    for factor in (1., .5):
        x = cpu*factor
        with torch.no_grad():
            errors.copy_(x)
        graph.replay()
        for observed, expected in zip(result, linear_log_gradient_probe(x.requires_grad_(), modes), strict=True):
            torch.testing.assert_close(observed.cpu(), expected)
