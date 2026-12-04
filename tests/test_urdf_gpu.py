"""CUDA backend contracts without CUDA, plus optional real Warp acceptance."""
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest
import torch

from superreach.urdf import __main__ as cli
from superreach.urdf.deploy import load_policy
from superreach.urdf.gpu_learn import BatchedPlant, delay_weights, imagine, simulation_api
from superreach.urdf.gpu_mechanics import (ACTOR_HORIZON, REPLAY_TICKS, CapturedUpdate, Dynamics, Replay,
                                          build_optimizers, fit_dynamics, mode_at, schedule, staggered_ticks)
from superreach.urdf.learn import score
from superreach.urdf.runtime import Plant, actor_for, applied_commands
from superreach.urdf.scene import load_scene, prepare

EXAMPLE = Path(__file__).resolve().parents[1]/'examples/simple_6dof_arm.urdf'


@pytest.mark.parametrize('n', (1, 2, 7))
def test_actor_and_fk_width(n):
    xml = '<mujoco><worldbody>' + ''.join(
        '<body pos=".2 0 0"><joint axis="0 0 1"/><geom type="sphere" size=".02"/>' for _ in range(n)
    ) + '<site name="arm_tcp_site" pos=".1 0 0"/>' + '</body>'*n + '</worldbody></mujoco>'
    model = mj.MjModel.from_xml_string(xml)
    actor = actor_for(model, {'home_q': [0.]*n})
    q = torch.full((3, n), .1)
    p, rot, jac, _ = actor.fk(q, jac=True)
    native = mj.MjData(model)
    native.qpos[:] = q[0]
    mj.mj_forward(model, native)
    j0 = np.zeros((3, n))
    mj.mj_jacSite(model, native, j0, None, actor.fk.site)
    np.testing.assert_allclose(p[0], native.site_xpos[actor.fk.site], atol=1e-6)
    np.testing.assert_allclose(jac[0], j0, atol=1e-6)
    h = torch.zeros(3, 16, 3*n+1)
    assert actor.rollout(h, torch.cat((p, rot), -1), q, torch.arange(3)).shape == (3, n)


@pytest.mark.parametrize('disable_away', (False, True))
def test_score_batched_tracking_matches_scalar(disable_away):
    model = mj.MjModel.from_xml_string('''
        <mujoco><worldbody><body>
            <joint axis="0 0 1"/><geom type="sphere" size=".02"/>
            <site name="arm_tcp_site" pos=".1 0 0"/>
        </body></worldbody></mujoco>
    ''')
    home = torch.zeros(1)
    actor = actor_for(model, {'home_q': home.tolist()})
    q = torch.zeros(3, 1)
    state = torch.cat((q, torch.full_like(q, .1)), dim=-1)
    p, rot, _, _ = actor.fk(q, jac=True)
    pose = torch.cat((p, rot), dim=-1)
    mode = torch.full((3,), 2)  # Joint goals exercise the relative joint velocity.
    tracked = torch.tensor([True, False, True])
    recipe = dict(disable_away=disable_away, command_slew=0., command_accel=0.)

    def reward(rows, tracking):
        return score(actor, state[rows], state[rows], q[rows], [q[rows], q[rows]],
                     q[rows]+.1, q[rows]+.25, pose[rows], pose[rows], mode[rows],
                     tracking, .02, recipe, home)

    batched = reward(slice(None), tracked)
    expected = torch.cat([reward(slice(i, i+1), flag) for i, flag in enumerate(tracked.tolist())])
    torch.testing.assert_close(batched, expected)
    if not disable_away:
        assert batched[0] < batched[1]


@pytest.mark.parametrize('substeps', (1, 3, 10, 20))
def test_fractional_delays_match_native_queue(substeps):
    delay = torch.arange(21)
    width = 1 + max(2, (20+substeps-1)//substeps)
    commands = torch.arange(width, dtype=torch.float32).requires_grad_()
    weights = delay_weights(delay, substeps, width)
    effective = weights @ commands
    torch.testing.assert_close(effective, torch.stack([
        torch.stack(applied_commands(commands[0], list(commands[1:]), d, substeps)).mean()
        for d in delay.tolist()
    ]))
    effective.sum().backward()
    assert commands.grad[0] > 0


def test_staggered_ages_and_n53_mode_schedule():
    rng = torch.Generator().manual_seed(71)
    age = staggered_ticks(2048, 300, 'cpu', rng)
    assert set(age.bincount().tolist()) == {6, 7}
    for step in (0, 1, 299, 300, 301):
        assert 6 <= int(((age+step) % 300 == 0).sum()) <= 7
    code = schedule(8000, 'cpu', rng, 300)
    modes = mode_at(code, torch.arange(300)[:, None])
    switches = (modes[1:] != modes[:-1]).sum(0)
    assert set(switches.tolist()) == {0, 1}
    assert .13 < switches.float().mean() < .17
    assert ((code[switches.bool()]//9 >= 80) & (code[switches.bool()]//9 <= 220)).all()
    torch.testing.assert_close(modes[0].bincount().float()/len(code), torch.tensor([.4, .3, .3]), atol=.02, rtol=0)


def test_replay_wrap_is_reset_free_and_env_stratified():
    replay = Replay(8, 'cpu')
    for t in range(19):
        tick = (t+torch.tensor([0, 3])) % 5
        replay.append(state=torch.full((2, 1), t), tick=tick, done=tick == 4, lane=torch.arange(2))
    rng = torch.Generator().manual_seed(13)
    window = replay.sample(512, 4, rng, 'state', 'tick', 'lane')
    assert window['state'].min() == 11 and window['state'].max() <= 18
    assert (window['state'].diff(dim=0) == 1).all() and (window['tick'].diff(dim=0) == 1).all()
    assert (window['lane'] == window['lane'][0]).all()
    assert .43 < float(window['lane'].float().mean()) < .57
    assert set(window['tick'][0].tolist()) == {0, 1}


@pytest.mark.parametrize('period,capacity', [(5, 8), (9, 19)])
def test_periodic_replay_matches_general_index(period, capacity):
    regular, periodic = Replay(capacity, 'cpu'), Replay(capacity, 'cpu', episode_ticks=period)
    for t in range(2*capacity+1):
        tick = (t+torch.arange(period)) % period
        row = dict(state=torch.full((period, 1), t), tick=tick, done=tick == period-1,
                   lane=torch.arange(period))
        for replay in (regular, periodic):
            replay.append(**row)
        for length in range(1, min(t+1, period, (capacity+1)//2)+1):
            if t+1 < 2*length-1:
                continue
            outputs = [replay.sample(32, length, torch.Generator().manual_seed(13), 'state', 'tick', 'lane')
                       for replay in (regular, periodic)]
            torch.testing.assert_close(*outputs, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA graphs')
def test_graphs_share_optimizer_state_and_preserve_rng():
    eager = torch.nn.Linear(4, 1, device='cuda')
    graphed = torch.nn.Linear(4, 1, device='cuda')
    graphed.load_state_dict(eager.state_dict())
    rngs = [torch.Generator(device='cuda').manual_seed(13) for _ in range(2)]

    def learner(model, rng):
        opts = build_optimizers(model, 2e-4)

        def update(batch):
            inputs = batch['x'] + torch.randn(batch['x'].shape, device='cuda', generator=rng)
            loss = model(inputs).square().mean()
            opts[0].zero_grad(set_to_none=True)
            loss.backward()
            opts[0].step()
            return loss.detach()

        return update

    eager_step, captured_step = (learner(model, rng) for model, rng in zip((eager, graphed), rngs, strict=True))
    short, long = CapturedUpdate(captured_step, rng=rngs[1]), CapturedUpdate(captured_step, rng=rngs[1])
    for i in range(8):
        for batch_size, graph in ((8, short), (8, short), (16, long)):
            batch = {'x': torch.full((batch_size, 4), float(i), device='cuda')}
            torch.testing.assert_close(eager_step(batch), graph(batch), atol=0, rtol=0)
    assert short.graph is not None and long.graph is not None
    torch.testing.assert_close(eager.state_dict(), graphed.state_dict(), atol=0, rtol=0)
    assert torch.equal(rngs[0].get_state(), rngs[1].get_state())


def test_world_model_uses_real_normalization_and_open_loop_weighted_loss():
    class LinearDynamics(torch.nn.Module):
        def forward(self, state, action, delay):
            return state + action + delay[:, None]

    replay = Replay(3, 'cpu')
    for t in range(3):
        replay.append(state=torch.full((1, 2), 100.*t), applied=torch.ones(1, 1),
                      next_state=torch.zeros(1, 2), done=torch.tensor([t == 2]), delay=torch.tensor([2]))
    loss, mse = fit_dynamics(LinearDynamics(), replay, 2, 3, torch.Generator().manual_seed(0), 2)
    torch.testing.assert_close(mse, torch.tensor([2., 4., 6.]).square().mean())
    torch.testing.assert_close(loss, .5*mse*(1/.1**2 + 1/3.14**2))

    wm = Dynamics(1, dt=.02)
    state = torch.tensor([[10., -20.], [12., -16.]])
    applied = torch.tensor([[-.02], [.02]], requires_grad=True)
    wm.update_normalization(state, applied)
    inputs = []
    wm.mlp[0].register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    delay = torch.tensor([.5, 1.])
    torch.testing.assert_close(wm(state, applied, delay), state)
    expected = torch.tensor([[-1/1.01, -2/2.01, -.02/.03], [1/1.01, 2/2.01, .02/.03]])
    torch.testing.assert_close(inputs[0][:, :3], expected)
    torch.testing.assert_close(inputs[0][:, -1], delay)
    (action_gradient,) = torch.autograd.grad(inputs[0][:, 2].sum(), applied)
    torch.testing.assert_close(action_gradient, torch.full_like(applied, 1/.03))
    with torch.no_grad():
        wm.mlp[-1].bias.copy_(torch.tensor([1., -2.]))
    torch.testing.assert_close(wm(state, applied, delay), state + torch.tensor([.02, -.04]))
    if hasattr(torch.optim, 'Muon'):
        adam, muon = build_optimizers(wm, 2e-4)
        assert type(adam) is torch.optim.Adam and type(muon) is torch.optim.Muon
        assert muon.param_groups[0]['params'][0] is wm.mlp[3].weight


def test_32_tick_imagination_replays_schedule_and_backpropagates(monkeypatch):
    class Actor(torch.nn.Module):
        masks = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]])

        def __init__(self):
            super().__init__()
            self.u = torch.nn.Parameter(torch.tensor(.1))
            self.modes = []

        def rollout(self, h, pose, q, mode):
            self.modes.append(int(mode[0]))
            return self.u.expand_as(q)

        def fk(self, q):
            return q.expand(-1, 3), q.new_zeros((len(q), 4))

    actor = Actor()
    state = torch.zeros(1, 1, 2)
    starts = dict(state=state, history=torch.zeros(1, 1, 16, 4), commands=torch.zeros(1, 1, 2, 1),
                  states=state[:, :, None], delay=torch.zeros(1, 1, dtype=torch.long),
                  sensor=torch.zeros(1, 1, dtype=torch.long), bias=torch.zeros(1, 1, 1),
                  case=torch.zeros(1, 1, dtype=torch.long), tick=torch.tensor([[70]]),
                  mode_code=torch.tensor([[9*80+3*2]]))
    qs = torch.zeros(1, 301, 1)
    refs = qs, qs, torch.zeros(1, 301, 7), torch.zeros(1, dtype=torch.long)
    calls = []

    def dynamics(x, applied, delay):
        calls.append(x)
        return x + applied

    monkeypatch.setattr('superreach.urdf.gpu_learn.score', lambda _, x, *args: x[:, 0])
    critic = torch.nn.Linear(16, 1)
    target = torch.nn.Linear(16, 1).requires_grad_(False)
    recipe = dict(horizon=ACTOR_HORIZON, ctrl_dt=.02, substeps=10, kq_smooth=0)
    rng = torch.Generator().manual_seed(0)
    loss, value, logs = imagine(actor, dynamics, critic, target, starts, refs, torch.zeros(1), recipe, rng)
    assert len(calls) == 32 and actor.modes == [0]*10 + [2]*22
    loss.backward()
    assert actor.u.grad is not None and abs(actor.u.grad) > 1
    value.backward()
    assert critic.weight.grad is not None
    original_grad = actor.u.grad.detach().clone()
    actor.zero_grad()
    rng_zero = torch.Generator().manual_seed(0)
    zero_loss, zero_value, zero_logs = imagine(actor, dynamics, critic, target, starts, refs, torch.zeros(1),
                                              dict(recipe, self_collision_fk_weight=0.), rng_zero)
    torch.testing.assert_close((zero_loss, zero_value, zero_logs), (loss, value, logs), rtol=0, atol=0)
    assert torch.equal(rng_zero.get_state(), rng.get_state())
    zero_loss.backward()
    torch.testing.assert_close(actor.u.grad, original_grad, rtol=0, atol=0)


def test_fk_shaping_uses_real_successor_and_masks_after_terminal(monkeypatch):
    class Actor:
        masks = torch.ones(3, 3)
        u = torch.tensor(.2, requires_grad=True)

        def rollout(self, h, pose, q, mode):
            return self.u.expand_as(q)

        def fk(self, q):
            return q.new_zeros((len(q), 3)), q.new_zeros((len(q), 4))

    class Clearance:
        nq = 1

        def penalty(self, q, margin):
            return (margin-q[..., 0]).relu().square()

    actor = Actor()
    state = torch.zeros(1, 1, 2)
    starts = dict(state=state, history=torch.zeros(1, 1, 16, 4), commands=torch.zeros(1, 1, 2, 1),
                  states=state[:, :, None], delay=torch.zeros(1, 1, dtype=torch.long),
                  sensor=torch.zeros(1, 1, dtype=torch.long), bias=torch.zeros(1, 1, 1),
                  case=torch.zeros(1, 1, dtype=torch.long), tick=torch.tensor([[1]]),
                  mode_code=torch.tensor([[27]]), next_state=torch.tensor([[[-.1, 0.]]]),
                  issued=torch.tensor([[[.9]]]))
    qs = torch.zeros(1, 3, 1)
    refs = qs, qs, torch.zeros(1, 3, 7), torch.zeros(1, dtype=torch.long)
    seen = []

    def score(_, x, old, issued, *args):
        seen.append((x, issued))
        return torch.zeros_like(x[:, 0])

    monkeypatch.setattr('superreach.urdf.gpu_learn.score', score)
    value = lambda x: x[..., :1]*0
    loss, critic, logs = imagine(actor, lambda x, cmd, delay: x + cmd, value, value, starts, refs,
                                 torch.zeros(1), dict(horizon=2, ctrl_dt=.02, substeps=10, kq_smooth=0,
                                 self_collision_fk_weight=100., self_collision_margin=.5),
                                 torch.Generator().manual_seed(0), Clearance())
    torch.testing.assert_close(loss, torch.tensor(.18))  # .02 * 100 * (.5-.2)^2; second step masked.
    torch.testing.assert_close(logs['fk_real_reward_rate'], torch.tensor(36.))
    torch.testing.assert_close(critic, .25*(torch.tensor(.18).square()+torch.tensor(.72).square()))
    torch.testing.assert_close(seen[-1], (starts['next_state'][0], starts['issued'][0]))
    loss.backward()
    torch.testing.assert_close(actor.u.grad, torch.tensor(-1.2))


def test_explicit_cuda_preflight_does_not_write_when_hidden(tmp_path):
    out = tmp_path/'run'
    result = subprocess.run([sys.executable, '-m', 'superreach.urdf', 'run-e2e', '--urdf', str(EXAMPLE),
                             '--output', str(out), '--device', 'cuda', '--updates', '1'],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    assert result.returncode == 2
    assert 'CUDA is unavailable' in result.stderr
    assert not out.exists()


@pytest.mark.parametrize('tracking', ({}, dict(tracking_reward='log-multiscale', tracking_log_scale=.006),
                                      dict(tracking_reward='linear-log', tracking_log_scale=.002,
                                           tracking_log_weight=3.)))
def test_cli_admits_cuda_config_without_importing_simulator(monkeypatch, tmp_path, tracking):
    api = object()
    calls = []

    def train_cuda(scene, out, data, **options):
        calls.append((scene, out, data, options))
        return dict(device='cuda', updates={'actor': 1}, checkpoint_sha256='test')

    monkeypatch.setattr('superreach.urdf.gpu_learn.simulation_api', lambda required: api)
    monkeypatch.setattr('superreach.urdf.gpu_learn.train_cuda', train_cuda)
    args = ['superreach.urdf', 'train', '--scene', str(tmp_path/'scene'), '--output', str(tmp_path/'train'),
            '--device', 'cuda', '--num-envs', '73', '--horizon', '12', '--updates', '1', '--seed', '9',
            '--wm-batch', '96', '--actor-batch', '192', '--lr-scale', '1.5',
            '--obs-delay', '2', '--action-delay', '40', '--no-disable-away', '--kq-smooth', '0',
            '--kq-sigma', '.003', '--command-slew', '-.12', '--command-accel', '-.0001', '--goal-source', 'online',
            '--self-collision-fk-weight', '600', '--self-collision-margin', '.04']
    args.extend(arg for k, v in tracking.items() for arg in ('--'+k.replace('_', '-'), str(v)))
    monkeypatch.setattr(sys, 'argv', args)
    assert cli.main() == 0
    assert calls == [(tmp_path/'scene', tmp_path/'train', None,
                      dict(api=api, num_envs=73, wm_batch=96, actor_batch=192, lr_scale=1.5,
                           horizon=12, updates=1, seed=9, obs_delay=2, action_delay=40.,
                           disable_away=False, kq_smooth=0., kq_sigma=.003, command_slew=-.12,
                           command_accel=-.0001, goal_source='online', self_collision_fk_weight=600.,
                           self_collision_margin=.04, **tracking))]


def test_cuda_reward_and_delay_defaults_match_n53():
    from inspect import signature

    from superreach.urdf.gpu_learn import train_cuda

    args = cli.parser().parse_args(['train', '--device', 'cuda', '--scene', 'scene', '--output', 'out'])
    bound = signature(train_cuda).bind_partial(args.scene, args.output, **{
        key: getattr(args, key) for key in ('action_delay', 'obs_delay', 'command_slew', 'command_accel', 'disable_away')
        if getattr(args, key) is not None
    })
    bound.apply_defaults()
    assert tuple(bound.arguments[k] for k in ('action_delay', 'obs_delay', 'command_slew', 'command_accel',
                                               'disable_away')) == (20., 1, -.10, 0., True)


@pytest.mark.parametrize('device,flag,value', [
    ('cuda', '--wm-batch', '0'), ('cuda', '--actor-batch', '-1'),
    ('cuda', '--lr-scale', '0'), ('cuda', '--lr-scale', '-0.5'),
    ('cuda', '--lr-scale', 'nan'), ('cuda', '--lr-scale', 'inf'),
    ('cpu', '--wm-batch', '512'), ('cpu', '--actor-batch', '1024'),
    ('cpu', '--lr-scale', '1.5'), ('auto', '--lr-scale', '1.5'),
    ('cpu', '--self-collision-fk-weight', '2'), ('cpu', '--self-collision-margin', 'nan'),
    ('cuda', '--self-collision-fk-weight', '-1'),
    ('auto', '--wm-batch', '512'),
])
def test_invalid_cuda_options_fail_before_writing(tmp_path, monkeypatch, capsys, device, flag, value):
    monkeypatch.setattr('superreach.urdf.gpu_learn.simulation_api',
                        lambda required: object() if required else None)
    out = tmp_path/'run'
    monkeypatch.setattr(sys, 'argv', ['superreach.urdf', 'run-e2e', '--urdf', str(EXAMPLE),
                                    '--output', str(out), '--device', device, flag, value])
    with pytest.raises(SystemExit, match='2'):
        cli.main()
    message = capsys.readouterr().err.splitlines()[-1]
    if flag.startswith('--self-collision') and value in ('nan', '-1'):
        assert 'FK clearance weight and margin must be finite and nonnegative' in message
    else:
        assert flag in message
    assert not out.exists()


@pytest.mark.parametrize('options', [dict(wm_batch=0), dict(actor_batch=-1),
                                     dict(lr_scale=0), dict(lr_scale=float('nan'))])
def test_train_cuda_rejects_invalid_options(tmp_path, options):
    from superreach.urdf.gpu_learn import train_cuda

    out = tmp_path/'train'
    with pytest.raises(ValueError, match='Invalid GPU training recipe'):
        train_cuda(tmp_path/'scene', out, goal_source='online', **options)
    assert not out.exists()


@pytest.mark.parametrize('tracking_reward', ['legacy', 'log-multiscale', 'linear-log'])
def test_native_cuda_plant_and_online_cli(tmp_path, monkeypatch, tracking_reward):
    custom_batches = tracking_reward != 'legacy'
    api = simulation_api(required=False)
    if api is None:
        pytest.skip('Requires CUDA and the GPU extra')
    scene = tmp_path/'scene'
    prepare(EXAMPLE, scene)
    model, spec = load_scene(scene)
    cpu = [Plant(model, spec, 1), Plant(model, spec, 2)]
    plant = BatchedPlant(model, spec, 2, torch.device('cuda:0'), api)
    q = torch.tensor([[.08]*model.nq, [-.08]*model.nq])
    delay = torch.tensor([5, 20], device='cuda')
    plant.reset(q.cuda())
    for i, world in enumerate(cpu):
        world.reset(q[i].numpy(), delay=int(delay[i]))
    queue = q.cuda()[:, None].repeat(1, 3, 1)
    for t in range(4):
        queue = torch.cat((q.cuda()[:, None] + .01*(t+1), queue[:, :-1]), dim=1)
        x = plant.step(queue, delay).cpu()
        expected = torch.cat([world.step(queue[i:i+1, 0].cpu()) for i, world in enumerate(cpu)])
        torch.testing.assert_close(x, expected, atol=2e-4, rtol=5e-4)
    plant.reset(q[:1].cuda(), torch.tensor([0], device='cuda'))
    torch.testing.assert_close(plant.state().cpu()[1], x[1])
    del plant

    out = tmp_path/'online'
    options = ['--wm-batch', '96', '--actor-batch', '192', '--lr-scale', '1.5',
               '--tracking-reward', tracking_reward] if custom_batches else []
    monkeypatch.setattr(sys, 'argv', ['superreach.urdf', 'run-e2e', '--device', 'cuda', '--num-envs', '8',
                                    '--urdf', str(EXAMPLE), '--output', str(out), '--goal-source', 'online',
                                    '--updates', '5', '--horizon', '3', '--episodes-per-suite', '1',
                                    '--ticks', '8', '--delays', '0', '--kq-smooth', '0', *options])
    assert cli.main() == 0
    assert not (out/'train_data').exists()
    status = json.loads((out/'train/status.json').read_text())
    assert status['phase'] == 'complete' and status['update'] == 5 and status['finite_gradients']
    assert status['runtime']['physics_cuda_graphs']
    training = json.loads((out/'train/training.json').read_text())
    assert training['updates'] == {'actor': 5, 'world_model': 275, 'critic': 5}
    assert training['real_transitions'] == 8*(63 + 4*(20+5))
    assert training['recipe']['replay_ticks'] == REPLAY_TICKS == 1000
    assert training['recipe']['clip_norm'] == 200 and training['recipe']['optimizer'] == 'Muon+Adam'
    recipe = training['recipe']
    assert recipe['horizon'] == 3 and recipe['wm_long_frames'] == 33
    assert recipe['wm_long_batch'] == 64
    assert (recipe['wm_batch'], recipe['actor_batch']) == ((96, 192) if custom_batches else (512, 1024))
    scale = 1.5 if custom_batches else 1.0
    assert recipe['actor_lr'] == pytest.approx([scale*5e-5, scale*5e-6])
    assert training['metrics'][0]['actor_lr'] == pytest.approx(scale*5e-5)
    if custom_batches:
        assert recipe['lr_scale'] == scale
        for name in ('wm_lr', 'critic_lr'):
            assert recipe[name] == pytest.approx(scale*2e-4)
            assert all(row[name] == recipe[name] for row in training['metrics'])
    else:
        assert not {'lr_scale', 'wm_lr', 'critic_lr'} & recipe.keys()
    assert sum(training['real_age_counts']) == training['real_transitions']
    assert all(training['real_age_counts']) and training['mode_switches'] > 0
    model, spec = load_scene(out/'scene')
    actor, payload = load_policy(model, spec, out/'train/actor.pt')
    assert torch.count_nonzero(actor.decoder[-1].weight) > 0
    assert payload['actor_updates'] == 5 and payload['lineage']['dataset'] is None
    tracking = dict(tracking_reward=tracking_reward, tracking_log_scale=.003) if custom_batches else {}
    if tracking_reward == 'linear-log':
        tracking['tracking_log_weight'] = 2.
    for fields in (recipe, status, training['lineage'], payload['lineage']):
        assert {k: v for k, v in fields.items() if k.startswith('tracking_')} == tracking
