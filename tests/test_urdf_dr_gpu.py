"""Physical-DR GPU seam: CPU contracts, plus optional native-vs-Warp CUDA parity."""
import copy
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import torch

from superreach.urdf.dr import load_dr, preset
from superreach.urdf.gpu_dr import NATIVE_ONLY, RecipeBank, context_groups, mount_truth
from superreach.urdf.gpu_learn import BatchedPlant, imagine, simulation_api, train_cuda
from superreach.urdf.gpu_mechanics import Dynamics, Replay, dynamics_loss, fit_dynamics, sample_dynamics
from superreach.urdf.runtime import Plant
from superreach.urdf.scene import load_scene, prepare

EXAMPLE = Path(__file__).resolve().parents[1]/'examples/simple_6dof_arm.urdf'
PANDA = Path(os.environ['SUPERREACH_TEST_PANDA_SCENE']) if os.environ.get('SUPERREACH_TEST_PANDA_SCENE') else None


@pytest.fixture(scope='module')
def arm(tmp_path_factory):
    scene = tmp_path_factory.mktemp('dr-gpu')/'scene'
    prepare(EXAMPLE, scene)
    model, spec = load_scene(scene)
    return scene, model, spec, load_dr((model, spec), preset('general-fixed-arm-v1'))


@pytest.fixture(scope='module')
def bank(arm):
    _, model, _, bind = arm
    return RecipeBank(model, bind, 48, 11)


def draws(bind, recipes, seed):
    anchors = torch.stack([bind.row_for_kg(kg) for kg in bind.provenance['anchors_kg']])
    rows, hw = bind.sample(bind.make_rngs(seed), recipes)
    return (torch.cat((anchors, rows)),
            torch.cat((bind.nominal_hardware.expand(len(anchors), -1), hw)))


def test_bank_rows_are_native_apply_bitwise(arm, bank):
    _, model, _, bind = arm
    rows, hw = draws(bind, 48, 11)
    assert len(bank) == len(rows) and bank.offset == len(bind.provenance['anchors_kg'])
    # The generic preset randomizes gains, so every raw field family is exercised.
    assert set(bank.raw) >= {'body_mass', 'body_ipos', 'body_inertia', 'dof_damping', 'dof_frictionloss',
                             'dof_armature', 'actuator_gainprm', 'actuator_biasprm'}
    assert set(bank.derived) >= {'body_subtreemass', 'body_invweight0', 'dof_invweight0', 'actuator_acc0'}
    assert 'dof_M0' in bank.native_only and not set(bank.fields) & NATIVE_ONLY
    assert bank.stats == ('meaninertia',)
    for i in (0, bank.offset-1, bank.offset, len(bank)-1):
        m = copy.deepcopy(model)
        bind.apply(m, mj.MjData(m), rows[i], hw[i])
        for name in bank.fields:
            np.testing.assert_array_equal(bank.host[name][i], getattr(m, name), err_msg=name)
        assert bank.host['stat.meaninertia'][i] == m.stat.meaninertia
        np.testing.assert_array_equal(bank.theta[i], bind.theta(rows[i:i+1], hw[i:i+1])[0].numpy())
        np.testing.assert_allclose(mount_truth(m, bind.mount_body), bind.raw_theta(rows[i:i+1], hw[i:i+1])[0, :10],
                                   rtol=0, atol=1e-12)
    # Row 0 (0 kg anchor, nominal hardware) is bitwise the compiled scene, derived constants included.
    for name in bank.fields:
        np.testing.assert_array_equal(bank.host[name][0], getattr(model, name), err_msg=name)
    assert bank.host['stat.meaninertia'][0] == model.stat.meaninertia
    assert bank.readback_error == dict(mount_truth=0., dof_passive=0.)
    assert bank.payload_kg[bank.offset-1] == bind.provenance['anchors_kg'][-1]
    assert RecipeBank(model, bind, 48, 11).sha256 == bank.sha256 != RecipeBank(model, bind, 48, 12).sha256


class Proxy:
    def __init__(self, bind, edit):
        self.bind, self.edit = bind, edit

    def __getattr__(self, name):
        return getattr(self.bind, name)

    def apply(self, model, scratch, row, hardware):
        self.bind.apply(model, scratch, row, hardware)
        self.edit(model)


@pytest.mark.parametrize('edit,error', [
    (lambda m: m.actuator_forcerange.__imul__(2), 'non-physical model fields'),
    (lambda m: m.geom_size.__imul__(1.01), 'non-physical model fields'),
    (lambda m: m.jnt_range.__imul__(.5), 'non-physical model fields'),
])
def test_bank_rejects_cap_geometry_and_limit_edits(arm, edit, error):
    _, model, _, bind = arm
    with pytest.raises(ValueError, match=error):
        RecipeBank(model, Proxy(bind, edit), 4, 0)


def test_bank_detects_readback_disagreement(arm):
    _, model, _, bind = arm

    def heavier(m):
        m.body_mass[bind.mount_body] += 1e-3
        mj.mj_setConst(m, mj.MjData(m))

    with pytest.raises(RuntimeError, match='Native readback disagrees'):
        RecipeBank(model, Proxy(bind, heavier), 4, 0)


def lane_views(bank, worlds):
    return {name: torch.as_tensor(np.repeat(np.asarray(bank.nominal[name], dtype=np.float32)[None], worlds, 0)).clone()
            for name in bank.rows}


def test_reset_gather_is_lane_local_and_uses_its_own_rng(bank):
    bank.to('cpu')
    views = lane_views(bank, 5)
    before = {k: v.clone() for k, v in views.items()}
    main, dr_rng = torch.Generator().manual_seed(3), torch.Generator().manual_seed(4)
    main_state = main.get_state()
    recipe = bank.sample(2, dr_rng)
    assert ((recipe >= bank.offset) & (recipe < len(bank))).all()
    ids = torch.tensor([1, 3])
    bank.write(views, recipe, ids)
    for name, view in views.items():
        torch.testing.assert_close(view[ids], bank.rows[name][recipe].reshape(view[ids].shape), rtol=0, atol=0)
        for lane in (0, 2, 4):  # Unselected live lanes stay bitwise untouched.
            assert torch.equal(view[lane], before[name][lane]), name
    assert torch.equal(main.get_state(), main_state)
    after = {k: v.clone() for k, v in views.items()}
    bank.write(views, recipe[:0], ids[:0])  # Empty reset is a no-op.
    assert all(torch.equal(views[k], after[k]) for k in views)
    every = torch.tensor([0, bank.offset-1, bank.offset, bank.offset+1, len(bank)-1])
    bank.write(views, every)
    assert float(bank.readback(views, every)) == 0
    views['body_mass'][2, 1] += 1
    assert float(bank.readback(views, every)) == pytest.approx(1, abs=1e-5)
    # Uniform over the sampled region only; anchors are never drawn.
    drawn = bank.sample(20000, torch.Generator().manual_seed(0))
    assert int(drawn.min()) == bank.offset and int(drawn.max()) == len(bank)-1


def test_context_groups_cover_active_columns(arm, bank):
    groups = context_groups(arm[3].context_names, bank.active)
    covered = torch.cat(list(groups.values())).sort().values
    assert torch.equal(covered, torch.arange(len(bank.active)))
    assert set(groups) == {'mount_mass', 'mount_com', 'mount_inertia', 'link_mass', 'link_com', 'link_inertia',
                           'damping', 'frictionloss', 'armature', 'kp', 'kv'}


def test_conditioned_world_model_contract():
    torch.manual_seed(0)
    nominal = Dynamics(2, .02)
    torch.manual_seed(0)
    same = Dynamics(2, .02, 0)
    torch.testing.assert_close(nominal.state_dict(), same.state_dict(), rtol=0, atol=0)
    wm = Dynamics(2, .02, 3)
    assert wm.mlp[0].in_features == 3*2+1+3
    state, applied, delay = torch.zeros(4, 4), torch.zeros(4, 2, requires_grad=True), torch.zeros(4)
    with pytest.raises(ValueError, match='3 physical context'):
        wm(state, applied, delay)
    with pytest.raises(ValueError, match='0 physical context'):
        nominal(state, applied, delay, torch.zeros(4, 3))
    torch.nn.init.normal_(wm.mlp[-1].weight)
    a, b = wm(state, applied, delay, torch.zeros(4, 3)), wm(state, applied, delay, torch.ones(4, 3))
    assert not torch.allclose(a, b)
    (grad,) = torch.autograd.grad(b.sum(), applied)
    assert grad.abs().sum() > 0


def test_replay_context_lookup_is_per_transition_and_rng_neutral():
    # Lanes reset every 5 ticks with a new recipe; windows may wrap the ring buffer.
    replay = Replay(12, 'cpu', episode_ticks=5)
    table = torch.arange(40, dtype=torch.float32)[:, None].repeat(1, 3)*torch.tensor([1., -1., .5])
    for t in range(31):
        tick = (t+torch.tensor([0, 2])) % 5
        generation = (t+torch.tensor([0, 2]))//5
        replay.append(state=torch.full((2, 2), float(t)), applied=torch.zeros(2, 1), next_state=torch.zeros(2, 2),
                      delay=torch.zeros(2, dtype=torch.long), tick=tick, done=tick == 4,
                      recipe=generation*2 + torch.arange(2))
    plain_rng, rng = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    plain = sample_dynamics(replay, 256, 4, plain_rng)
    real = sample_dynamics(replay, 256, 4, rng, contexts=table)
    assert torch.equal(rng.get_state(), plain_rng.get_state())  # The lookup draws nothing.
    for key in plain:
        assert torch.equal(plain[key], real[key])
    t = real['state'][..., 0].long()
    lane = (real['theta'][0, :, 0].long() % 2)
    expected = table[((t + 2*lane)//5)*2 + lane]
    assert torch.equal(real['theta'], expected)
    assert (real['theta'] == real['theta'][:1]).all()  # Reset-free windows hold one episode's theta.
    slow = sample_dynamics(replay, 8, 4, torch.Generator().manual_seed(1), True, table)
    assert slow['theta'].shape == (4, 8, 3)

    class Shift(torch.nn.Module):
        def forward(self, x, applied, delay, theta=None):
            return x + theta[:, :1]

    # Step t uses its own transition's theta: errors 1 then 1+2=3 on both q and dq.
    loss, mse = dynamics_loss(Shift(), dict(state=torch.zeros(2, 1, 2), applied=torch.zeros(2, 1, 1),
                                            next_state=torch.zeros(2, 1, 2), delay=torch.zeros(2, 1),
                                            theta=torch.tensor([[[1.]], [[2.]]])), 1)
    torch.testing.assert_close(mse, torch.tensor(5.))
    # The public wrapper forwards the context table: same windows, different theta -> different loss.
    same = [fit_dynamics(Shift(), replay, 8, 3, torch.Generator().manual_seed(2), 10, contexts=c)[1]
            for c in (table, table, table+1)]
    assert torch.equal(same[0], same[1]) and not torch.equal(same[0], same[2])


class HistoryActor(torch.nn.Module):
    masks = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]])

    def __init__(self):
        super().__init__()
        self.u = torch.nn.Parameter(torch.tensor(.1))
        self.history_encoder = torch.nn.Linear(16*4, 10)

    def rollout(self, h, pose, q, mode):
        return self.u.expand_as(q)

    def history_latent(self, h):
        return self.history_encoder(h.flatten(1))

    def fk(self, q):
        return q.expand(-1, 3), q.new_zeros((len(q), 4))


def starts_for(theta, lanes=2):
    state = torch.zeros(1, lanes, 2)
    return dict(state=state, history=torch.linspace(-1, 1, lanes*64).reshape(1, lanes, 16, 4),
                commands=torch.zeros(1, lanes, 2, 1), states=state[:, :, None],
                delay=torch.zeros(1, lanes, dtype=torch.long), sensor=torch.zeros(1, lanes, dtype=torch.long),
                bias=torch.zeros(1, lanes, 1), case=torch.zeros(1, lanes, dtype=torch.long),
                tick=torch.full((1, lanes), 1), mode_code=torch.full((1, lanes), 27),
                next_state=torch.full((1, lanes, 2), .1), issued=torch.full((1, lanes, 1), .2), theta=theta[None])


def run_imagine(monkeypatch, theta, sysid=None, clearance=None, seen=None):
    monkeypatch.setattr('superreach.urdf.gpu_learn.score', lambda _, x, *args: x[:, 0])
    torch.manual_seed(0)
    actor = HistoryActor()
    critic = torch.nn.Linear(16+theta.shape[-1], 1)
    target = torch.nn.Linear(16+theta.shape[-1], 1).requires_grad_(False)
    if seen is not None:
        target.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    calls = []

    def wm(x, applied, delay, *context):
        calls.append(context)
        return x + applied + .01*context[0].sum(-1, keepdim=True)

    qs = torch.zeros(1, 6, 1)
    refs = qs, qs, torch.zeros(1, 6, 7), torch.zeros(1, dtype=torch.long)
    recipe = dict(horizon=3, ctrl_dt=.02, substeps=10, kq_smooth=0, self_collision_fk_weight=1.,
                  self_collision_margin=.5)
    rng = torch.Generator().manual_seed(0)
    out = imagine(actor, wm, critic, target, starts_for(theta), refs, torch.zeros(1), recipe, rng, clearance, sysid)
    return actor, calls, out, rng


class Clearance:
    nq = 1

    def penalty(self, q, margin):
        return (margin-q[..., 0]).relu().square()


def test_imagination_conditions_wm_critic_and_real_td_on_theta(monkeypatch):
    theta = torch.tensor([[.5, -1., 2.], [0., .25, -.5]])
    seen = []
    _, calls, (loss, critic_loss, logs), _ = run_imagine(monkeypatch, theta, clearance=Clearance(), seen=seen)
    assert len(calls) == 3 and all(torch.equal(c[0], theta) for c in calls)
    # Bootstrap, GAE targets and the real-successor TD all see the same episode theta.
    assert len(seen) == 3 and all(torch.equal(x[..., -3:], theta.expand_as(x[..., -3:])) for x in seen)
    _, _, (other, other_critic, _), _ = run_imagine(monkeypatch, theta+1, clearance=Clearance())
    assert not torch.equal(loss, other) and not torch.equal(critic_loss, other_critic)


def test_history_only_sysid_aux(monkeypatch):
    theta = torch.tensor([[.5, -1., 2.], [0., .25, -.5]], requires_grad=True)
    _, _, (base, base_critic, _), base_rng = run_imagine(monkeypatch, theta)

    def sysid(weight):
        torch.manual_seed(1)
        return dict(head=torch.nn.Linear(10, 2), active=torch.tensor([0, 2]), weight=weight,
                    groups={'a': torch.tensor([0]), 'b': torch.tensor([1])}, scale=torch.tensor([2., 3.]))

    control = sysid(0.)
    actor0, _, (loss0, critic0, logs0), rng0 = run_imagine(monkeypatch, theta, control)
    # Weight zero: identical objective, critic loss and RNG stream; aux logged only.
    assert torch.equal(loss0, base) and torch.equal(critic0, base_critic)
    assert torch.equal(rng0.get_state(), base_rng.get_state())
    loss0.backward()
    assert all(p.grad is None for p in control['head'].parameters())

    treated = sysid(.5)
    actor, _, (loss, _, logs), _ = run_imagine(monkeypatch, theta, treated)
    residual = treated['head'](actor.history_latent(starts_for(theta)['history'][0])) - theta[:, [0, 2]]
    torch.testing.assert_close(logs['sysid_mse'], residual.square().mean().detach())
    torch.testing.assert_close(loss - base, .5*logs['sysid_mse'])
    torch.testing.assert_close(logs['sysid_rms_b'], (residual[:, 1].square()*9).mean().sqrt().detach())
    # The SysID target is detached: theta gradients come only from the WM/critic path.
    (with_aux,) = torch.autograd.grad(loss, theta, retain_graph=True)
    (without,) = torch.autograd.grad(base, theta)
    torch.testing.assert_close(with_aux, without, rtol=0, atol=0)
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in treated['head'].parameters())
    assert actor.history_encoder.weight.grad.abs().sum() > 0
    assert list(logs)[:2] == ['imagined_return', 'sysid_mse'] and logs0.keys() == logs.keys()


@pytest.mark.parametrize('sysid_weight', [0., .01])
def test_fk_real_td_is_independent_of_sysid_weight(monkeypatch, sysid_weight):
    theta = torch.tensor([[.5, -1., 2.], [0., .25, -.5]])
    clearance = Clearance()
    _, _, (base_loss, base_critic, base_logs), _ = run_imagine(monkeypatch, theta, clearance=clearance)
    sysid = dict(head=torch.nn.Linear(10, 2), active=torch.tensor([0, 2]), weight=sysid_weight,
                 groups={}, scale=torch.ones(2))
    _, _, (loss, critic, logs), _ = run_imagine(monkeypatch, theta, sysid=sysid, clearance=clearance)

    # The real successor has q=.1, so FK weight 1 and margin .5 give a nonzero rate of .16.
    torch.testing.assert_close(logs['fk_real_reward_rate'], torch.tensor(.16))
    torch.testing.assert_close(logs['fk_real_reward_rate'], base_logs['fk_real_reward_rate'], rtol=0, atol=0)
    torch.testing.assert_close(critic, base_critic, rtol=0, atol=0)
    assert logs['sysid_mse'] > 0
    torch.testing.assert_close(loss, base_loss + sysid_weight*logs['sysid_mse'], rtol=0, atol=0)


def test_train_cuda_rejects_sysid_without_profile(tmp_path):
    for options in (dict(sysid_weight=.01), dict(sysid_weight=float('nan')), dict(sysid_weight=-1.),
                    dict(dr='profile.json', dr_recipes=0)):
        out = tmp_path/'train'
        with pytest.raises(ValueError, match='sysid-weight|dr_recipes'):
            train_cuda(tmp_path/'scene', out, goal_source='online', **options)
        assert not out.exists()


@pytest.mark.skipif(PANDA is None, reason='Set SUPERREACH_TEST_PANDA_SCENE to the pinned Panda fixture')
def test_panda_tight_bank_and_positive_passive_draws():
    model, spec = load_scene(PANDA)
    bind = load_dr((model, spec), preset('panda-tight-v1'))
    bank = RecipeBank(model, bind, 64, 3)
    assert bank.context_dim == 80 and bank.readback_error == dict(mount_truth=0., dof_passive=0.)
    assert 'actuator_gainprm' not in bank.raw and 'actuator_biasprm' not in bank.raw  # Gains fixed.
    sampled = slice(bank.offset, None)
    friction, armature = bank.host['dof_frictionloss'][sampled], bank.host['dof_armature'][sampled]
    nominal = bank.nominal_hardware[sampled]
    assert nominal.any() and (~nominal).any()
    # Compiled Panda friction/armature are zero; non-nominal draws are strictly positive.
    assert (friction[~nominal] > 0).all() and (armature[~nominal] > 0).all()
    assert (friction[nominal] == 0).all() and (armature[nominal] == 0).all()
    heavy = copy.deepcopy(model)
    bind.apply(heavy, mj.MjData(heavy), bind.row_for_kg(3.), bind.nominal_hardware)
    assert mount_truth(heavy, bind.mount_body)[0] == model.body_mass[bind.mount_body] + 3.
    np.testing.assert_array_equal(bank.host['body_mass'][bank.offset-1], heavy.body_mass)


# ----------------------------- optional native CUDA ------------------------------

def cuda_api():
    api = simulation_api(required=False)
    if api is None:
        pytest.skip('Requires CUDA and the GPU extra')
    return api


def test_native_cuda_heterogeneous_lanes_match_native_plants(arm):
    api = cuda_api()
    import mujoco_warp as mjwarp

    _, model, spec, bind = arm
    bank = RecipeBank(model, bind, 16, 5).to('cuda')
    plant = BatchedPlant(model, spec, 3, torch.device('cuda:0'), api, bank)
    recipe = torch.tensor([0, bank.offset-1, bank.offset+3], device='cuda')
    rows, hw = draws(bind, 16, 5)
    q = torch.tensor([[.08]*model.nq, [-.08]*model.nq, [.03]*model.nq])
    delay = torch.tensor([5, 20, 0], device='cuda')
    plant.reset(q.cuda(), recipe=recipe)
    assert float(bank.readback(plant.fields, recipe)) == 0
    natives = []
    for i, r in enumerate(recipe.tolist()):
        m = copy.deepcopy(model)
        bind.apply(m, mj.MjData(m), rows[r], hw[r])
        world = Plant(m, spec, i)
        world.reset(q[i].numpy(), delay=int(delay[i]))
        natives.append(world)
    queue = q.cuda()[:, None].repeat(1, 3, 1)
    for t in range(6):
        queue = torch.cat((q.cuda()[:, None] + .02*(t+1), queue[:, :-1]), dim=1)
        x = plant.step(queue, delay).cpu()
        expected = torch.cat([w.step(queue[i:i+1, 0].cpu()) for i, w in enumerate(natives)])
        torch.testing.assert_close(x, expected, atol=2e-4, rtol=5e-4)
    witness = plant.constraint_witness().cpu()
    assert witness[0] <= plant.njmax and witness[1] > 0  # Friction rows exist although nominal friction is 0.
    # Partial reset: lane 1 gets a new recipe; lanes 0/2 keep their model rows and live state.
    saved = {k: v.clone() for k, v in plant.fields.items()}
    live = plant.state().clone()
    plant.reset(q[1:2].cuda(), torch.tensor([1], device='cuda'), recipe[2:3])
    for name, view in plant.fields.items():
        assert torch.equal(view[[0, 2]], saved[name][[0, 2]]), name
    assert torch.equal(plant.state()[[0, 2]], live[[0, 2]])
    # Warp's own set_const on the gathered raw rows reproduces the native derived rows.
    derived = {k: v.clone() for k, v in plant.fields.items() if k not in bank.raw}
    scratch = mjwarp.put_data(model, mj.MjData(model), nworld=3)
    mjwarp.set_const(plant.sim.wp_model, scratch)
    for name, before in derived.items():
        torch.testing.assert_close(plant.fields[name], before, atol=1e-5, rtol=1e-4, msg=name)


def test_native_cuda_dr_training_smoke(arm, tmp_path):
    cuda_api()
    from superreach.urdf.deploy import load_policy

    scene, model, spec, _ = arm
    out = tmp_path/'train'
    result = train_cuda(scene, out, goal_source='online', updates=5, horizon=3, num_envs=8, kq_smooth=0.,
                        dr=preset('general-fixed-arm-v1'), sysid_weight=.01, dr_recipes=64)
    assert result['updates'] == {'actor': 5, 'world_model': 275, 'critic': 5}
    assert result['runtime']['physics_cuda_graphs'] and result['runtime']['learner_cuda_graphs']
    dr = result['dr']
    assert dr['final_lane_readback_max_abs'] == 0 and dr['max_nefc'] <= dr['njmax']
    assert dr['recipes_used'] > 1 and dr['max_frictionloss_rows'] > 0
    assert all(row['sysid_grad_head'] > 0 and row['sysid_grad_history_encoder'] > 0 for row in result['metrics'])
    assert (out/'sysid_head.pt').exists()
    actor, payload = load_policy(model, spec, out/'actor.pt')
    assert not any('sysid' in key or 'head' in key for key in payload['actor'])
    assert json.loads((out/'status.json').read_text())['phase'] == 'complete'
