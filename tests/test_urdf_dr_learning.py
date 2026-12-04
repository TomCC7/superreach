"""CPU conditioned WM/critic, history-only SysID, export ABI and payload-jump evaluation."""
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from superreach.actor import sysid_head
from superreach.urdf import learn
from superreach.urdf.dr import load_dr, preset
from superreach.urdf.data import generate
from superreach.urdf.deploy import evaluate, export, load_policy
from superreach.urdf.runtime import Plant, actor_for
from superreach.urdf.scene import load_scene, prepare, sha

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/'examples/simple_6dof_arm.urdf'
@pytest.fixture(scope='module')
def arm(tmp_path_factory):
    root = tmp_path_factory.mktemp('arm')
    prepare(EXAMPLE, root/'scene')
    generate(root/'scene', root/'train_data', 1, 16, .22, 13)
    generate(root/'scene', root/'eval_data', 1, 16, .22, 14)
    return root


@pytest.fixture
def treatment(arm):
    return load_dr(arm/'scene', preset('general-fixed-arm-v1'))


def public_base_module(name):
    """Compare against the pre-DR public base, not a staging-only Git object."""
    base = '42981684fa62d1f8dcfdcfa4483967d3a078e8ec'
    try:
        source = subprocess.run(['git', 'show', f'{base}:superreach/urdf/{name}.py'], cwd=ROOT, check=True,
                                capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('Pre-DR public base unavailable (full Git history required)')
    spec = importlib.util.spec_from_loader(f'superreach.urdf._public_base_{name}', loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = 'superreach.urdf'
    exec(compile(source, f'{base}:{name}.py', 'exec'), module.__dict__)
    return module


def test_history_latent_is_decoder_latent_and_abi_free(arm):
    model, spec = load_scene(arm/'scene')
    torch.manual_seed(3)
    actor = actor_for(model, spec).eval()
    h = torch.randn(4, 16, 3*model.nq+1)
    h[..., -1] = (torch.rand(4, 16) > .3).float()
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.05)
        z = actor.history_latent(h)
        assert z.shape == (4, 10)
        torch.testing.assert_close(z, actor.history_encoder(actor.history_features(h).flatten(1)), rtol=0, atol=0)
        # Rebuild rollout from the shared latent: identical bits, so the decoder consumes exactly this latent.
        q = h[:, -1, :model.nq]
        pose, mode = torch.cat(actor.fk(q), -1), torch.tensor([0, 1, 2, 0])
        feats = actor.history_features(h)
        dp, dr, dq, m = actor.features(h, pose, q, mode)
        cmd = torch.where(m[:, 2:3].bool(), actor.joint_encoder(dq), actor.eef_encoder(torch.cat((dp, dr, m[:, 1:2]), -1)))
        manual = actor.decoder(torch.cat((feats[:, -1, :actor.proprio], z, cmd), -1))
        torch.testing.assert_close(actor.rollout(h, pose, q, mode), manual, rtol=0, atol=0)
    assert not any('sysid' in k for k in actor.state_dict())
    assert [m.out_features for m in sysid_head(3) if isinstance(m, torch.nn.Linear)] == [64, 3]
    with pytest.raises(ValueError):
        sysid_head(0)


def test_nominal_train_eval_export_matches_public_base(arm, tmp_path):
    """No-DR training, shared native metrics, and export match the public base exactly."""
    old_learn, old_deploy = public_base_module('learn'), public_base_module('deploy')
    args = (arm/'scene',)
    kw = dict(updates=3, horizon=4, disable_away=True)
    new = learn.train(*args, tmp_path/'new', arm/'train_data', **kw)
    old = old_learn.train(*args, tmp_path/'old', arm/'train_data', **kw)
    assert new['checkpoint_sha256'] == old['checkpoint_sha256']
    assert json.loads((tmp_path/'new/training.json').read_text()) == json.loads((tmp_path/'old/training.json').read_text())
    assert not (tmp_path/'new/sysid_head.pt').exists() and 'dr' not in new
    e_new = evaluate(arm/'scene', arm/'eval_data', tmp_path/'new/actor.pt', tmp_path/'e_new.json', [10.])
    e_old = old_deploy.evaluate(arm/'scene', arm/'eval_data', tmp_path/'old/actor.pt', tmp_path/'e_old.json', [10.])
    # The public evaluator now adds contact/settling metrics. All original fields
    # must still match, including each rollout's identity and post-step scores.
    assert {k: e_new[k] for k in e_old if k != 'results'} == {k: v for k, v in e_old.items() if k != 'results'}
    assert [{k: row[k] for k in ref} for row, ref in zip(e_new['results'], e_old['results'], strict=True)] == e_old['results']
    x_new = export(arm/'scene', tmp_path/'new/actor.pt', tmp_path/'x_new')
    x_old = old_deploy.export(arm/'scene', tmp_path/'old/actor.pt', tmp_path/'x_old')
    assert x_new == x_old and not (tmp_path/'x_new/provenance.json').exists()


def test_rejects_invalid_sysid_before_output(arm, tmp_path, treatment):
    for kw, match in ((dict(sysid_weight=.01), 'requires --dr-profile'),
                      (dict(sysid_weight=float('nan'), dr=treatment), 'finite'),
                      (dict(sysid_weight=-1., dr=treatment), 'nonnegative')):
        with pytest.raises(ValueError, match=match):
            learn.train(arm/'scene', tmp_path/'out', arm/'train_data', updates=1, **kw)
    treatment.active_indices = ()
    with pytest.raises(ValueError, match='active'):
        learn.train(arm/'scene', tmp_path/'out', arm/'train_data', updates=1, dr=treatment, sysid_weight=.01)
    assert not (tmp_path/'out').exists()


def test_conditioned_cpu_training_sysid_and_export(arm, tmp_path, treatment):
    kw = dict(updates=6, horizon=4, disable_away=True, dr=treatment)
    on = learn.train(arm/'scene', tmp_path/'on', arm/'train_data', sysid_weight=.01, **kw)
    off = learn.train(arm/'scene', tmp_path/'off', arm/'train_data', sysid_weight=0., **kw)
    assert on['updates'] == off['updates'] == dict(actor=6, world_model=6, critic=6)
    active = treatment.active_indices.tolist()
    assert on['recipe']['sysid_weight'] == .01 and on['dr']['active_indices'] == active
    assert on['dr']['provenance'] == treatment.provenance and on['dr']['context_dim'] == treatment.context_dim
    # Truth varied across resets on the active columns and stayed constant on the inactive ones.
    lo, hi = np.array(on['dr']['theta_min']), np.array(on['dr']['theta_max'])
    assert on['dr']['resets'] > 1 and (hi[active] > lo[active]).any() and (hi[np.delete(np.arange(len(hi)), active)] == lo[np.delete(np.arange(len(lo)), active)]).all()
    m_on, m_off = on['metrics'], off['metrics']
    # Same physics, replay and initialization; at update 1 the only actor-loss difference is 0.01 × SysID MSE.
    assert m_on[0]['world_model_mse'] == m_off[0]['world_model_mse']
    assert m_on[0]['sysid_mse'] == m_off[0]['sysid_mse'] > 0
    assert m_on[0]['actor_loss']-m_off[0]['actor_loss'] == pytest.approx(.01*m_on[0]['sysid_mse'], rel=1e-4, abs=1e-7)
    assert all(np.isfinite(r['sysid_mse']) and len(r['sysid_column_mse']) == len(active) for r in m_on)
    assert all(r['actor_grad_sysid_head'] > 0 and r['actor_grad_history_encoder'] > 0 for r in m_on)
    assert all(r['actor_grad_sysid_head'] == 0 for r in m_off)  # weight 0: head is diagnostic only
    head_on = torch.load(tmp_path/'on/sysid_head.pt', weights_only=True)
    head_off = torch.load(tmp_path/'off/sysid_head.pt', weights_only=True)
    assert head_on['active_indices'] == active and sha(tmp_path/'on/sysid_head.pt') == on['dr']['sysid_head_sha256']
    assert any(not torch.equal(head_on['head'][k], head_off['head'][k]) for k in head_on['head'])
    # Inference checkpoint is unchanged in schema: strict reload, no SysID/truth state.
    model, spec = load_scene(arm/'scene')
    ckpt = torch.load(tmp_path/'on/actor.pt', weights_only=True)
    assert set(ckpt) == {'schema', 'lineage', 'actor', 'actor_updates'}
    assert set(ckpt['actor']) == set(actor_for(model, spec).state_dict())
    actor, _ = load_policy(model, spec, tmp_path/'on/actor.pt')
    # ONNX ABI identical to the nominal export; provenance lives in a separate sidecar.
    x = export(arm/'scene', tmp_path/'on/actor.pt', tmp_path/'x_on')
    nominal = learn.train(arm/'scene', tmp_path/'nominal', arm/'train_data', updates=1, horizon=2)
    y = export(arm/'scene', tmp_path/'nominal/actor.pt', tmp_path/'x_nominal')
    strip = lambda r: {k: v for k, v in r.items() if k not in ('onnx_sha256', 'checkpoint_sha256', 'actor_updates')}
    assert strip(x) == strip(y) and x['inputs']['history'] == ['batch', 16, 3*model.nq+1]
    prov = json.loads((tmp_path/'x_on/provenance.json').read_text())
    assert prov['dr']['sysid_weight'] == .01 and not prov['theta_input_in_onnx'] and not prov['sysid_head_in_onnx']
    ort = pytest.importorskip('onnxruntime')
    session = ort.InferenceSession(str(tmp_path/'x_on/actor.onnx'), providers=['CPUExecutionProvider'])
    assert [i.name for i in session.get_inputs()] == ['history', 'goal_pose', 'goal_q', 'mode']
    assert [o.name for o in session.get_outputs()] == ['issued_q']
    torch.manual_seed(0)
    h = torch.randn(3, 16, 3*model.nq+1)*.1
    h[..., -1] = 1
    q = h[:, -1, :model.nq]
    pose, mode = torch.cat(actor.fk(q), -1), torch.arange(3)
    with torch.no_grad():
        ref = actor.rollout(h, pose, q, mode).numpy()
    got, = session.run(None, dict(history=h.numpy(), goal_pose=pose.numpy(), goal_q=q.numpy(), mode=mode.numpy()))
    np.testing.assert_allclose(got, ref, atol=2e-5, rtol=1e-5)


def test_payload_eval_and_jump_stress(arm, tmp_path, treatment):
    learn.train(arm/'scene', tmp_path/'fit', arm/'train_data', updates=2, horizon=2, dr=treatment, sysid_weight=.01)
    ckpt = tmp_path/'fit/actor.pt'
    bad = dict(dr=None, payload_kg=1.)
    for kw, match in ((bad, 'require --dr-profile'),
                      (dict(dr=treatment, payload_kg=0., payload_switch_kg=2.), 'payload switch needs'),
                      (dict(dr=treatment, payload_kg=0., payload_switch_kg=2., payload_switch_tick=15), 'post-event'),
                      (dict(dr=treatment, payload_kg=0., payload_switch_kg=2., payload_switch_tick=0), 'positive integer'),
                      (dict(dr=treatment, payload_kg=-1.), 'nonnegative'),
                      (dict(dr=treatment, payload_kg=3.), 'Payload must')):
        with pytest.raises(ValueError, match=match):
            evaluate(arm/'scene', arm/'eval_data', ckpt, tmp_path/'bad.json', [0.], **kw)
    assert not (tmp_path/'bad.json').exists()
    fixed = evaluate(arm/'scene', arm/'eval_data', ckpt, tmp_path/'fixed.json', [0.], dr=treatment, payload_kg=0.)
    jump = evaluate(arm/'scene', arm/'eval_data', ckpt, tmp_path/'jump.json', [0.], dr=treatment, payload_kg=0.,
                    payload_switch_kg=2., payload_switch_tick=6)
    assert fixed['failures'] == jump['failures'] == 0 and fixed['cases'] == jump['cases'] == 9
    assert jump['dr']['payload_row'][0] == 0 and jump['dr']['payload_switch_row'][0] == 2
    assert jump['dr']['truth_passed_to_policy'] is False and jump['dr']['recovery']['consecutive_ticks'] == 10
    for a, b in zip(fixed['results'], jump['results'], strict=True):
        assert a['theta'] == b['theta'] and b['theta_after_switch'][0] > b['theta'][0]
        assert 'jump' not in a and len(b['torque_cap_ratio_peak']) == 6
        j = b['jump']
        assert j['event_tick'] == 6 and j['pre_event_ticks'] == 6 and j['post_event_ticks'] == 9
        assert j['recovery_censored'] == (j['recovery_s'] is None) == (j['censored_at_s'] is not None)
        assert j['recovery_band_mm'] == pytest.approx(j['pre_event_tcp_p95_mm']+1.)
        assert j['post_event_tail_1s_tcp_mean_mm'] is None  # 9 post ticks < 1 s horizon
        # Pre-event ticks are bitwise identical; the heavier load changes the dynamics afterwards.
        assert a['tcp_mean_mm'] != b['tcp_mean_mm']
    rows = [r for r in jump['by_delay_suite'] if r['cases']]
    assert all('jump_censored' in r for r in rows)
    trace = {}
    for name, kw in (('fixed', {}), ('jump', dict(payload_switch_kg=2., payload_switch_tick=6))):
        model, spec = load_scene(arm/'scene')
        plant = Plant(model, spec, 0, dr=treatment)
        plant.reset(np.zeros(6), delay=5, payload_row=treatment.row_for_kg(0.))
        states = []
        for tick in range(10):
            if kw and tick == kw['payload_switch_tick']:
                plant.switch_payload(treatment.row_for_kg(2.))
            states.append(plant.step(torch.full((1, 6), .1)))
        trace[name] = torch.cat(states)
    assert torch.equal(trace['fixed'][:6], trace['jump'][:6]) and not torch.equal(trace['fixed'][6:], trace['jump'][6:])
