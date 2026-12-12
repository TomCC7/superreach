"""Run native CPU physics, optimization, and checkpoint/ONNX reload."""
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest
import torch

from superreach.geometry import TCP
from superreach.urdf.data import load_bank
from superreach.urdf.deploy import load_policy
from superreach.urdf.runtime import Plant, actor_for, applied_commands, delay_steps
from superreach.urdf.scene import configuration, load_scene, prepare, sha

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/'examples/simple_6dof_arm.urdf'


def cli(*args):
    return subprocess.run([sys.executable, '-m', 'superreach.urdf', *map(str, args)], cwd=ROOT,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), check=True, capture_output=True, text=True)


def test_step_causality_and_validation(tmp_path):
    scene = tmp_path/'scene'
    prepare(EXAMPLE, scene)
    model, spec = load_scene(scene)
    assert [delay_steps(d, spec) for d in (0, 10, 20, 30, 40)] == [0, 5, 10, 15, 20]
    assert applied_commands(3, [2, 1], 15, 10) == [1]*5 + [2]*5
    assert applied_commands(3, [2, 1], 20, 10) == [1]*10
    plant = Plant(model, spec, 0)
    torch.testing.assert_close(torch.from_numpy(model.actuator_gainprm[:, 0]), torch.full((6,), 50., dtype=torch.float64))
    torch.testing.assert_close(torch.from_numpy(model.actuator_biasprm[:, 2]), torch.full((6,), -4., dtype=torch.float64))
    plant.reset(np.zeros(6), delay=5, obs_delay=1)
    reset = plant.state()
    assert plant.history[:, :, -1].sum() == 1
    issued = torch.full((1, 6), .14)
    x = plant.step(issued)
    assert not torch.equal(reset, x)
    torch.testing.assert_close(plant.mean_ctrl, issued/2)
    torch.testing.assert_close(plant.history[:, -1, :12], reset)
    torch.testing.assert_close(plant.history[:, -1, 12:18], issued)
    plant.step(-issued)
    torch.testing.assert_close(plant.history[:, -1, :12], x)
    assert plant.data.time == pytest.approx(.04)
    with pytest.raises(ValueError, match='integer multiple'):
        prepare(EXAMPLE, tmp_path/'bad', ctrl_dt=.021)
    with pytest.raises(ValueError, match='limits'):
        prepare(EXAMPLE, tmp_path/'bad-home', home=[2.]*6)
    with (scene/'scene.xml').open('a') as f:
        f.write(' ')
    with pytest.raises(ValueError, match='Scene asset mismatch'):
        load_scene(scene)


def test_prepare_explicit_contact_exclusion(tmp_path):
    urdf = tmp_path/'overlap.urdf'
    urdf.write_text(EXAMPLE.read_text().replace('xyz="0 0 0.10"', 'xyz="0 0 0"'))
    opts = ('prepare', '--urdf', urdf, '--output', tmp_path/'scene')
    with pytest.raises(subprocess.CalledProcessError, match='exit status 2') as exc:
        cli(*opts)
    assert 'Home configuration has a penetrating contact' in exc.value.stderr
    for bad in [('base', 'missing'), ('base', 'base'), ('link_1', 'base')]:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            cli(*opts, '--exclude-contact', 'base', 'link_1', '--exclude-contact', *bad)
        assert 'Invalid or duplicate contact exclusion' in exc.value.stderr
    cli(*opts, '--exclude-contact', 'base', 'link_1')
    model, _ = load_scene(tmp_path/'scene')
    assert model.nexclude == 1
    assert model.ngeom == 14  # No collision or visual geometry was removed.
    data = mj.MjData(model)
    assert configuration(model, data, np.zeros(6))


def test_full_cli_and_checkpoint(tmp_path):
    scene, train_data, eval_data, fit = (tmp_path/k for k in ('scene', 'train_data', 'eval_data', 'train'))
    cli('prepare', '--urdf', EXAMPLE, '--output', scene)
    for seed, path in enumerate((train_data, eval_data), 13):
        cli('generate-data', '--scene', scene, '--output', path, '--seed', seed, '--ticks', 16, '--cases-per-suite', 1)
    cli('train', '--scene', scene, '--dataset', train_data, '--output', fit, '--updates', 4, '--disable-away')
    plot, report = tmp_path/'delay.svg', tmp_path/'eval.json'
    cli('eval', '--scene', scene, '--dataset', eval_data, '--checkpoint', fit/'actor.pt', '--output', report, '--plot', plot)
    r = json.loads(report.read_text())
    t = json.loads((fit/'training.json').read_text())
    assert t['updates'] == dict(actor=4, world_model=4, critic=4)
    assert any(m['kq_raw'] > 0 for m in t['metrics'][1:])
    assert all(np.isfinite(m['actor_loss']) and m['actor_grad'] > 0 for m in t['metrics'])
    assert r['failures'] == 0 and r['cases'] == 45 and r['ticks'] == 45*15 and r['held_out_dataset']
    assert all(np.isfinite(row['tcp_p95_mm']) and np.isfinite(row['joint_jitter_rms_rad']) for row in r['results'])
    assert plot.read_text().startswith('<svg')
    assert r['checkpoint_sha256'] == t['checkpoint_sha256'] == sha(fit/'actor.pt')
    model, spec = load_scene(scene)
    actor, _ = load_policy(model, spec, fit/'actor.pt')
    assert torch.count_nonzero(actor.decoder[-1].weight) > 0  # initialized exactly zero
    bank, _ = load_bank(eval_data, spec)
    native = mj.MjData(model)
    fk = TCP(model)
    for _, q, dq, poses in bank:
        for frame, pose in zip(q, poses, strict=True):
            assert configuration(model, native, frame)
            p, rot, jac, jr = fk(torch.tensor(frame, dtype=torch.float64)[None], jac=True)
            np.testing.assert_allclose(p[0], pose[:3], atol=1e-6)
            assert abs(rot[0].numpy() @ pose[3:]) == pytest.approx(1., abs=1e-6)
            j0, j1 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mj.mj_jacSite(model, native, j0, j1, fk.site)
            np.testing.assert_allclose(jac[0], j0, atol=1e-9)
            np.testing.assert_allclose(jr[0], j1, atol=1e-9)
        assert (np.max(abs(dq), axis=0) <= np.array(spec['velocity'])+1e-6).all()
    wrong = tmp_path/'wrong'
    prepare(EXAMPLE, wrong, kp=25)
    wrong_model, wrong_spec = load_scene(wrong)
    with pytest.raises(ValueError, match='lineage'):
        load_policy(wrong_model, wrong_spec, fit/'actor.pt')
    with pytest.raises(ValueError, match='lineage'):
        load_bank(eval_data, wrong_spec)


@pytest.mark.parametrize('tracking', ({}, dict(tracking_reward='log-multiscale', tracking_log_scale=.003),
                                      dict(tracking_reward='linear-log', tracking_log_scale=.002,
                                           tracking_log_weight=3.)))
def test_online_runs_without_archive(tmp_path, tracking):
    flags = [arg for k, v in tracking.items() for arg in ('--'+k.replace('_', '-'), str(v))]
    out = tmp_path/'online'
    cli('run-e2e', '--urdf', EXAMPLE, '--output', out, '--goal-source', 'online', '--ticks', 16,
        '--updates', 2, '--cases-per-suite', 1, '--delays', 40, '--eval-obs-delay', 2, '--kq-smooth', 0, *flags)
    t = json.loads((out/'train/training.json').read_text())
    assert not (out/'train_data').exists() and t['lineage']['dataset'] is None
    assert t['training_episodes'] == dict(HOLD=1, STEP=0, TRACK=0)
    model, spec = load_scene(out/'scene')
    _, payload = load_policy(model, spec, out/'train/actor.pt')
    for fields in (t['recipe'], t['lineage'], payload['lineage']):
        assert {k: v for k, v in fields.items() if k.startswith('tracking_')} == tracking
    assert all(np.isfinite(row['actor_grad']) and row['actor_grad'] > 0 for row in t['metrics'])
    assert all('kq_raw' not in row for row in t['metrics'])
    report = json.loads((out/'eval.json').read_text())
    assert report['cases'] == 9 and report['failures'] == 0
    assert all(row['delay_substeps'] == 20 and row['observation_delay_frames'] == 2 for row in report['results'])


def test_pytorch_mask_contract(tmp_path):
    torch.manual_seed(8)
    scene = tmp_path/'scene'
    prepare(EXAMPLE, scene)
    model, spec = load_scene(scene)
    actor = actor_for(model, spec).eval()
    with torch.no_grad():
        actor.decoder[-1].weight.normal_(std=.03)
        h = torch.randn(3, 16, 19)*.1
        h[:, :, -1] = 1
        h[:, :4, -1] = 0
        q = torch.randn(3, 6)*.1
        pose = torch.cat(actor.fk(q), -1)
        modes = torch.arange(3)
        expected = actor.rollout(h, pose, q, modes)
        h[:, :4, :-1] = 4e6
        q[:2] = -2e6
        pose[1:, 3:] = 2e6
        torch.testing.assert_close(actor.rollout(h, pose, q, modes), expected, atol=0, rtol=0)
