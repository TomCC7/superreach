import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from superreach import cli
from superreach.urdf import gpu_learn


@pytest.mark.parametrize('quick,count,held_out,ticks', [(False, 5334, 64, 301), (True, 32, 4, 101)])
def test_prep_metal_defaults(tmp_path, monkeypatch, quick, count, held_out, ticks):
    monkeypatch.chdir(tmp_path)
    run = Path('runs/metal-arm')
    assets = run / 'assets/metal'
    urdf = assets / 'metal_ros2/src/metal_description/urdf/metal_no_gripper.urdf'
    urdf.parent.mkdir(parents=True)
    urdf.touch()
    git = Mock(side_effect=AssertionError('Cached robot must not be fetched again'))
    monkeypatch.setattr(cli.subprocess, 'run', git)
    prepare = Mock(side_effect=lambda urdf, dest, **kw: dest.mkdir())
    generate = Mock(side_effect=lambda scene, dest, *args: dest.mkdir())
    monkeypatch.setattr(cli.scene, 'prepare', prepare)
    monkeypatch.setattr(cli.data, 'generate', generate)
    monkeypatch.setattr(cli, '_bind_profile', lambda scene, path: path.touch())

    cli.prep(['--quick'] if quick else [])

    staged = prepare.call_args.args[1].parent
    prepare.assert_called_once_with(urdf, staged / 'scene', ee='link6', home=(0, -1.05, 1.45, -.4, 0, 0),
                                    kp=(300, 500, 500, 400, 25, 20), kd=(5, 5, 5, 4, .2, .2),
                                    exclude_contact=(('base_link', 'link1'),),
                                    package_root=assets / 'metal_ros2/src', drop_visual_meshes=False)
    assert generate.call_args_list == [call(staged / 'scene', staged / 'train-bank', count, ticks, .8, 20261118),
                                      call(staged / 'scene', staged / 'eval-bank', held_out, ticks, .8, 20261119)]
    assert (run / 'dr-profile.json').is_file()
    assert not staged.exists()
    git.assert_not_called()


def test_prep_custom_binds_real_scene_and_catalog(tmp_path, monkeypatch):
    urdf = Path(__file__).resolve().parents[1] / 'examples/simple_6dof_arm.urdf'
    run = tmp_path / 'custom arm'
    monkeypatch.setattr(cli, '_metal_assets', Mock(side_effect=AssertionError('Custom URDF must not use Metal assets')))
    cli.prep(['--urdf', str(urdf), '--out', str(run), '--quick'])

    _, spec = cli.scene.load_scene(run / 'scene')
    profile = json.loads((run / 'dr-profile.json').read_text())
    dr = cli.dr.load_dr(run / 'scene', run / 'dr-profile.json')
    assert spec['ctrl_dt'] == .02 and spec['kp'] == [50.] * 6
    assert profile['binding']['scene_digest'] == cli.scene.digest(spec)
    assert profile['payload']['max_kg'] == 3 and dr.row_for_kg(3)[0] == 3
    assert profile['payload']['catalog_sha256'] == dr.catalog_sha256
    assert json.loads((run / 'train-bank/dataset.json').read_text())['counts'] == dict(HOLD=32, STEP=32, TRACK=32)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Path('runs/metal-arm')
    for path in ('train-bank/dataset.json', 'eval-bank/dataset.json', 'dr-profile.json'):
        dest = run / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch()
    return run


@pytest.mark.parametrize('args,updates,envs,wm,actor,lr,seed', [
    ([], 20000, 4096, 1024, 2048, 2., 20261118),
    (['--quick'], 128, 64, 64, 128, 1., 20261118),
    (['--quick', '--updates', '7', '--num-envs', '12', '--seed', '31'], 7, 12, 64, 128, 1., 31),
])
def test_train_cuda_recipe(prepared, monkeypatch, args, updates, envs, wm, actor, lr, seed):
    profile = object()
    bind, fit = Mock(return_value=profile), Mock()
    monkeypatch.setattr(cli.dr, 'load_dr', bind)
    monkeypatch.setattr(gpu_learn, 'train_cuda', fit)
    cli.train(args)
    bind.assert_called_once_with(prepared / 'scene', prepared / 'dr-profile.json')
    fit.assert_called_once_with(prepared / 'scene', prepared / 'train', prepared / 'train-bank', dr=profile,
                                updates=updates, horizon=32, num_envs=envs, wm_batch=wm, actor_batch=actor,
                                lr_scale=lr, seed=seed, action_delay=40, obs_delay=1, kq_smooth=.01,
                                kq_sigma=.0025, command_slew=-.10, command_accel=0, disable_away=True,
                                sysid_weight=.01, tracking_reward='linear-log', tracking_log_weight=2.,
                                tracking_log_scale=.003)


def test_train_cpu(prepared, monkeypatch):
    fit = Mock()
    monkeypatch.setattr(cli.learn, 'train', fit)
    monkeypatch.setattr(cli.dr, 'load_dr', Mock())
    run = prepared.rename('my arm')
    cli.train(['--run', str(run), '--device', 'cpu', '--quick', '--updates', '2'])
    assert fit.call_args.args == (run / 'scene', run / 'train', run / 'train-bank')
    assert fit.call_args.kwargs['updates'] == 2
    assert not fit.call_args.kwargs.keys() & {'num_envs', 'wm_batch', 'actor_batch', 'lr_scale'}


def test_evaluate_and_export(prepared, monkeypatch):
    checkpoint = prepared / 'train/actor.pt'
    checkpoint.parent.mkdir()
    checkpoint.touch()
    profile = SimpleNamespace(config={'payload': {'max_kg': 2.5}})
    summary = dict(failures=1, cases=108)
    evaluate, plot, export = Mock(return_value=summary), Mock(), Mock()
    monkeypatch.setattr(cli.dr, 'load_dr', Mock(return_value=profile))
    monkeypatch.setattr(cli.deploy, 'evaluate', evaluate)
    monkeypatch.setattr(cli.deploy, 'write_plot', plot)
    monkeypatch.setattr(cli.deploy, 'export', export)
    cli.evaluate([])
    cli.export([])
    common = (prepared / 'scene', prepared / 'eval-bank', checkpoint)
    assert evaluate.call_args_list == [call(*common, prepared / 'eval.json', [0., 20., 40.]),
                                       call(*common, prepared / 'eval-2.5kg.json', [0., 20., 40.],
                                            dr=profile, payload_kg=2.5)]
    plot.assert_called_once_with(summary, prepared / 'delay.svg')
    export.assert_called_once_with(prepared / 'scene', checkpoint, prepared / 'export')


def test_eval_before_train_is_actionable(tmp_path, capsys):
    with pytest.raises(SystemExit, match='2'):
        cli.evaluate(['--run', str(tmp_path)])
    assert 'run train for this run first' in capsys.readouterr().err
