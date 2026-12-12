"""Quickstart commands for a complete URDF-to-ONNX run."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree.ElementTree import ParseError

from .urdf import data, deploy, dr, learn, scene

DEFAULT_RUN = Path('runs/metal-arm')
DEFAULT_SEED = 20261118
METAL_REPO = 'https://github.com/makermods-robotics/metal-python-ros.git'
METAL_REV = 'bccf3c82a21453a7b1784a94966456e16ff0f008'
METAL_PACKAGES = Path('metal_ros2/src')
METAL_URDF = METAL_PACKAGES / 'metal_description/urdf/metal_no_gripper.urdf'
METAL_DEFAULTS = dict(ee='link6', home=(0, -1.05, 1.45, -.4, 0, 0),
                      kp=(300, 500, 500, 400, 25, 20), kd=(5, 5, 5, 4, .2, .2),
                      exclude_contact=(('base_link', 'link1'),))
TRAIN_RECIPE = dict(horizon=32, action_delay=40, obs_delay=1, kq_smooth=.01, kq_sigma=.0025,
                    command_slew=-.10, command_accel=0, disable_away=True, sysid_weight=.01,
                    tracking_reward='linear-log', tracking_log_weight=2., tracking_log_scale=.003)


def _metal_assets(assets):
    target = assets / 'metal'
    if (target / METAL_URDF).is_file():
        return target
    _new_outputs(target)
    assets.mkdir(parents=True, exist_ok=True)
    print('Fetching the pinned MakerMods Metal Arm URDF and meshes.', flush=True)
    with TemporaryDirectory(prefix='.fetch-', dir=assets) as tmp:
        repo = Path(tmp) / 'metal'
        subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'fetch', '--quiet', '--depth', '1', METAL_REPO, METAL_REV], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', '--quiet', '--detach', METAL_REV], check=True)
        if not (repo / METAL_URDF).is_file():
            raise ValueError(f'Pinned MakerMods revision does not contain {METAL_URDF}')
        repo.rename(target)
    return target


def _bind_profile(scene_dir, path):
    model, spec = scene.load_scene(scene_dir)
    profile = json.loads(dr.preset('general-fixed-arm-v1').read_text())
    profile.update(name='quickstart-v1', description='Uncalibrated fixed-arm simulation prior')
    profile['binding'].update(scene_digest=scene.digest(spec), joint_names=spec['joint_names'], mujoco=spec['mujoco'])
    profile['payload'].update(max_kg=3., anchors_kg=[0., .5, 1., 1.5, 2., 2.5, 3.])
    profile['payload']['catalog_sha256'] = dr.BoundDR(model, spec, profile).catalog_sha256
    scene.save_json(path, profile)
    dr.load_dr((model, spec), path)


def _new_outputs(*paths):
    for path in paths:
        if path.exists() or path.is_symlink():
            raise ValueError(f'{path} already exists; choose a fresh run directory or move the existing output')


def _require(path, command):
    if not path.is_file():
        raise ValueError(f'Missing {path}; run {command} for this run first')
    return path


def prep(argv=None):
    parser = argparse.ArgumentParser(description='Prepare a robot, reference banks, and a 0–3 kg simulation profile.')
    parser.add_argument('--robot', choices=['metal-arm'], default='metal-arm', help='Built-in robot (default: metal-arm)')
    parser.add_argument('--out', type=Path, default=DEFAULT_RUN, help=f'Run directory (default: {DEFAULT_RUN})')
    parser.add_argument('--quick', action='store_true', help='Make smaller banks for a sanity check')
    parser.add_argument('--urdf', type=Path, help='Use a custom expanded URDF instead of the built-in robot')
    parser.add_argument('--package-root', type=Path, help='Parent of packages referenced by package:// meshes')
    parser.add_argument('--end-effector-link', help='Tool link (default for custom robots: the unique leaf link)')
    parser.add_argument('--home-q', type=float, nargs='+', help='Home joint positions in radians')
    parser.add_argument('--kp', type=float, nargs='+', help='Position gain, scalar or per joint')
    parser.add_argument('--kd', type=float, nargs='+', help='Velocity gain, scalar or per joint')
    parser.add_argument('--exclude-contact', action='append', nargs=2, metavar=('BODY1', 'BODY2'))
    parser.add_argument('--drop-visual-meshes', action='store_true', help='Omit mesh visuals but keep collision meshes')
    parser.add_argument('--radius', type=float, default=.8, help='Reference joint radius from home (default: 0.8 rad)')
    args = parser.parse_args(argv)
    out = args.out
    names = ('scene', 'train-bank', 'eval-bank', 'dr-profile.json')
    try:
        _new_outputs(*(out / name for name in names))
        urdf = args.urdf
        options = {}
        if urdf is None:
            assets = _metal_assets(out / 'assets')
            urdf = assets / METAL_URDF
            options.update(METAL_DEFAULTS, package_root=assets / METAL_PACKAGES)
        elif not urdf.is_file():
            raise ValueError(f'URDF not found: {urdf}')
        for key, value in dict(ee=args.end_effector_link, home=args.home_q, kp=args.kp, kd=args.kd,
                               package_root=args.package_root, exclude_contact=args.exclude_contact).items():
            if value is not None:
                options[key] = value
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.prep-', dir=out) as tmp:
            staged = Path(tmp)
            scene_dir = staged / 'scene'
            scene.prepare(urdf, scene_dir, **options, drop_visual_meshes=args.drop_visual_meshes)
            train_count, eval_count, ticks = (32, 4, 101) if args.quick else (5334, 64, 301)
            for name, count, seed in (('train-bank', train_count, DEFAULT_SEED),
                                      ('eval-bank', eval_count, DEFAULT_SEED + 1)):
                print(f'Generating {name}: {count} cases per suite, {ticks} ticks.', flush=True)
                data.generate(scene_dir, staged / name, count, ticks, args.radius, seed)
            _bind_profile(scene_dir, staged / 'dr-profile.json')
            for name in names:
                (staged / name).rename(out / name)
    except (ValueError, OSError, ParseError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f'Prepared {out}.')


def _run_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN, help=f'Run directory (default: {DEFAULT_RUN})')
    return parser


def train(argv=None):
    parser = _run_parser('Train a 50 Hz tri-mode policy with physical DR and online SysID.')
    parser.add_argument('--quick', action='store_true', help='Do 128 updates with smaller CUDA batches')
    parser.add_argument('--updates', type=int, help='Override the update count (default: 20000)')
    parser.add_argument('--num-envs', type=int, help='Override the number of parallel CUDA worlds (default: 4096)')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='Training device (default: cuda)')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'Training seed (default: {DEFAULT_SEED})')
    args = parser.parse_args(argv)
    run = args.run
    scene_dir, bank, output = run / 'scene', run / 'train-bank', run / 'train'
    try:
        if args.device == 'cpu' and args.num_envs is not None:
            raise ValueError('--num-envs requires --device cuda')
        _new_outputs(output)
        _require(bank / 'dataset.json', 'prep')
        profile = dr.load_dr(scene_dir, _require(run / 'dr-profile.json', 'prep'))
        updates = args.updates if args.updates is not None else (128 if args.quick else 20000)
        options: dict[str, Any] = dict(TRAIN_RECIPE, updates=updates, seed=args.seed, dr=profile)
        if args.device == 'cuda':
            from .urdf.gpu_learn import train_cuda

            num_envs, wm_batch, actor_batch, lr_scale = (64, 64, 128, 1.) if args.quick else (4096, 1024, 2048, 2.)
            fit = train_cuda
            options.update(num_envs=num_envs if args.num_envs is None else args.num_envs,
                           wm_batch=wm_batch, actor_batch=actor_batch, lr_scale=lr_scale)
        else:
            fit = learn.train
        print(f'Training on {args.device} for {updates} updates.', flush=True)
        fit(scene_dir, output, bank, **options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Saved {output / "actor.pt"} and {output / "training.json"}.')


def evaluate(argv=None):
    parser = _run_parser('Evaluate in native CPU MuJoCo at 0, 20 and 40 ms action delay.')
    run = parser.parse_args(argv).run
    scene_dir, bank = run / 'scene', run / 'eval-bank'
    try:
        checkpoint = _require(run / 'train/actor.pt', 'train')
        _require(bank / 'dataset.json', 'prep')
        profile = dr.load_dr(scene_dir, _require(run / 'dr-profile.json', 'prep'))
        kg = profile.config['payload']['max_kg']
        nominal, plot, rated = run / 'eval.json', run / 'delay.svg', run / f'eval-{kg:g}kg.json'
        _new_outputs(nominal, plot, rated)
        delays = [0., 20., 40.]
        print('Evaluating the nominal plant in CPU MuJoCo.', flush=True)
        result = deploy.evaluate(scene_dir, bank, checkpoint, nominal, delays)
        deploy.write_plot(result, plot)
        print(f'Saved {nominal} and {plot} ({result["failures"]}/{result["cases"]} failed rollouts).', flush=True)
        print(f'Evaluating the {kg:g} kg simulated payload.', flush=True)
        result = deploy.evaluate(scene_dir, bank, checkpoint, rated, delays, dr=profile, payload_kg=kg)
        print(f'Saved {rated} ({result["failures"]}/{result["cases"]} failed rollouts).')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def export(argv=None):
    parser = _run_parser('Export the trained actor to ONNX with its policy metadata.')
    run = parser.parse_args(argv).run
    output = run / 'export'
    try:
        _new_outputs(output)
        deploy.export(run / 'scene', _require(run / 'train/actor.pt', 'train'), output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Saved {output / "actor.onnx"} and {output / "policy.json"}.')
