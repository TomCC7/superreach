"""URDF → reference data → CPU or CUDA training → closed-loop MuJoCo deployment."""
import argparse
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .data import generate
from .deploy import evaluate, export, write_plot
from .learn import TRACKING_LOG_SCALE, TRACKING_LOG_WEIGHT, TRACKING_REWARDS, tracking_config, train
from .scene import prepare


def model_options(p):
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--end-effector-link')
    p.add_argument('--home-q', type=float, nargs='+')
    p.add_argument('--kp', type=float, nargs='+', default=50., help='Scalar or one value per compiled joint')
    p.add_argument('--kd', type=float, nargs='+', default=4.)
    p.add_argument('--ctrl-dt', type=float, default=.02)
    p.add_argument('--sim-dt', type=float, default=.002)
    p.add_argument('--package-root', type=Path, help='Parent directory of package:// mesh packages')
    p.add_argument('--drop-visual-meshes', action='store_true', help='Drop only mesh visuals (e.g. unsupported DAE)')
    p.add_argument('--exclude-contact', action='append', nargs=2, default=[], metavar=('BODY1', 'BODY2'),
                   help='Exclude one known overlapping pair of compiled bodies (repeatable)')


def data_options(p, backend_flag):
    p.add_argument(backend_flag, dest='data_backend', choices=['cpu', 'curobo'], default='cpu')
    p.add_argument('--cases-per-suite', '--episodes-per-suite', '--count', type=int, default=4,
                   help='Number of distinct sampled episodes per HOLD, STEP and TRACK suite')
    p.add_argument('--ticks', type=int, help='Samples per episode (default: 64 CPU, 301 cuRobo)')
    p.add_argument('--radius', type=float, help='Endpoint radius around home, rad (default: .22 CPU, full limits cuRobo)')
    p.add_argument('--batch-size', type=int, help='cuRobo planner batch size (default: 32)')
    p.add_argument('--max-batches', type=int, default=64, help='cuRobo solve batch budget per TRACK mode')


def train_options(p):
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu',
                   help='Training backend; auto uses CUDA only when CUDA and mjlab are available')
    p.add_argument('--num-envs', type=int, help='Number of parallel CUDA worlds (default: 2048)')
    p.add_argument('--wm-batch', type=int, help='CUDA short world-model minibatch (default: 512)')
    p.add_argument('--actor-batch', type=int, help='CUDA actor/critic imagination batch (default: 1024)')
    p.add_argument('--sysid-weight', type=float, default=0., help='History-only SysID loss weight (requires a physical DR profile)')
    p.add_argument('--lr-scale', type=float, default=1.0,
                   help='Scale CUDA world-model, actor, and critic learning rates (default: %(default)s)')
    p.add_argument('--updates', type=int, help='Optimizer updates (default: 8 CPU, 20000 CUDA)')
    p.add_argument('--horizon', type=int, help='Actor imagination ticks (default: 8 CPU, 32 CUDA)')
    p.add_argument('--goal-source', choices=['bank', 'online'], default='bank')
    p.add_argument('--action-delay', type=float, default=20., help='Maximum randomized command delay, ms (0–40)')
    p.add_argument('--obs-delay', type=int, default=1, help='Maximum randomized q/dq delay, policy frames (0–2)')
    p.add_argument('--kq-smooth', type=float, default=.01, help='Newest-frame q sensitivity loss weight')
    p.add_argument('--kq-sigma', type=float, default=.0025, help='Perturbation standard deviation, radians')
    p.add_argument('--self-collision-fk-weight', type=float, default=0., help='CUDA FK clearance reward weight (0 disables)')
    p.add_argument('--self-collision-margin', type=float, default=.03, help='FK clearance margin in metres')
    p.add_argument('--self-collision-fit', type=Path, help='Scene-bound tight FK calibration JSON (CUDA only)')
    p.add_argument('--tracking-reward', choices=TRACKING_REWARDS, default='legacy',
                   help='Tracking reward shape (default: %(default)s)')
    p.add_argument('--tracking-log-scale', type=float, default=TRACKING_LOG_SCALE,
                   help='TCP log scale in metres for log rewards (default: %(default)s; ignored in legacy)')
    p.add_argument('--tracking-log-weight', type=float, default=TRACKING_LOG_WEIGHT,
                   help='Positive log weight for linear-log only (default: %(default)s)')
    p.add_argument('--command-slew', type=float, default=-.10, help='Nonpositive issued-command rate reward coefficient')
    p.add_argument('--command-accel', type=float, default=0., help='Nonpositive second-difference reward coefficient')
    p.add_argument('--disable-away', action=argparse.BooleanOptionalAction, default=None,
                   help='Remove away penalties and joint approach; retain Cartesian approach (default on CUDA)')


def eval_options(p):
    p.add_argument('--delays', type=float, nargs='+', default=[0., 10., 20., 30., 40.], help='Fixed action delays in ms')
    p.add_argument('--payload-kg', type=float, help='Fixed centered catalog anchor, kg (requires --dr-profile)')
    p.add_argument('--payload-switch-kg', type=float, help='Centered anchor to attach at --payload-switch-tick')
    p.add_argument('--payload-switch-tick', type=int, help='Zero-based command tick for the payload switch')
    p.add_argument('--plot', type=Path, help='Write an optional SVG summary to a new file')
    p.add_argument('--eval-obs-delay', type=int, default=0, help='Fixed evaluation q/dq delay in policy frames')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for cmd in ('prepare', 'generate-data', 'train', 'eval', 'export', 'run-e2e'):
        s = sub.add_parser(cmd)
        s.add_argument('--output', type=Path, required=True, help='New directory (eval: new JSON file)')
        if cmd in ('prepare', 'run-e2e'):
            model_options(s)
        else:
            s.add_argument('--scene', type=Path, required=True, help='Prepared scene directory')
        if cmd in ('generate-data', 'run-e2e'):
            data_options(s, '--backend' if cmd == 'generate-data' else '--data-backend')
        if cmd == 'generate-data':
            s.add_argument('--urdf', type=Path, help='Original URDF used to prepare the scene (required for cuRobo)')
            s.add_argument('--package-root', type=Path, help='Parent directory of package:// mesh packages')
        if cmd in ('generate-data', 'train', 'run-e2e'):
            s.add_argument('--seed', type=int, default=20261118)
        if cmd in ('train', 'eval', 'run-e2e'):
            s.add_argument('--dr-profile', type=Path, help='Opt-in scene-bound physical DR profile JSON')
        if cmd in ('train', 'run-e2e'):
            train_options(s)
        if cmd in ('train', 'eval'):
            s.add_argument('--dataset', type=Path, required=cmd == 'eval')
        if cmd in ('eval', 'run-e2e'):
            eval_options(s)
        if cmd in ('eval', 'export'):
            s.add_argument('--checkpoint', type=Path, required=True)
        if cmd == 'run-e2e':
            s.add_argument('--export-onnx', action='store_true')
    return p


def main():
    p = parser()
    a = p.parse_args()
    cmd, out = a.command, a.output

    def make(scene):
        return prepare(a.urdf, scene, a.end_effector_link, a.kp, a.kd, a.ctrl_dt, a.sim_dt,
                       a.home_q, a.package_root, a.drop_visual_meshes, exclude_contact=a.exclude_contact)

    def bank(scene, dest, seed):
        if a.data_backend == 'curobo':
            from .curobo_data import generate_curobo
            return generate_curobo(scene, dest, a.urdf, a.package_root, a.cases_per_suite,
                                  a.ticks if a.ticks is not None else 301, a.radius, seed,
                                  a.batch_size if a.batch_size is not None else 32, a.max_batches)
        return generate(scene, dest, a.cases_per_suite, a.ticks if a.ticks is not None else 64,
                        a.radius if a.radius is not None else .22, seed)

    cuda_sizes = ('num_envs', 'wm_batch', 'actor_batch')

    def fit(scene, dest, data):
        fields = ('updates', 'horizon', 'seed', 'goal_source', 'action_delay', 'obs_delay', 'kq_smooth',
                  'kq_sigma', 'command_slew', 'command_accel', 'disable_away')
        opts = {key: getattr(a, key) for key in fields if getattr(a, key) is not None}
        opts.update(tracking)
        if dr is not None:
            opts.update(dr=dr, sysid_weight=a.sysid_weight)
        if gpu_api is None:
            res = train(scene, dest, data, **opts)
        else:
            opts.update({key: getattr(a, key) for key in cuda_sizes if getattr(a, key) is not None})
            opts.update(lr_scale=a.lr_scale, self_collision_fk_weight=a.self_collision_fk_weight,
                        self_collision_margin=a.self_collision_margin)
            if a.self_collision_fit is not None:
                opts['self_collision_fit'] = a.self_collision_fit
            res = train_cuda(scene, dest, data, api=gpu_api, **opts)
        return {key: res[key] for key in ('device', 'updates', 'checkpoint_sha256')}

    def run_eval(scene, data, checkpoint, report):
        if a.plot is not None and (a.plot.exists() or a.plot.resolve() == report.resolve()):
            raise ValueError('--plot must point to a new file distinct from the evaluation JSON')
        opts = {} if dr is None else dict(dr=dr, payload_kg=a.payload_kg,
                                         payload_switch_kg=a.payload_switch_kg,
                                         payload_switch_tick=a.payload_switch_tick)
        res = evaluate(scene, data, checkpoint, report, a.delays, a.eval_obs_delay, **opts)
        if a.plot is not None:
            a.plot.parent.mkdir(parents=True, exist_ok=True)
            write_plot(res, a.plot)
        return {key: res[key] for key in ('cases', 'failures', 'ticks', 'held_out_dataset')}

    def bind(scene):
        from .dr import load_dr

        treatment = load_dr(scene, a.dr_profile)
        for key in ('payload_kg', 'payload_switch_kg'):
            kg = getattr(a, key, None)
            if kg is not None:
                treatment.row_for_kg(kg)
        return treatment

    failures = 0
    gpu_api = dr = None
    try:
        weight = getattr(a, 'sysid_weight', 0.)
        profile = getattr(a, 'dr_profile', None)
        if not math.isfinite(weight) or weight < 0 or (weight and profile is None):
            raise ValueError('--sysid-weight must be finite and nonnegative, and positive weight requires --dr-profile')
        if cmd in ('eval', 'run-e2e'):
            if (a.payload_switch_kg is None) != (a.payload_switch_tick is None):
                raise ValueError('--payload-switch-kg and --payload-switch-tick must be supplied together')
            if a.payload_switch_tick is not None and (a.payload_switch_tick < 1 or a.payload_kg is None):
                raise ValueError('A switch needs --payload-kg and a positive --payload-switch-tick')
            if profile is None and (a.payload_kg is not None or a.payload_switch_kg is not None):
                raise ValueError('Payload options require --dr-profile')
        if profile is not None and cmd != 'run-e2e':
            dr = bind(a.scene)
        if cmd in ('train', 'run-e2e'):
            tracking = tracking_config(a.tracking_reward, a.tracking_log_scale, a.tracking_log_weight)
            if a.device != 'cpu':
                from .gpu_learn import simulation_api, train_cuda
                gpu_api = simulation_api(required=a.device == 'cuda')
            for key in cuda_sizes:
                value = getattr(a, key)
                if value is not None and (value < 1 or gpu_api is None):
                    raise ValueError(f'--{key.replace("_", "-")} must be positive and requires the CUDA backend')
            if not math.isfinite(a.lr_scale) or a.lr_scale <= 0:
                raise ValueError('--lr-scale must be finite and positive')
            if not all(math.isfinite(x) and x >= 0 for x in (a.self_collision_fk_weight, a.self_collision_margin)):
                raise ValueError('FK clearance weight and margin must be finite and nonnegative')
            if a.self_collision_fit is not None and not a.self_collision_fk_weight:
                raise ValueError('--self-collision-fit requires positive --self-collision-fk-weight')
            if a.self_collision_fk_weight and gpu_api is None:
                raise ValueError('--self-collision-fk-weight requires the CUDA backend')
            if a.lr_scale != 1.0 and gpu_api is None:
                raise ValueError('Non-default --lr-scale requires the CUDA backend')
        if cmd == 'prepare':
            result = make(out)
        elif cmd == 'generate-data':
            result = bank(a.scene, out, a.seed)
        elif cmd == 'train':
            result = fit(a.scene, out, a.dataset)
        elif cmd == 'eval':
            result = run_eval(a.scene, a.dataset, a.checkpoint, out)
            failures = result['failures']
        elif cmd == 'export':
            result = export(a.scene, a.checkpoint, out)
        else:
            scene, train_bank, eval_bank, model = (out/name for name in ('scene', 'train_data', 'eval_data', 'train'))
            if profile is not None:
                # Admit the bound profile before creating a run or writing its banks.
                with TemporaryDirectory(prefix='superreach-scene-') as tmp:
                    staged = Path(tmp)/'scene'
                    spec = make(staged)
                    dr = bind(staged)
                    out.mkdir(parents=True, exist_ok=False)
                    shutil.move(staged, scene)
            else:
                out.mkdir(parents=True, exist_ok=False)
                spec = make(scene)
            if a.goal_source == 'bank':
                bank(scene, train_bank, a.seed)
            bank(scene, eval_bank, a.seed+1)
            result = dict(joints=spec['joint_names'], train=fit(scene, model, train_bank if a.goal_source == 'bank' else None))
            evaluation = run_eval(scene, eval_bank, model/'actor.pt', out/'eval.json')
            result['eval'] = evaluation
            failures = evaluation['failures']
            if a.export_onnx:
                export(scene, model/'actor.pt', out/'export')
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
