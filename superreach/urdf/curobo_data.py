"""Offline cuRobo V2-Fast reference banks for prepared fixed-base URDF arms."""
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from .data import SUITES, load_bank, write_bank
from .scene import load_scene, save_json, sha

MODES = ('joint', 'pose', 'waypoint')


def planner_urdf(urdf, package_root, spec, directory):
    if sha(urdf) != spec['urdf_sha256']:
        raise ValueError('URDF does not match the prepared scene')
    root = ET.parse(urdf).getroot()
    # Builder enumerates visual links even when fitting collision geometry.
    # Mirror collision geometry into visuals only in the planner's temporary input.
    coverage = set()
    for link in root.findall('link'):
        for item in link.findall('visual'):
            link.remove(item)
        for geom in link.findall('collision'):
            coverage.add(link.attrib['name'])
            for mesh in geom.iter('mesh'):
                filename = mesh.attrib['filename']
                if filename.startswith('package://'):
                    if package_root is None:
                        raise ValueError('--package-root is required')
                    path = (package_root / filename[10:]).resolve(strict=True)
                    if not path.is_relative_to(package_root.resolve()):
                        raise ValueError('package mesh escapes package root')
                elif '://' not in filename:
                    path = (urdf.parent / filename).resolve(strict=True)
                else:
                    raise ValueError(f'Unsupported mesh URI: {filename}')
                # Verify the exact collision mesh bytes independently imported by native MuJoCo.
                if sha(path) + path.suffix.lower() not in spec['files']:
                    raise ValueError(f'Collision mesh differs from compiled scene assets: {path}')
                mesh.set('filename', str(path))
            visual = deepcopy(geom)
            visual.tag = 'visual'
            link.append(visual)
    normalized = directory / 'planner.urdf'
    ET.ElementTree(root).write(normalized, encoding='utf-8')
    return normalized, coverage


def build_robot(urdf, package_root, spec, directory, builder_type):
    normalized, coverage = planner_urdf(urdf, package_root, spec, directory)
    builder = builder_type(str(normalized), asset_path=str(urdf.resolve().parent),
                           tool_frames=[spec['end_effector_link']])
    spheres = builder.fit_collision_spheres(use_collision_mesh=True, iterations=100)
    if not coverage or set(spheres) != coverage or not all(spheres.values()):
        raise ValueError(f'Incomplete cuRobo collision sphere coverage: expected {coverage}, got {set(spheres)}')
    # build() uses the structural neighbor matrix; do not run automatic home-pose ignores.
    config = builder.build()
    robot = directory / 'planner.yml'
    builder.save(config, str(robot))
    return robot, {k: len(v) for k, v in spheres.items()}, config.self_collision_ignore


class Native:
    def __init__(self, model, spec):
        self.model = model
        self.data = mj.MjData(model)
        self.site = self.data.site('arm_tcp_site')
        self.lo, self.hi = np.array(spec['limits']).T
        self.vel = np.array(spec['velocity'])

    def frame(self, q):
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)
        contacts = sum(c.dist < 0 for c in self.data.contact)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, self.site.xmat)
        return np.r_[self.site.xpos, quat], contacts

    def path(self, q, dq=None):
        if (not np.isfinite(q).all() or np.any(q < self.lo - 1e-6)
                or np.any(q > self.hi + 1e-6)):
            return None, 'joint_limits', 0, 0
        if dq is not None and (not np.isfinite(dq).all() or np.any(abs(dq) > self.vel + 1e-3)):
            return None, 'velocity_limits', 0, 0
        poses, contacts = zip(*(self.frame(row) for row in q), strict=True)
        return np.array(poses), 'penetrating' if sum(contacts) else None, len(q), sum(contacts)


def sample(native, rng, count, lo, hi):
    values, rejected = [], 0
    while len(values) < count:
        q = rng.uniform(lo, hi).astype(np.float32)
        if native.frame(q)[1]:
            rejected += 1
            if rejected > 200 * count:
                raise ValueError('Too few collision-free sampling states')
        else:
            values.append(q)
    return np.stack(values), rejected


def resample(q, dq, dt, ticks, ctrl_dt):
    if len(q) < 2 or len(q) != len(dq) or not np.isfinite(dt) or dt <= 0:
        raise ValueError(f'Invalid cuRobo trajectory timing: {q.shape=}, {dq.shape=}, {dt=}')
    t = np.arange(ticks) * ctrl_dt
    src = np.arange(len(q)) * dt
    if src[-1] > t[-1] + 1e-6:
        return None
    qr = np.stack([np.interp(t, src, x) for x in q.T], -1).astype(np.float32)
    dr = np.stack([np.interp(t, src, x, right=0.) for x in dq.T], -1).astype(np.float32)
    return qr, dr


def successful_plans(result, batch, names):
    """Read one native solution per problem; never expose failed rows or padded samples."""
    if result is None:
        return
    mask = result.success.reshape(batch).cpu().numpy()
    if not mask.any():
        return
    js = result.interpolated_trajectory
    if sorted(js.joint_names) != sorted(names):
        raise ValueError('Unexpected cuRobo trajectory joints')
    indices = [js.joint_names.index(j) for j in names]
    counts = result.interpolated_last_tstep.reshape(batch).cpu().numpy()
    dts = js.dt.reshape(-1).cpu().numpy()
    q = js.position.reshape(batch, -1, len(names)).cpu().numpy()
    dq = js.velocity.reshape(q.shape).cpu().numpy()
    if len(dts) not in (1, batch):
        raise ValueError(f'Invalid timestep layout: {js.dt.shape}')
    for i in np.flatnonzero(mask):
        length = int(counts[i])  # end-exclusive per JointState.trim_trajectory
        if not 2 <= length <= q.shape[1]:
            raise ValueError(f'Bad native trajectory length {length}')
        yield i, q[i, :length][:, indices], dq[i, :length][:, indices], float(dts[0 if len(dts) == 1 else i])


def errors(a, b):
    angle = 2 * np.arccos(np.clip(np.abs(np.sum(a[..., 3:] * b[..., 3:], axis=-1)), 0, 1))
    return np.linalg.norm(a[..., :3] - b[..., :3], axis=-1), angle


def summary(q, pose):
    q, pose = q.reshape(-1, q.shape[-1]), pose.reshape(-1, 7)
    return dict(q_min=q.min(0).tolist(), q_max=q.max(0).tolist(),
                tcp_min=pose[:, :3].min(0).tolist(), tcp_max=pose[:, :3].max(0).tolist())


def generate_curobo(scene, output, urdf, package_root, count, ticks, radius, seed, batch, max_batches):
    if urdf is None:
        raise ValueError('--backend curobo requires --urdf (the original scene input)')
    if (count < 1 or ticks < 8 or batch < 2 or max_batches < 1 or not 0 <= seed < 2**32
            or (radius is not None and (not np.isfinite(radius) or radius <= 0))):
        raise ValueError('cuRobo requires positive cases/radius/batch budget, batch size >=2, ticks >=8 and a uint32 seed')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    try:
        from curobo.batch_motion_planner import BatchMotionPlanner
        from curobo.motion_planner import MotionPlannerCfg
        from curobo.robot_builder import RobotBuilder
        from curobo.types import GoalToolPose, JointState
    except (ImportError, OSError) as exc:
        raise ValueError('cuRobo V2-Fast is unavailable; install the pinned NVlabs/curobo CUDA extra '
                         f'(see docs/urdf-pipeline.md): {exc}') from exc
    import torch
    if not torch.version.cuda or not torch.cuda.is_available():
        raise ValueError('cuRobo requires CUDA-enabled PyTorch and a visible NVIDIA GPU')
    torch.empty(1, device='cuda')
    model, spec = load_scene(scene)
    with TemporaryDirectory(prefix='superreach-curobo-') as directory:
        return _generate(model, spec, output, urdf, package_root, count, ticks, radius, seed,
                         batch, max_batches, Path(directory), torch, BatchMotionPlanner,
                         MotionPlannerCfg, RobotBuilder, GoalToolPose, JointState)


def _generate(model, spec, output, urdf, package_root, count, ticks, radius, seed, batch,
              max_batches, directory, torch, BatchMotionPlanner, MotionPlannerCfg, RobotBuilder,
              GoalToolPose, JointState):
    rng = np.random.default_rng(seed)
    native = Native(model, spec)
    center = np.asarray(spec['home_q'])
    full_radius = float(np.max(np.maximum(native.hi - center, center - native.lo)))
    lo, hi = (native.lo, native.hi) if radius is None else (
        np.maximum(native.lo, center-radius), np.minimum(native.hi, center+radius))
    names, tool = spec['joint_names'], spec['end_effector_link']
    ctrl_dt = spec['ctrl_dt']
    init = perf_counter()
    np_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            robot, spheres, ignores = build_robot(urdf, package_root, spec, directory, RobotBuilder)
    finally:
        np.random.set_state(np_state)
    planner = BatchMotionPlanner(MotionPlannerCfg.create(
        robot=str(robot.resolve()), max_batch_size=batch, interpolation_dt=ctrl_dt,
        random_seed=seed, graph_planner_algorithm='rrt', use_cuda_graph=True))
    if sorted(planner.joint_names) != sorted(names) or list(planner.tool_frames) != [tool]:
        raise ValueError('Incompatible planner joint or tool layout')
    dev_order = [names.index(j) for j in planner.joint_names]
    acceleration = planner.kinematics.get_joint_limits().acceleration.cpu().numpy()[
        :, np.argsort(dev_order)]

    def state(q):
        a = torch.as_tensor(q[:, dev_order], device='cuda', dtype=torch.float32).contiguous()
        return JointState.from_position(a, joint_names=planner.joint_names)

    def goals(poses):
        a = torch.as_tensor(poses, device='cuda', dtype=torch.float32)
        return GoalToolPose([tool], a[:, :, None, None, :3].contiguous(),
                            a[:, :, None, None, 3:].contiguous())

    bank = {s: [] for s in SUITES}
    log = dict(backend='curobo-v2-fast', sampling='full_joint_limits' if radius is None else 'home_radius',
               ctrl_dt=ctrl_dt, max_batches=max_batches, device=torch.cuda.get_device_name(), torch=torch.__version__,
               cuda=torch.version.cuda, mujoco=mj.__version__, package=version('nvidia-curobo'),
               batch=batch, ticks=ticks, seed=seed, sphere_counts=spheres,
               sphere_ignore=ignores, joint_names=names, joint_limits=spec['limits'], modes={})

    def request(mode, start, target):
        if mode == 'joint':
            return lambda: planner.plan_cspace(target, start, max_attempts=2, enable_graph_attempt=1)
        if mode == 'pose':
            return lambda: planner.plan_pose(target, start, max_attempts=2, enable_graph_attempt=1)
        return lambda: planner.plan_pose_waypoints(target, start, path_tolerance=(.025, .20),
                                                   final_tolerance=(.005, .05), max_attempts=2)

    home = np.repeat(np.array(spec['home_q'], dtype=np.float32)[None], batch, axis=0)
    small = np.clip(home + .035, native.lo, native.hi).astype(np.float32)
    for mode in MODES:
        npose = np.stack([native.frame(row)[0] for row in small])[:, None, :]
        target = state(small) if mode == 'joint' else goals(
            np.repeat(npose, 2 if mode == 'waypoint' else 1, axis=1))
        request(mode, state(home), target)()
    torch.cuda.synchronize()
    log['fit_init_warmup_s'] = perf_counter() - init
    begin = perf_counter()
    n_static, r_static = sample(native, rng, 3 * count, lo, hi)
    for a, b, c in n_static.reshape(-1, 3, len(names)):
        for suite, q in [('HOLD', np.broadcast_to(a, (ticks, len(names))).copy()),
                         ('STEP', np.where(np.arange(ticks)[:, None] >= ticks//4, c, b))]:
            dq = np.zeros_like(q)
            pose, reason, _, _ = native.path(q, dq)
            if reason:
                raise AssertionError(f'Native endpoint admission changed: {reason}')
            bank[suite].append((q, dq, pose.astype(np.float32)))
    log['static_s'] = perf_counter() - begin
    log['static_endpoint_rejections'] = r_static
    track_labels = []
    quota = [count // 3 + (i < count % 3) for i in range(3)]
    for mode, need in zip(MODES, quota, strict=True):
        if need == 0:
            continue
        stats = dict(attempts=0, solver_success=0, accepted=0, native_checked_paths=0,
                     native_clear_paths=0, frames=0, penetrating_contacts=0, rejected={},
                     endpoint_rejections=0, solve_s=0., native_s=0., fk_compare_s=0.,
                     max_fk_m=0., max_fk_rad=0., max_goal_error=0., max_goal_rad=0., batch_s=[])
        log['modes'][mode] = stats
        rows = []
        for _ in range(max_batches):
            if len(rows) >= need:
                break
            a, r = sample(native, rng, batch, lo, hi)
            stats['endpoint_rejections'] += r
            if mode == 'waypoint':
                # Local Cartesian segments around widely distributed anchors.
                b = np.clip(a + rng.uniform(-.11, .11, a.shape), lo, hi).astype(np.float32)
                mid = (a+b)/2
                target_pose = np.stack([[native.frame(q)[0] for q in pair] for pair in zip(mid, b)])
            else:
                # Mix broad and local joint goals; the local subset also improves IK reachability.
                b, r = sample(native, rng, batch, lo, hi)
                stats['endpoint_rejections'] += r
                b[::2] = np.clip(a[::2] + rng.uniform(-.28, .28, a[::2].shape), lo, hi)
                target_pose = np.stack([native.frame(q)[0] for q in b])[:, None, :]
            req = request(mode, state(a),
                          state(b) if mode == 'joint'
                          else goals(target_pose))
            torch.cuda.synchronize()
            tick = perf_counter()
            result = req()
            torch.cuda.synchronize()
            elapsed = perf_counter() - tick
            stats['solve_s'] += elapsed
            stats['batch_s'].append(elapsed)
            stats['attempts'] += batch
            for i, q, dq, dt in successful_plans(result, batch, names):
                stats['solver_success'] += 1
                tick = perf_counter()
                pair = resample(q, dq, dt, ticks, ctrl_dt)
                if pair is None:
                    reason = 'too_long'
                else:
                    qr, dr = pair
                    pose, reason, frames, penetration = native.path(qr, dr)
                    stats['frames'] += frames
                    stats['native_checked_paths'] += bool(frames)
                    stats['native_clear_paths'] += bool(frames and not penetration)
                    stats['penetrating_contacts'] += penetration
                    if not reason:
                        dd = np.diff(dr, axis=0) / ctrl_dt
                        if np.any(dd < acceleration[0] - .05) or np.any(dd > acceleration[1] + .05):
                            reason = 'acceleration_limits'
                        elif np.max(abs(qr[0]-a[i])) > 1e-3:
                            reason = 'start_error'
                        elif mode == 'joint' and np.max(abs(qr[-1]-b[i])) > 2e-3:
                            reason = 'joint_goal_error'
                        elif mode != 'joint':
                            ep, er = errors(pose[-1], target_pose[i, -1])
                            if ep > .005 or er > .05:
                                reason = 'pose_goal_error'
                            elif mode == 'waypoint':
                                wp, wr = errors(pose, target_pose[i, 0])
                                if not np.any((wp <= .025) & (wr <= .20)):
                                    reason = 'waypoint_error'
                            if not reason:
                                stats['max_goal_error'] = max(stats['max_goal_error'], float(ep))
                                stats['max_goal_rad'] = max(stats['max_goal_rad'], float(er))
                stats['native_s'] += perf_counter() - tick
                if reason:
                    rej = stats['rejected']
                    rej[reason] = rej.get(reason, 0) + 1
                    continue
                tick = perf_counter()
                fk = planner.compute_kinematics(state(qr)).tool_poses
                gpu_pose = np.concatenate([fk.position.reshape(-1, 3).cpu().numpy(),
                                           fk.quaternion.reshape(-1, 4).cpu().numpy()], axis=-1)
                # Normalize in float64 before comparing quaternion angles near zero.
                gpu_pose = gpu_pose.astype(float)
                gpu_pose[:, 3:] /= np.linalg.norm(gpu_pose[:, 3:], axis=-1, keepdims=True)
                pe, re = errors(pose, gpu_pose)
                if not np.isfinite(pe).all() or not np.isfinite(re).all() or pe.max() > 1e-4 or re.max() > 1e-3:
                    raise ValueError('Native and cuRobo FK disagree at sampled trajectory states')
                stats['max_fk_m'] = max(stats['max_fk_m'], float(pe.max()))
                stats['max_fk_rad'] = max(stats['max_fk_rad'], float(re.max()))
                stats['fk_compare_s'] += perf_counter() - tick
                rows.append((qr, dr, pose.astype(np.float32)))
        if len(rows) < need:
            raise RuntimeError(f'{mode}: accepted {len(rows)} / {need}: {stats}')
        stats['accepted'] = len(rows)
        stats['exported'] = need
        stats['solve_attempts_per_s'] = stats['attempts'] / stats['solve_s']
        stats['solve_success_per_s'] = stats['solver_success'] / stats['solve_s']
        stats['native_frames_per_s'] = stats['frames'] / stats['native_s']
        bank['TRACK'].extend(rows[:need])
        track_labels.extend([mode] * need)
    log['generation_s'] = perf_counter() - begin
    rows = [(suite, *row) for suite in SUITES for row in bank[suite]]
    rejected = r_static + sum(v['endpoint_rejections'] + v['attempts'] - v['accepted']
                              for v in log['modes'].values())
    report = write_bank(output, spec, rows, ticks, full_radius if radius is None else radius, seed, rejected)
    loaded, _ = load_bank(output, spec)
    log['wall_including_init_and_export_s'] = perf_counter() - init
    log['num_trajectories'] = len(loaded)
    log['trajectories_per_generation_s'] = len(loaded) / log['generation_s']
    log['track_per_generation_s'] = count / (log['generation_s'] - log['static_s'])
    log['coverage'] = {suite: summary(np.stack([row[0] for row in bank[suite]]),
                                     np.stack([row[2] for row in bank[suite]])) for suite in SUITES}
    log['coverage']['all'] = summary(np.stack([row[1] for row in loaded]),
                                     np.stack([row[3] for row in loaded]))
    log['track_modes'] = track_labels
    save_json(output/'benchmark.json', log)
    return report
