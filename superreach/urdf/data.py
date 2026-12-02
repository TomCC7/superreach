"""Seeded HOLD, STEP, and quintic TRACK references, checked by native MuJoCo."""
import json

import mujoco as mj
import numpy as np

from .scene import configuration, digest, load_scene, save_json, sha

SUITES = ('HOLD', 'STEP', 'TRACK')


def episode_bank(model, spec, rng, count, ticks, radius, suites=SUITES):
    if count < 1 or ticks < 8 or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Expected positive cases/radius and at least 8 ticks')
    data = mj.MjData(model)
    lo, hi = np.asarray(spec['limits']).T
    center = np.asarray(spec['home_q'])
    lo, hi = np.maximum(lo, center-radius), np.minimum(hi, center+radius)
    begin, end = ticks//4, 3*ticks//4
    t = np.clip((np.arange(ticks)-begin)/(end-begin), 0., 1.)
    phase = (10*t**3-15*t**4+6*t**5)[:, None]
    speed = (30*t**2*(t-1)**2 / ((end-begin)*spec['ctrl_dt']))[:, None]
    rejected = 0
    bank = []
    for suite in suites:
        for _ in range(count):
            for _attempt in range(200):
                a, b = rng.uniform(lo, hi, size=(2, len(lo)))
                if suite == 'TRACK':
                    # Bound analytic peak velocity, including between recorded ticks.
                    scale = min(1., np.min(np.asarray(spec['velocity']) /
                                          np.maximum(1e-12, 1.875*abs(b-a)/((end-begin)*spec['ctrl_dt']))))
                    b = a+scale*(b-a)
                    q, dq = a+phase*(b-a), speed*(b-a)
                elif suite == 'STEP':
                    q = np.where(np.arange(ticks)[:, None] >= begin, b, a)
                    dq = np.zeros_like(q)  # discontinuous setpoint, not a physical velocity
                else:
                    q = np.repeat(a[None], ticks, axis=0)
                    dq = np.zeros_like(q)
                q = q.astype(np.float32)
                poses = []
                previous = None
                for frame in q:
                    # Stationary portions (all of HOLD, both STEP plateaus, and TRACK tails)
                    # repeat identical float32 configurations. Validate each distinct run once.
                    if previous is not None and np.array_equal(frame, previous):
                        poses.append(poses[-1])
                        continue
                    if np.any(frame < lo - 1e-7) or np.any(frame > hi + 1e-7) or not configuration(model, data, frame):
                        break
                    quat = np.empty(4)
                    mj.mju_mat2Quat(quat, data.site('arm_tcp_site').xmat)
                    poses.append(np.r_[data.site('arm_tcp_site').xpos, quat])
                    previous = frame
                if len(poses) == ticks:
                    bank.append((suite, q, dq.astype(np.float32), np.asarray(poses, dtype=np.float32)))
                    break
                rejected += 1
            else:
                raise ValueError(f'Could not sample {suite} after 200 tries; adjust home/radius')
    return bank, rejected


def generate(scene, output, count, ticks, radius, seed):
    model, spec = load_scene(scene)
    bank, rejected = episode_bank(model, spec, np.random.default_rng(seed), count, ticks, radius)
    return write_bank(output, spec, bank, ticks, radius, seed, rejected)


def write_bank(output, spec, bank, ticks, radius, seed, rejected):
    output.mkdir(parents=True, exist_ok=False)
    file = output/'references.npz'
    suites, q, dq, pose = zip(*bank, strict=True)
    np.savez_compressed(file, suite=suites, q=q, dq=dq, pose=pose)
    report = dict(schema=1, robot=digest(spec), sha256=sha(file), seed=seed, radius_rad=radius,
                  counts={suite: suites.count(suite) for suite in SUITES}, ticks=ticks, rejected=rejected,
                  checked_samples=len(bank)*ticks, ctrl_dt=spec['ctrl_dt'])
    save_json(output/'dataset.json', report)
    return report


def load_bank(path, spec):
    report = json.loads((path/'dataset.json').read_text())
    file = path/'references.npz'
    if report['schema'] != 1 or report['robot'] != digest(spec) or report['sha256'] != sha(file):
        raise ValueError('Dataset lineage mismatch')
    with np.load(file, allow_pickle=False) as bank:
        q, dq, pose, suite = (bank[k] for k in ('q', 'dq', 'pose', 'suite'))
    cases, ticks, n = sum(report['counts'].values()), report['ticks'], len(spec['joint_names'])
    if (q.shape != (cases, ticks, n) or dq.shape != q.shape or pose.shape != (cases, ticks, 7)
            or suite.shape != (cases,) or set(suite) != set(SUITES)
            or any(np.count_nonzero(suite == k) != report['counts'][k] for k in SUITES)
            or not all(np.isfinite(x).all() for x in (q, dq, pose))):
        raise ValueError('Invalid reference dataset')
    return list(zip(suite, q, dq, pose, strict=True)), report
