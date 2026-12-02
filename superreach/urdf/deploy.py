"""Reload an inference checkpoint and run headless native MuJoCo rollouts."""
import mujoco as mj
import numpy as np
import torch
from torch import nn

from .data import load_bank, SUITES
from .runtime import Plant, actor_for, delay_steps
from .scene import digest, load_scene, save_json, sha

MODES = ('EEF_6D', 'XYZ_ONLY', 'JOINT')


def load_policy(model, spec, checkpoint):
    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if payload.get('schema') != 1 or payload['lineage']['robot'] != digest(spec) or payload['actor_updates'] < 1:
        raise ValueError('Checkpoint robot lineage or schema mismatch')
    actor = actor_for(model, spec).eval()
    for key, value in actor.fk.state_dict().items():
        torch.testing.assert_close(payload['actor']['fk.'+key], value, rtol=0, atol=0)
    actor.load_state_dict(payload['actor'], strict=True)
    if not all(torch.isfinite(v).all() for v in actor.state_dict().values()):
        raise ValueError('Checkpoint contains nonfinite weights')
    return actor, payload


@torch.no_grad()
def evaluate(scene, dataset, checkpoint, output, delays, observation_frames=0):
    if output.exists():
        raise FileExistsError(output)
    if not delays or len(set(delays)) != len(delays) or not 0 <= observation_frames <= 2:
        raise ValueError('Expected unique fixed delays and 0–2 observation delay frames')
    torch.set_num_threads(1)
    model, spec = load_scene(scene)
    actor, payload = load_policy(model, spec, checkpoint)
    bank, report = load_bank(dataset, spec)
    plant = Plant(model, spec, 0)
    rows = []
    def rms(x):
        return float(np.sqrt(np.square(x).mean())) if len(x) else None

    for ms in delays:
        delay = delay_steps(ms, spec)
        for index, (suite, q, _, pose) in enumerate(bank):
            qs, goals = torch.from_numpy(q), torch.from_numpy(pose)
            for mode_id, mode_name in enumerate(MODES):
                mode = torch.tensor([mode_id])
                plant.reset(q[0], delay=delay, obs_delay=observation_frames)
                err, rerr, jerr, issued, vel, measured = [], [], [], [], [], []
                contact_ticks = 0
                failure = None
                for tick in range(len(q)-1):
                    u = actor.rollout(plant.history, goals[tick:tick+1], qs[tick:tick+1], mode)
                    try:
                        plant.step(u)
                    except (ValueError, RuntimeError) as exc:
                        failure = str(exc)
                        break
                    # Time t command produces time t+1 measured state; score against t+1 reference.
                    tcp = plant.data.site('arm_tcp_site')
                    quat = np.empty(4)
                    mj.mju_mat2Quat(quat, tcp.xmat)
                    err.append(np.linalg.norm(tcp.xpos-pose[tick+1, :3]))
                    rerr.append(np.degrees(2*np.arccos(np.clip(abs(quat@(pose[tick+1, 3:].astype(float)/np.linalg.norm(pose[tick+1, 3:].astype(float)))), 0., 1.))))
                    jerr.append(np.sqrt(np.mean((plant.data.qpos-q[tick+1])**2)))
                    issued.append(u.numpy()[0]); vel.append(plant.data.qvel.copy()); measured.append(plant.data.qpos.copy())
                    contact_ticks += int(any(c.dist < 0 for c in plant.data.contact))
                rows.append(dict(case=index, suite=str(suite), mode=mode_name, requested_delay_ms=ms,
                                 delay_substeps=delay, effective_delay_ms=1000*delay*spec['sim_dt'],
                                 observation_delay_frames=observation_frames, ticks=len(err), expected_ticks=len(q)-1,
                                 simulated_s=len(err)*spec['ctrl_dt'], failure=failure, contact_ticks=contact_ticks,
                                 tcp_mean_mm=float(1000*np.mean(err)) if err else None,
                                 tcp_p95_mm=float(1000*np.percentile(err, 95)) if err else None,
                                 orientation_mean_deg=float(np.mean(rerr)) if rerr else None,
                                 joint_rms_rad=rms(jerr), issued_slew_rms_rad_s=rms(np.diff(issued, axis=0)/spec['ctrl_dt']) if issued else None,
                                 joint_accel_rms_rad_s2=rms(np.diff(vel, axis=0)/spec['ctrl_dt']) if vel else None,
                                 joint_jitter_rms_rad=rms(np.diff(measured, n=2, axis=0)/np.sqrt(6)) if measured else None))
    groups = []
    for ms in delays:
        for suite in SUITES:
            group = [r for r in rows if r['requested_delay_ms'] == ms and r['suite'] == suite]
            completed = [r for r in group if r['failure'] is None]
            groups.append(dict(delay_ms=ms, suite=suite, cases=len(group), failures=len(group)-len(completed),
                               completed_only_mean_tcp_p95_mm=float(np.mean([r['tcp_p95_mm'] for r in completed])) if completed else None))
    result = dict(schema=1, device='cpu', mujoco=mj.__version__, checkpoint_sha256=sha(checkpoint),
                  actor_updates=payload['actor_updates'], robot=digest(spec), dataset_sha256=report['sha256'],
                  held_out_dataset=payload['lineage']['dataset'] != report['sha256'] if payload['lineage']['dataset'] else None,
                  ctrl_dt=spec['ctrl_dt'], sim_dt=spec['sim_dt'], cases=len(rows),
                  failures=sum(r['failure'] is not None for r in rows), ticks=sum(r['ticks'] for r in rows),
                  results=rows, by_delay_suite=groups)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, result)
    return result


class ExportActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, history, goal_pose, goal_q, mode):
        return self.actor.rollout(history, goal_pose, goal_q, mode)


def export(scene, checkpoint, output):
    model, spec = load_scene(scene)
    actor, payload = load_policy(model, spec, checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    home = torch.tensor(spec['home_q'])[None]
    history = torch.cat((home, torch.zeros_like(home), home, torch.ones(1, 1)), -1)[:, None].repeat(1, 16, 1)
    pose = torch.cat(actor.fk(home), -1)
    filename = output/'actor.onnx'
    names = ['history', 'goal_pose', 'goal_q', 'mode']
    torch.onnx.export(ExportActor(actor), (history, pose, home, torch.zeros(1, dtype=torch.long)), filename,
                      input_names=names, output_names=['issued_q'], opset_version=17, dynamo=False,
                      dynamic_axes={name: {0: 'batch'} for name in [*names, 'issued_q']})
    result = dict(schema=1, onnx_sha256=sha(filename), checkpoint_sha256=sha(checkpoint), robot=digest(spec),
                  control_dt=spec['ctrl_dt'], joint_names=spec['joint_names'], actor_updates=payload['actor_updates'],
                  history=['q_rad', 'dq_rad_s', 'previous_issued_q_rad', 'valid'], history_frames=16,
                  goal_pose=['x_m', 'y_m', 'z_m', 'qw', 'qx', 'qy', 'qz'], modes=dict(enumerate(MODES)),
                  inputs=dict(history=['batch', 16, 3*model.nq+1], goal_pose=['batch', 7],
                              goal_q=['batch', model.nq], mode=['batch']),
                  output=dict(issued_q=['batch', model.nq]))
    save_json(output/'policy.json', result)
    return result


def write_plot(result, output):
    """Portable SVG summary of completed cases; failed cases stay in the legend."""
    groups = result['by_delay_suite']
    delays = sorted({r['delay_ms'] for r in groups})
    scale = max((r['completed_only_mean_tcp_p95_mm'] or 0 for r in groups), default=1) or 1
    colors = dict(zip(SUITES, ('#2563eb', '#db6427', '#12805b'), strict=True))
    width = max(690, len(delays)*105+140)
    x = {ms: 78+i*(width-120)/max(1, len(delays)-1) for i, ms in enumerate(delays)}
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="360" viewBox="0 0 {width} 360">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" fill="#202636" font-size="14">',
             '<text x="20" y="24" font-weight="bold">Mean case TCP P95 (mm), completed cases only</text>',
             f'<text x="20" y="47">Incomplete: {result["failures"]} / {result["cases"]} cases</text>']
    for frac in (0., .25, .5, .75, 1.):
        y = 285-208*frac
        lines.extend([f'<path d="M70 {y} H{width-20}" stroke="#ddd"/>',
                      f'<text x="64" y="{y+4}" text-anchor="end">{scale*frac:.3g}</text>'])
    for ms in delays:
        lines.append(f'<text x="{x[ms]}" y="305" text-anchor="middle">{ms:g} ms</text>')
    for index, (suite, color) in enumerate(colors.items()):
        subset = [r for r in groups if r['suite'] == suite and r['completed_only_mean_tcp_p95_mm'] is not None]
        for r in subset:
            px = x[r['delay_ms']] + 7*(index-1)
            py = 285-208*r['completed_only_mean_tcp_p95_mm']/scale
            lines.append(f'<circle cx="{px}" cy="{py}" r="4" fill="{color}"/>')
        lines.append(f'<text x="{80+120*index}" y="337" fill="{color}">{suite}</text>')
    lines.append('</g></svg>')
    with output.open('x') as f:
        f.write('\n'.join(lines)+'\n')
