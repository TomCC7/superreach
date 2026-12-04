"""Reload an inference checkpoint and run headless native MuJoCo rollouts."""
import json
import math

import mujoco as mj
import numpy as np
import torch
from torch import nn

from .data import load_bank, SUITES
from .runtime import Plant, actor_for, delay_steps
from .scene import digest, load_scene, save_json, sha

MODES = ('EEF_6D', 'XYZ_ONLY', 'JOINT')
RECOVERY_TICKS = 10  # consecutive in-band ticks that end a post-jump recovery
RECOVERY_MARGIN_MM = 1.  # band = pre-event window TCP P95 + margin
PRE_EVENT_S = .5


def jump_metrics(err, jerr, tick, dt, failure, expected):
    """Attach/detach stress summary; recovery is right-censored at the episode horizon or failure."""
    window = max(1, round(PRE_EVENT_S/dt))
    pre, post = np.asarray(err[max(0, tick-window):tick]), np.asarray(err[tick:])
    out = dict(event_tick=tick, event_s=tick*dt, pre_event_ticks=len(pre), post_event_ticks=len(post),
               pre_event_tcp_mean_mm=float(1000*pre.mean()) if len(pre) else None,
               pre_event_tcp_p95_mm=float(1000*np.percentile(pre, 95)) if len(pre) else None,
               post_event_tcp_peak_mm=float(1000*post.max()) if len(post) else None,
               post_event_joint_rms_peak_rad=float(np.max(jerr[tick:])) if len(post) else None,
               recovery_band_mm=None, recovery_s=None, recovery_censored=True,
               censored_at_s=len(post)*dt, post_event_tail_1s_tcp_mean_mm=None)
    if not len(pre) or not len(post):
        return out
    out['post_event_peak_increase_mm'] = out['post_event_tcp_peak_mm']-out['pre_event_tcp_mean_mm']
    band = out['recovery_band_mm'] = out['pre_event_tcp_p95_mm']+RECOVERY_MARGIN_MM
    inside = 1000*post <= band
    for k in range(len(post)-RECOVERY_TICKS+1):
        if inside[k:k+RECOVERY_TICKS].all():
            out.update(recovery_s=k*dt, recovery_censored=False, censored_at_s=None)
            break
    tail = round(1/dt)
    if failure is None and len(err) == expected and len(post) >= tail:
        out['post_event_tail_1s_tcp_mean_mm'] = float(1000*post[-tail:].mean())
    return out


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


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def theta_list(plant):
    return np.asarray(plant.theta, dtype=float).reshape(-1).tolist()


@torch.no_grad()
def evaluate(scene, dataset, checkpoint, output, delays, observation_frames=0, *, dr=None,
             payload_kg=None, payload_switch_kg=None, payload_switch_tick=None):
    if output.exists():
        raise FileExistsError(output)
    if not delays or len(set(delays)) != len(delays) or not 0 <= observation_frames <= 2:
        raise ValueError('Expected unique fixed delays and 0–2 observation delay frames')
    switch = payload_switch_kg is not None or payload_switch_tick is not None
    if dr is None and (payload_kg is not None or switch):
        raise ValueError('--payload-kg and payload switches require --dr-profile')
    if switch and (payload_switch_kg is None or payload_switch_tick is None or payload_kg is None):
        raise ValueError('A payload switch needs --payload-kg, --payload-switch-kg and --payload-switch-tick')
    for kg in (payload_kg, payload_switch_kg):
        if kg is not None and (not math.isfinite(kg) or kg < 0):
            raise ValueError('Payload masses must be finite and nonnegative')
    if switch and (int(payload_switch_tick) != payload_switch_tick or payload_switch_tick < 1):
        raise ValueError('--payload-switch-tick must be a positive integer issued-command tick')
    torch.set_num_threads(1)
    model, spec = load_scene(scene)
    if dr is not None and not hasattr(dr, 'context_dim'):
        from .dr import load_dr
        dr = load_dr(scene, dr)
    actor, payload = load_policy(model, spec, checkpoint)
    bank, report = load_bank(dataset, spec)
    if switch and payload_switch_tick >= min(len(q) for _, q, _, _ in bank)-1:
        raise ValueError('--payload-switch-tick must leave at least one post-event tick in every case')
    # Resolve centered attachments before any rollout.
    row0 = None if payload_kg is None else dr.row_for_kg(payload_kg)
    row1 = None if payload_switch_kg is None else dr.row_for_kg(payload_switch_kg)
    plant = Plant(model, spec, 0) if dr is None else Plant(model, spec, 0, dr=dr)
    reset_kw = {} if dr is None else dict(payload_row=row0)
    row1_report = None if row1 is None else np.asarray(row1).tolist()
    caps = None
    if dr is not None:
        limited = plant.model.actuator_forcelimited.astype(bool) & (plant.model.actuator_forcerange[:, 1] > 0)
        caps = np.where(limited, plant.model.actuator_forcerange[:, 1], np.inf)
    rows = []
    robot = model.geom_bodyid != 0  # Includes static robot links welded to world.
    tail_ticks = round(1/spec['ctrl_dt'])
    def rms(x):
        return float(np.sqrt(np.square(x).mean())) if len(x) else None

    for ms in delays:
        delay = delay_steps(ms, spec)
        for index, (suite, q, _, pose) in enumerate(bank):
            qs, goals = torch.from_numpy(q), torch.from_numpy(pose)
            for mode_id, mode_name in enumerate(MODES):
                mode = torch.tensor([mode_id])
                plant.reset(q[0], delay=delay, obs_delay=observation_frames, **reset_kw)
                extra = {} if dr is None else dict(payload_kg=float(plant.payload_row[0]), payload_row=plant.payload_row.tolist(),
                                                            theta=theta_list(plant))
                err, rerr, jerr, issued, vel, measured, torque = [], [], [], [], [], [], []
                contact_ticks = self_contact_ticks = 0
                max_penetration = 0.
                failure = None
                for tick in range(len(q)-1):
                    if switch and tick == payload_switch_tick:
                        # Exact load change before this issued command; q/dq/time/history/queues preserved.
                        plant.switch_payload(row1)
                        extra.update(payload_switch_kg=payload_switch_kg, payload_switch_row=row1_report,
                                     theta_after_switch=theta_list(plant))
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
                    if caps is not None:
                        torque.append(np.abs(plant.data.actuator_force)/caps)
                    contacts = [c for c in plant.data.contact if c.dist < 0]
                    contact_ticks += bool(contacts)
                    depth = max((-float(c.dist) for c in contacts if min(c.geom) >= 0
                                 and robot[c.geom[0]] and robot[c.geom[1]]), default=0.)
                    self_contact_ticks += depth > 0
                    max_penetration = max(max_penetration, depth)
                # Permanent 30 mm TCP tracking tube, including moving TRACK targets.
                # Failed/incomplete/unsettled cases are censored at the horizon.
                settling = None
                if failure is None and len(err) == len(q)-1:
                    outside = np.flatnonzero(np.asarray(err) > .030)
                    first = int(outside[-1]+1) if outside.size else 0
                    if len(err)-first >= round(.5/spec['ctrl_dt']):
                        settling = (first+1)*spec['ctrl_dt']
                if dr is not None:
                    ratio = np.asarray(torque).reshape(-1, model.nu)
                    extra.update(torque_cap_ratio_peak=ratio.max(0).tolist() if len(ratio) else None,
                                 torque_cap_ratio_tail_1s_peak=(ratio[-tail_ticks:].max(0).tolist()
                                                                if len(ratio) >= tail_ticks > 0 else None))
                    if switch:
                        extra['jump'] = jump_metrics(err, jerr, payload_switch_tick, spec['ctrl_dt'], failure, len(q)-1)
                rows.append(dict(**extra, settling_s=settling, case=index, suite=str(suite), mode=mode_name, requested_delay_ms=ms,
                                 delay_substeps=delay, effective_delay_ms=1000*delay*spec['sim_dt'],
                                 observation_delay_frames=observation_frames, ticks=len(err), expected_ticks=len(q)-1,
                                 simulated_s=len(err)*spec['ctrl_dt'], failure=failure, contact_ticks=contact_ticks,
                                 self_contact_ticks=self_contact_ticks, max_self_penetration_mm=1000*max_penetration,
                                 tcp_final_1s_mean_mm=(float(1000*np.mean(err[-tail_ticks:]))
                                                       if len(err) == len(q)-1 and len(err) >= tail_ticks > 0 else None),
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
            if switch:
                groups[-1].update(jump_censored=sum(r['jump']['recovery_censored'] for r in group),
                                  jump_peak_increase_mean_mm=mean_or_none(
                                      [r['jump'].get('post_event_peak_increase_mm') for r in completed]))
    result = dict(schema=1, device='cpu', mujoco=mj.__version__, checkpoint_sha256=sha(checkpoint),
                  actor_updates=payload['actor_updates'], robot=digest(spec), dataset_sha256=report['sha256'],
                  held_out_dataset=payload['lineage']['dataset'] != report['sha256'] if payload['lineage']['dataset'] else None,
                  ctrl_dt=spec['ctrl_dt'], sim_dt=spec['sim_dt'], cases=len(rows),
                  failures=sum(r['failure'] is not None for r in rows), ticks=sum(r['ticks'] for r in rows),
                  results=rows, by_delay_suite=groups)
    if dr is not None:
        result['dr'] = dict(provenance=json.loads(json.dumps(dr.provenance, default=str)), payload_kg=payload_kg,
                            payload_row=None if row0 is None else np.asarray(row0).tolist(), sampled_payload=row0 is None, payload_switch_kg=payload_switch_kg,
                            payload_switch_row=row1_report, payload_switch_tick=payload_switch_tick,
                            recovery=dict(consecutive_ticks=RECOVERY_TICKS, band='pre_event_tcp_p95_mm+margin',
                                          margin_mm=RECOVERY_MARGIN_MM, pre_event_window_s=PRE_EVENT_S,
                                          censoring='episode horizon or failure'),
                            truth_passed_to_policy=False)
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
    # Optional provenance sidecar; policy.json and the ONNX ABI stay identical for DR and nominal fits.
    training = checkpoint.parent/'training.json'
    if training.exists():
        meta = json.loads(training.read_text())
        if 'dr' in meta and meta.get('checkpoint_sha256') == result['checkpoint_sha256']:
            save_json(output/'provenance.json', dict(schema=1, checkpoint_sha256=result['checkpoint_sha256'],
                                                     training_sha256=sha(training), dr=meta['dr'],
                                                     sysid_head_in_onnx=False, theta_input_in_onnx=False))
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
