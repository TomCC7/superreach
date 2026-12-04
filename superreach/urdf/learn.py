"""CPU direct-u world-model learning for URDF-derived plants."""
from collections import deque
import json
import math

import numpy as np
import torch
from torch import nn

from ..geometry import inv, log_rotation, mul
from ..actor import sysid_head
from ..networks import build_mlp
from .data import SUITES, load_bank, episode_bank
from .runtime import Plant, actor_for, append_history, applied_commands, delay_steps
from .scene import digest, load_scene, save_json, sha

GAMMA = .99
TAU = .005
TRACKING_REWARDS = ('legacy', 'log-multiscale', 'linear-log')
TRACKING_LOG_SCALE = .003
TRACKING_LOG_WEIGHT = 2.


def tracking_config(reward, scale, weight=TRACKING_LOG_WEIGHT):
    if reward not in TRACKING_REWARDS:
        raise ValueError(f'--tracking-reward must be one of {TRACKING_REWARDS}')
    if reward == 'legacy':
        return {}  # Keep legacy training reports and checkpoints byte-identical.
    if not 1e-6 <= scale <= 1.:
        raise ValueError('--tracking-log-scale must be finite and in [1e-6, 1.0] for log rewards')
    config: dict[str, str | float] = dict(tracking_reward=reward, tracking_log_scale=scale)
    if reward == 'linear-log':
        if not 0. < weight <= 100.:
            raise ValueError('--tracking-log-weight must be finite and in (0, 100] for linear-log')
        config['tracking_log_weight'] = weight
    return config


def charb(error, eps):
    # Rationalize sqrt(error² + eps²) - eps to avoid cancellation near zero.
    radius = torch.hypot(error, torch.full_like(error, eps))
    return error*(error/(radius+eps))


def log_charb(error, eps, scale, d_ref):
    return 1-torch.log1p(charb(error, eps)/scale)/math.log1p(d_ref/scale)


def kq_loss(actor, history, pose, q, mode, issued, sigma, rng):
    perturbed = history.clone()
    perturbed[:, -1, :actor.n] += sigma*torch.randn(q.shape, generator=rng, device=q.device)
    return ((actor.rollout(perturbed, pose, q, mode)-issued)/sigma).square().sum(-1).mean()


def score(actor, state, old_state, issued, commands, r1, dqref, g0, g1, mode, tracked, dt, recipe, home):
    n = actor.n
    q, dq = state.split(n, -1)
    p, rot, jac, _ = actor.fk(q, jac=True)
    dp = g1[:, :3]-p
    eq = r1-q
    ep = dp.norm(dim=-1)
    er = log_rotation(mul(inv(rot), g1[:, 3:])).norm(dim=-1)
    joint = mode == 2
    tracking_reward = recipe.get('tracking_reward', 'legacy')
    if tracking_reward == 'linear-log':
        scale = recipe['tracking_log_scale']
        weight = recipe['tracking_log_weight']
        ratio = scale/TRACKING_LOG_SCALE
        pos = charb(ep, .0005)
        rot_err = charb(er, .002)
        joint_err = charb(eq.norm(dim=-1), .0005)
        pos_log = weight*torch.log1p(pos/scale)
        rot_log = (.4*weight)*torch.log1p(rot_err/(.015*ratio))
        joint_log = (.75*weight)*torch.log1p(joint_err/(.010*ratio))
        xyz = 5.5*(1-pos/.10)-pos_log
        eef = 3.5*(1-pos/.10)-.75*pos_log + 2.*(1-rot_err/.35)-rot_log
        joint_track = 5.5*(1-joint_err/.35)-joint_log-.5*pos_log
        reward = torch.where(joint, joint_track, torch.where(mode == 1, xyz, eef))
    elif tracking_reward == 'log-multiscale':
        scale = recipe['tracking_log_scale']
        ratio = scale/TRACKING_LOG_SCALE
        pos = log_charb(ep, .0005, scale, .10)
        rot_score = log_charb(er, .002, .015*ratio, .35)
        joint_score = log_charb(eq.norm(dim=-1), .0005, .010*ratio, .35)
        reward = torch.where(joint, 7.*joint_score+pos,
                             torch.where(mode == 1, 7.5*pos, 5.*pos+2.*rot_score))
    else:
        smooth = lambda error, width: (error.square()+width**2).sqrt()-width
        reward = torch.where(joint, 5.5*(1-smooth(eq.norm(dim=-1), .002)/.35),
                             torch.where(mode == 1, 5.5, 3.5)*(1-smooth(ep, .005)/.10))
        reward = reward + torch.where(mode == 0, 2*(1-smooth(er, .01)/.35), 0.)
        fine_weight = torch.where(joint, 1., torch.where(mode == 1, 2., 1.5))
        reward = reward + fine_weight*torch.exp(-dp.square().sum(-1)/.002**2)
        reward = reward + torch.where(joint, 1.5*torch.exp(-eq.square().sum(-1)/.003**2), 0.)
    tracking = tracked[:, None] if torch.is_tensor(tracked) else tracked
    cart_v = (jac@dq[..., None]).squeeze(-1) - tracking*(g1[:, :3]-g0[:, :3])/dt
    cart_star = dp/ep[:, None].clamp_min(1e-8)*(.35*torch.tanh(3*ep/.35))[:, None]
    reward = reward + torch.where(joint, 0., -.8*((cart_v-cart_star)/.35).square().sum(-1))
    if not recipe['disable_away']:
        rel = dq - tracking*dqref
        norm = eq.norm(dim=-1, keepdim=True)
        jstar = eq/norm.clamp_min(1e-8)*(1.5*torch.tanh(3*norm/1.5))
        reward = reward + torch.where(joint, -.8*((rel-jstar)/1.5).square().sum(-1), 0.)
        reward = reward - 8*torch.relu(torch.where(joint, (-eq*rel).sum(-1), (-dp*cart_v).sum(-1)))
    reward = reward - .05*dq.square().mean(-1) - .001*((dq-old_state[:, n:])/dt).square().mean(-1)
    reward = reward - torch.where(mode == 1, .05*(q[:, n//2:]-home[n//2:]).square().mean(-1), 0.)
    reward = reward + recipe['command_slew']*((issued-commands[0])/dt).square().mean(-1)
    reward = reward + recipe['command_accel']*((issued-2*commands[0]+commands[1])/dt**2).square().mean(-1)
    return dt*reward


def bind_dr(scene, dr):
    """Accept a bound profile or a profile path; None keeps the legacy nominal path."""
    if dr is None or hasattr(dr, 'context_dim'):
        return dr
    from .dr import load_dr
    return load_dr(scene, dr)


def context_of(plant):
    """Immutable float32 [1, C] copy of the plant's current physical context (no live views)."""
    theta = plant.theta.detach().clone().to(dtype=torch.float32).reshape(1, -1)
    if not torch.isfinite(theta).all():
        raise RuntimeError('Nonfinite physical context')
    return theta


def jsonable(value):
    return json.loads(json.dumps(value, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))


def train(scene, output, dataset=None, *, updates=8, horizon=8, seed=20261118,
          goal_source='bank', action_delay=20., obs_delay=1, kq_smooth=.01, kq_sigma=.0025,
          command_slew=-.10, command_accel=0., disable_away=False, dr=None, sysid_weight=0.,
          tracking_reward='legacy', tracking_log_scale=TRACKING_LOG_SCALE,
          tracking_log_weight=TRACKING_LOG_WEIGHT):
    tracking = tracking_config(tracking_reward, tracking_log_scale, tracking_log_weight)
    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(sysid_weight) or sysid_weight < 0 or (sysid_weight > 0 and dr is None):
        raise ValueError('--sysid-weight must be finite, nonnegative, and requires --dr-profile')
    if (updates < 1 or not 1 <= horizon <= 32 or not 0 <= obs_delay <= 2
            or not all(map(math.isfinite, (kq_smooth, kq_sigma, command_slew, command_accel)))
            or kq_smooth < 0 or not 1e-10 <= kq_sigma <= 1 or command_slew > 0 or command_accel > 0):
        raise ValueError('Invalid training recipe')
    if goal_source not in {'bank', 'online'} or (dataset is not None) != (goal_source == 'bank'):
        raise ValueError('--goal-source bank requires --dataset; online forbids it')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    np_rng = np.random.default_rng(seed+2)
    model, spec = load_scene(scene)
    dr = bind_dr(scene, dr)
    active = None if dr is None else torch.as_tensor(np.asarray(dr.active_indices, dtype=np.int64))
    if dr is not None and (dr.context_dim < 1 or active.ndim != 1 or len(set(active.tolist())) != len(active)
                           or (len(active) and not 0 <= int(active.min()) <= int(active.max()) < dr.context_dim)):
        raise ValueError('DR profile context/active columns are inconsistent')
    if sysid_weight > 0 and not len(active):
        raise ValueError('--sysid-weight needs at least one randomized (active) context column')
    bank, report = load_bank(dataset, spec) if dataset is not None else (None, None)
    plant = Plant(model, spec, seed+3) if dr is None else Plant(model, spec, seed+3, dr=dr)
    n, dt = model.nq, spec['ctrl_dt']
    cap = delay_steps(action_delay, spec)
    recipe = dict(goal_source=goal_source, max_action_delay_ms=action_delay, max_action_delay_substeps=cap,
                  max_observation_delay_frames=obs_delay, kq_smooth=kq_smooth, kq_sigma_rad=kq_sigma,
                  command_slew=command_slew, command_accel=command_accel, disable_away=disable_away,
                  horizon=horizon, seed=seed, mode_probabilities=[.4, .3, .3], actor_lr=[5e-5, 5e-6],
                  actor_lr_decay_updates=20000, actor_abi='tri-mode-direct-u-v1')
    recipe.update(tracking)
    # DR conditioning: WM sees [command delay, theta]; critic sees [command delay, obs delay, theta].
    # The nominal path keeps the original widths, RNG stream and outputs exactly.
    c = 0 if dr is None else dr.context_dim
    wm_extra, critic_extra = (0, 0) if dr is None else (1+c, 2+c)
    if dr is not None:
        recipe.update(dr_context_dim=c, dr_active_indices=active.tolist(), sysid_weight=sysid_weight,
                      world_model_context=['command_delay_substeps/substeps', 'theta'],
                      critic_context=['command_delay_substeps/substeps', 'observation_delay_frames', 'theta'])
    actor = actor_for(model, spec)
    home = torch.tensor(spec['home_q'], dtype=torch.float32)
    wm = build_mlp(3*n+wm_extra, (128, 128), 2*n)
    critic = build_mlp(4*n+10+critic_extra, (128, 128), 1)
    target = build_mlp(4*n+10+critic_extra, (128, 128), 1)
    target.load_state_dict(critic.state_dict())
    target.requires_grad_(False)
    wm_opt = torch.optim.AdamW(wm.parameters(), lr=1e-3)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=2e-4)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=2e-4)
    head = None
    if dr is not None and len(active):
        # Training-only SysID head, seeded off the global stream so weight 0 vs >0 share every other init.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+4)
            head = sysid_head(len(active))
        if sysid_weight > 0:
            actor_opt.add_param_group(dict(params=list(head.parameters())))
    replay = deque(maxlen=4096)
    counts = dict.fromkeys(('actor', 'world_model', 'critic'), 0)
    episodes = dict.fromkeys(SUITES, 0)
    delay_seen, obs_seen, rows = set(), set(), []
    tick = 0
    current = None

    def update(opt, loss, key, witness=None):
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite {key} loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for name, module in (witness or {}).items():
            grads = [p.grad.norm() for p in module.parameters() if p.grad is not None]
            witness[name] = float(torch.stack(grads).norm()) if grads else 0.
        norm = nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1., error_if_nonfinite=True)
        opt.step()
        counts[key] += 1
        return float(norm)

    def critic_input(x, pose, q, mode, prior, ctx=None):
        masks = actor.masks[mode]
        parts = (x, pose[:, :3], pose[:, 3:]*masks[:, 1:2], q*masks[:, 2:3], masks, prior)
        return torch.cat(parts if ctx is None else (*parts, ctx['critic']), -1)

    def wm_input(x, applied, ctx=None):
        return torch.cat((x, applied) if ctx is None else (x, applied, ctx['wm']), -1)

    def context(theta, delay, sensor):
        if theta is None:
            return None
        d = torch.tensor([[delay/plant.steps]], dtype=torch.float32)
        return dict(theta=theta, wm=torch.cat((d, theta), -1),
                    critic=torch.cat((d, torch.tensor([[float(sensor)]]), theta), -1))

    dr_seen = dict(resets=0, theta_min=None, theta_max=None) if dr is not None else None

    for i in range(1, updates+1):
        with torch.no_grad():
            for _ in range(32 if i == 1 else 8):
                if current is None or tick == len(current[1])-1:
                    # Online samples a fresh stationary native-FK target; no trajectory data is opened.
                    candidates = bank if bank is not None else episode_bank(model, spec, np_rng, 1, 64, .22, suites=('HOLD',))[0]
                    suite, qs, dqs, poses = candidates[int(np_rng.integers(len(candidates)))]
                    current = suite, torch.from_numpy(qs), torch.from_numpy(dqs), torch.from_numpy(poses)
                    episodes[suite] += 1
                    tick = 0
                    delay = int(torch.randint(cap+1, (), generator=rng))
                    sensor = int(torch.randint(obs_delay+1, (), generator=rng))
                    plant.reset(qs[0], delay=delay, obs_delay=sensor, noisy=True)
                    delay_seen.add(delay); obs_seen.add(sensor)
                    theta = None if dr is None else context_of(plant)
                    if dr is not None:
                        dr_seen['resets'] += 1
                        dr_seen['theta_min'] = theta if dr_seen['theta_min'] is None else torch.minimum(dr_seen['theta_min'], theta)
                        dr_seen['theta_max'] = theta if dr_seen['theta_max'] is None else torch.maximum(dr_seen['theta_max'], theta)
                suite, q, dq, goals = current
                # Fresh task mode each transition; the imagination keeps its sampled mode.
                mode = torch.bucketize(torch.rand(1, generator=rng), torch.tensor([.4, .7]))
                h, x, commands, states = plant.history, plant.state(), plant.commands, plant.states
                actor.obs_normalizer.update(h[:, -1, :-1])
                u = actor.rollout(h, goals[tick:tick+1], q[tick:tick+1], mode)
                issued = u + .025*torch.randn(u.shape, generator=rng)
                nxt = plant.step(issued)
                # Context is the episode-held truth that produced this real successor (pre-reset).
                replay.append((x, plant.mean_ctrl, nxt, h, commands, states, plant.delay, plant.obs_delay,
                               plant.bias, tick, current, mode, context(theta, plant.delay, plant.obs_delay)))
                tick += 1
        batch = [replay[j] for j in torch.randint(len(replay), (32,), generator=rng).tolist()]
        x, applied, nxt = (torch.cat(col) for col in zip(*(r[:3] for r in batch), strict=True))
        wm_ctx = None if dr is None else dict(wm=torch.cat([r[-1]['wm'] for r in batch]))
        wm_loss = (wm(wm_input(x, applied, wm_ctx))-(nxt-x)).square().mean()
        wm_norm = update(wm_opt, wm_loss, 'world_model')
        x, _, _, h, commands, states, delay, sensor, bias, start, (suite, q, dq, goals), mode, ctx = batch[0]
        aux = None
        if head is not None:
            # History-only SysID on the same real causal start as imagination; target detached.
            target_theta = ctx['theta'][:, active].detach()
            with torch.enable_grad() if sysid_weight > 0 else torch.no_grad():
                residual = head(actor.history_latent(h))-target_theta
            aux = residual.square().mean()
        end = min(start+horizon, len(q)-1)
        wm.requires_grad_(False)
        returns, inputs = [], []
        reg = None
        for t in range(start, end):
            inputs.append(critic_input(x, goals[t:t+1], q[t:t+1], mode, commands[0], ctx))
            issued = actor.rollout(h, goals[t:t+1], q[t:t+1], mode)
            if t == start and kq_smooth:
                reg = kq_loss(actor, h, goals[t:t+1], q[t:t+1], mode, issued, kq_sigma, rng)
            applied = torch.stack(applied_commands(issued, commands, delay, plant.steps)).mean(0)
            nxt = x + wm(wm_input(x, applied, ctx))
            returns.append(score(actor, nxt, x, issued, commands, q[t+1:t+2], dq[t+1:t+2],
                                 goals[t:t+1], goals[t+1:t+2], mode, suite == 'TRACK', dt, recipe, home))
            h = append_history(h, [nxt, *states][sensor], issued, bias, rng)
            commands = [issued, *commands[:-1]]
            states = [nxt, *states[:-1]]
            x = nxt
        value = target(critic_input(x, goals[end:end+1], q[end:end+1], mode, commands[0], ctx)).squeeze(-1)
        if end == len(q)-1:
            value = value*0
        objective = sum(GAMMA**j*r for j, r in enumerate(returns)) + .25*GAMMA**len(returns)*value
        loss = -objective.mean() if reg is None else -objective.mean()+kq_smooth*reg
        if aux is not None and sysid_weight > 0:
            loss = loss + sysid_weight*aux
        phase = min((i-1)/19999, 1.)
        for group in actor_opt.param_groups:
            group['lr'] = 5e-6+.5*(5e-5-5e-6)*(1+math.cos(math.pi*phase))
        witness = None if aux is None else dict(history_encoder=actor.history_encoder, sysid_head=head)
        actor_norm = update(actor_opt, loss, 'actor', witness)
        wm.requires_grad_(True)
        labels = []
        with torch.no_grad():
            for r in reversed(returns):
                value = r+GAMMA*value
                labels.append(value)
        critic_loss = nn.functional.huber_loss(critic(torch.cat(inputs).detach()).flatten(), torch.cat(labels[::-1]))
        critic_norm = update(critic_opt, critic_loss, 'critic')
        with torch.no_grad():
            for dst, src in zip(target.parameters(), critic.parameters(), strict=True):
                dst.lerp_(src, TAU)
        row = dict(update=i, actor_loss=float(loss.detach()), world_model_mse=float(wm_loss.detach()),
                   critic_loss=float(critic_loss.detach()), actor_grad=actor_norm, wm_grad=wm_norm,
                   critic_grad=critic_norm, imagined_delay_substeps=delay, imagined_observation_frames=sensor,
                   imagined_ticks=end-start, imagined_suite=suite)
        if reg is not None:
            row.update(kq_raw=float(reg.detach()), kq_weighted=kq_smooth*float(reg.detach()))
        if dr is not None:
            row.update(imagined_theta_norm=float(ctx['theta'].norm()))
        if aux is not None:
            column = residual.detach().square().mean(0)
            row.update(sysid_mse=float(aux.detach()), sysid_weighted=sysid_weight*float(aux.detach()),
                       sysid_column_mse=column.tolist(), actor_grad_history_encoder=witness['history_encoder'],
                       actor_grad_sysid_head=witness['sysid_head'])
        rows.append(row)
        if i in (1, updates) or i % 50 == 0:
            print(f"update={i} wm_mse={row['world_model_mse']:.6g} actor_loss={row['actor_loss']:.6g}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output/'actor.pt'
    lineage = dict(robot=digest(spec), dataset=None if report is None else report['sha256'], **tracking)
    torch.save(dict(schema=1, lineage=lineage, actor=actor.state_dict(), actor_updates=counts['actor']), checkpoint)
    result = dict(schema=1, device='cpu', updates=counts, recipe=recipe, lineage=lineage,
                  checkpoint_sha256=sha(checkpoint), training_episodes=episodes,
                  real_delay_substeps=sorted(delay_seen), real_observation_frames=sorted(obs_seen), metrics=rows)
    if dr is not None:
        result.update(dr=dict(provenance=jsonable(dr.provenance), context_dim=c, active_indices=active.tolist(),
                              sysid_weight=sysid_weight, resets=dr_seen['resets'],
                              theta_min=None if dr_seen['theta_min'] is None else dr_seen['theta_min'][0].tolist(),
                              theta_max=None if dr_seen['theta_max'] is None else dr_seen['theta_max'][0].tolist()))
        if head is not None:
            # Diagnostic sidecar only: actor.pt keys and the ONNX ABI never contain SysID or truth.
            sidecar = output/'sysid_head.pt'
            torch.save(dict(schema=1, active_indices=active.tolist(), weight=sysid_weight,
                            head=head.state_dict()), sidecar)
            result['dr']['sysid_head_sha256'] = sha(sidecar)
    save_json(output/'training.json', result)
    return result
