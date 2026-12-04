"""Batched URDF SuperMimic: native collection, open-loop dynamics fit, and actor BPTT."""
from importlib.metadata import version
import json
import math
import os
import time

import mujoco as mj
import numpy as np
import torch
from torch import nn

from ..actor import sysid_head
from ..networks import build_mlp
from .gpu_mechanics import (ACTOR_HORIZON, CLIP_NORM, MODE_PROBABILITIES, REPLAY_TICKS,
                            SWITCH_PROBABILITY, WM_LONG_STEPS, WM_MINIBATCHES, WM_SHORT_STEPS,
                            WM_WARMUP_CALLS, CapturedUpdate, Dynamics, Replay, build_optimizers,
                            dynamics_loss, mode_at, sample_dynamics, schedule, staggered_ticks, switch_ticks)
from .data import SUITES, episode_bank, load_bank
from .learn import GAMMA, TAU, TRACKING_LOG_SCALE, TRACKING_LOG_WEIGHT, kq_loss, score, tracking_config
from .gpu_dr import RecipeBank, attach, context_groups, njmax_budget
from .runtime import actor_for, append_history, delay_steps
from .scene import digest, load_scene, save_json, sha


def simulation_api(required=True):
    if not torch.cuda.is_available():
        if required:
            raise ValueError('CUDA is unavailable; install CUDA-enabled PyTorch and expose an NVIDIA GPU')
        return None
    try:
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
    except (ImportError, OSError) as exc:
        if required:
            raise ValueError('Install the URDF GPU extra (mjlab and mujoco-warp); see docs/gpu-training.md') from exc
        return None
    return MujocoCfg, Simulation, SimulationCfg


def lane_at(queue, index):
    """Select a different time index for each lane, retaining action gradients."""
    return queue[torch.arange(len(index), device=index.device), index]


def push(queue, newest):
    return torch.cat((newest[:, None], queue[:, :-1]), dim=1)


def delay_weights(delay, substeps, width):
    """Fractions of one control period served by each command (newest first)."""
    offset = delay[:, None] - torch.arange(width, device=delay.device)*substeps
    return (substeps-offset.abs()).clamp_min(0).float()/substeps


class BatchedPlant:
    """Warp worlds. With a device ``RecipeBank`` (``dr``), every world owns its own
    physical model rows; resets gather native-derived recipe rows for the reset
    lanes only, on the device, before the captured reset/forward graphs run."""
    def __init__(self, model, spec, worlds, device, api, dr=None):
        MujocoCfg, Simulation, SimulationCfg = api
        opt = model.opt
        # Retain prepared-scene solver, integration, and gravity settings.
        cfg = MujocoCfg(timestep=opt.timestep, impratio=opt.impratio, gravity=tuple(opt.gravity),
                        iterations=opt.iterations, tolerance=opt.tolerance, ls_iterations=opt.ls_iterations,
                        ls_tolerance=opt.ls_tolerance, ccd_iterations=opt.ccd_iterations)
        # DR frictionloss adds rows the zero-friction njmax heuristic never saw.
        self.njmax = None if dr is None else njmax_budget(model)
        sim_cfg = SimulationCfg(mujoco=cfg) if dr is None else SimulationCfg(mujoco=cfg, njmax=self.njmax)
        self.sim = Simulation(worlds, sim_cfg, model, str(device))
        self.data = self.sim.data
        self.steps = spec['substeps']
        self.dt = spec['ctrl_dt']
        self.dr = dr
        if dr is not None:
            # Expansion (and the meaninertia statistic) finishes before the final
            # capture; the views below are the fixed addresses those graphs read.
            self.fields, self.warp_stream = attach(self.sim, model, dr)

    def state(self):
        # mjlab proxies are not recursively unwrapped in nested Torch arguments.
        return torch.cat((self.data.qpos[:], self.data.qvel[:]), -1)

    def reset(self, q, ids=None, recipe=None):
        if self.dr is None:
            return self._reset(q, ids)
        if ids is not None and not len(ids):
            return self.state()[ids]
        if recipe is None:
            raise ValueError('A physical-DR plant reset needs one recipe per reset lane')
        caller = torch.cuda.current_stream()
        self.warp_stream.wait_stream(caller)
        # Both the Torch model/state writes and mjlab launches use the Warp stream.
        with torch.cuda.stream(self.warp_stream):
            self.dr.write(self.fields, recipe, ids)
            state = self._reset(q, ids)
        caller.wait_stream(self.warp_stream)
        for tensor in (q, recipe, ids):
            if tensor is not None:
                tensor.record_stream(self.warp_stream)
        state.record_stream(caller)
        return state

    def _reset(self, q, ids):
        self.sim.reset(ids)
        lanes = slice(None) if ids is None else ids
        self.data.qpos[lanes] = q
        self.data.ctrl[lanes] = q
        self.sim.forward()
        return self.state()[lanes]

    @torch.no_grad()
    def constraint_witness(self):
        """[max nefc, max frictionloss rows in one world, max |qfrc_constraint|] on the device."""
        nefc = self.data.nefc[:]
        kind = self.data.efc.type[:]
        rows = torch.arange(kind.shape[-1], device=kind.device) < nefc[:, None]
        friction = ((kind == int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF)) & rows).sum(-1)
        return torch.stack((nefc.amax().float(), friction.amax().float(), self.data.qfrc_constraint[:].abs().amax()))

    def step(self, queue, delay, *, validation=None):
        end = self.data.time + self.dt
        for sub in range(self.steps):
            index = (delay + self.steps - 1 - sub)//self.steps
            self.data.ctrl.copy_(lane_at(queue, index))
            self.sim.step()
        state = self.state()
        valid = (torch.isfinite(state).all() & torch.isfinite(queue[:, 0]).all()
                 & (self.data.qvel.abs().amax() <= 1e4)
                 & torch.isclose(self.data.time, end, atol=self.dt*.001, rtol=1e-5).all())
        if validation is not None:
            validation.logical_and_(valid)
        elif not valid:
            raise RuntimeError('MuJoCo Warp rollout diverged or reset')
        return state


def goals_at(actor, refs, case, tick, code, mode):
    qs, _, poses, _ = refs
    q, pose = qs[case, tick], poses[case, tick]
    # As in N53, switching episodes share one FK-consistent target across modes.
    p, r = actor.fk(q)
    exact = torch.cat((p, r), -1)
    return q, torch.where(((code//9 < qs.shape[1]-1) | (mode == 2))[:, None], exact, pose)


def imagine(actor, wm, critic, target, starts, refs, home, recipe, rng, clearance=None, sysid=None):
    state, h, commands, states, delay, sensor, bias, tick, case, code = (
        starts[k][0] for k in ('state', 'history', 'commands', 'states', 'delay', 'sensor', 'bias', 'tick', 'case', 'mode_code'))
    # Episode-held physical truth of the real start (never shown to the actor). The
    # same theta conditions every imagined WM step, critic/target input and the real TD.
    context = (starts['theta'][0],) if 'theta' in starts else ()
    qs, dqs, poses, suites = refs
    last = qs.shape[1]-1
    horizon, dt = recipe['horizon'], recipe['ctrl_dt']
    weights = delay_weights(delay, recipe['substeps'], commands.shape[1]+1)
    delay_ctx = delay / recipe['substeps']

    def inputs(x, pose, q, prior, mode):
        masks = actor.masks[mode]
        return torch.cat((x, pose[:, :3], pose[:, 3:]*masks[:, 1:2], q*masks[:, 2:3], masks,
                          prior, delay_ctx[:, None], sensor[:, None], *context), -1)

    returns, observations, active, terminals = [], [], [], []
    predicted_q = []
    mode = mode_at(code, tick)
    q, pose = goals_at(actor, refs, case, tick, code, mode)
    reg = None
    for t in range(horizon):
        alive = tick < last
        next_tick = (tick+1).clamp_max(last)
        next_mode = mode_at(code, next_tick)
        q1, next_pose = goals_at(actor, refs, case, next_tick, code, next_mode)
        # Score the transition in the mode that issued its command.
        g1 = next_pose  # Scheduled switches use the same FK target on both sides.
        observations.append(inputs(state, pose, q, commands[:, 0], mode))
        issued = actor.rollout(h, pose, q, mode)
        if t == 0 and recipe['kq_smooth']:
            reg = kq_loss(actor, h, pose, q, mode, issued, recipe['kq_sigma_rad'], rng)
        queue = torch.cat((issued[:, None], commands), 1)
        applied = (queue*weights[..., None]).sum(dim=1)
        nxt = wm(state, applied, delay_ctx, *context)
        reward = score(actor, nxt, state, issued, [commands[:, 0], commands[:, 1]], q1,
                       dqs[case, next_tick], pose, g1, mode, suites[case] == 2, dt, recipe, home)
        returns.append(torch.where(alive, reward, 0.))
        if clearance is not None:
            predicted_q.append(nxt[..., :clearance.nq])
        active.append(alive)
        terminals.append(next_tick == last)
        h = append_history(h, lane_at(torch.cat((nxt[:, None], states), 1), sensor), issued, bias, rng)
        states, commands = push(states, nxt), queue[:, :-1]
        state, tick, q, pose, mode = nxt, next_tick, q1, next_pose, next_mode

    prior = inputs(state, pose, q, commands[:, 0], mode)
    value_cap = dt*9/(1-GAMMA)
    final = target(prior).squeeze(-1).clamp(max=value_cap)
    collision_logs = {}
    fk_weight, margin = recipe.get('self_collision_fk_weight', 0.), recipe.get('self_collision_margin', 0.)
    if clearance is not None:
        mask = torch.stack(active)
        raw = torch.where(mask, clearance.penalty(torch.stack(predicted_q), margin), 0.)
        rates = fk_weight*raw
        returns = [r-dt*p for r, p in zip(returns, rates.unbind(0), strict=True)]
        collision_logs.update(fk_penalty_m2=(raw.sum()/mask.sum()).detach(),
                              fk_reward_rate=(rates.sum()/mask.sum()).detach())
    actor_return = sum(GAMMA**t*r for t, r in enumerate(returns)) + .25*GAMMA**horizon*torch.where(tick < last, final, 0.)
    loss = -actor_return.mean()
    logs = dict(imagined_return=actor_return.mean().detach())
    if reg is not None:
        weighted = recipe['kq_smooth']*reg
        loss = loss + weighted
        logs.update(kq_raw=reg.detach(), kq_weighted=weighted.detach())
    if sysid is not None:
        # History-only SysID on the same real causal start; the target is detached,
        # the encoder output and history are not. Weight 0 is a logged control.
        aux_weight = sysid['weight']
        with torch.set_grad_enabled(bool(aux_weight) and torch.is_grad_enabled()):
            residual = sysid['head'](actor.history_latent(starts['history'][0])) - context[0][:, sysid['active']].detach()
        square = residual.square()
        aux = square.mean()
        if aux_weight:
            loss = loss + aux_weight*aux
        logs.update(sysid_mse=aux.detach(), sysid_weighted=(aux_weight*aux).detach())
        for name, cols in sysid['groups'].items():
            logs[f'sysid_mse_{name}'] = square[:, cols].mean().detach()
            # Residual RMS in the profile's physical units (normalized theta times scale).
            logs[f'sysid_rms_{name}'] = (square[:, cols]*sysid['scale'][cols].square()).mean().sqrt().detach()

    # GAE on imagined transitions, resetting the recursion at reference end.
    features = torch.stack(observations).detach()
    with torch.no_grad():
        values = target(features).squeeze(-1)
        gae, after, labels = 0., final.detach(), []
        for t in reversed(range(horizon)):
            discount = GAMMA*(~terminals[t])
            gae = returns[t] + discount*(after+.95*gae) - values[t]
            labels.append((gae+values[t]).clamp(max=value_cap))
            after = values[t]
    err = nn.functional.huber_loss(critic(features).squeeze(-1), torch.stack(labels[::-1]), reduction='none')
    mask = torch.stack(active)
    critic_loss = torch.where(mask, err, 0.).sum()/mask.sum()
    if clearance is not None:
        with torch.no_grad():
            x, cmd, old, real_next = (starts[k][0] for k in ('state', 'issued', 'commands', 'next_state'))
            tick0 = starts['tick'][0]
            tick1 = tick0+1
            mode0, mode1 = mode_at(code, tick0), mode_at(code, tick1)
            _, pose0 = goals_at(actor, refs, case, tick0, code, mode0)
            q1, pose1 = goals_at(actor, refs, case, tick1, code, mode1)
            real_reward = score(actor, real_next, x, cmd, [old[:, 0], old[:, 1]], q1,
                                dqs[case, tick1], pose0, pose1, mode0, suites[case] == 2, dt, recipe, home)
            real_raw = clearance.penalty(real_next[..., :clearance.nq], margin)
            real_rate = fk_weight*real_raw
            v = target(inputs(real_next, pose1, q1, cmd, mode1)).squeeze(-1).clamp(max=value_cap)
            td = (real_reward - dt*real_rate + GAMMA*torch.where(tick1 < last, v, 0.)).clamp(max=value_cap)
            collision_logs.update(fk_real_penalty_m2=real_raw.mean(), fk_real_reward_rate=real_rate.mean())
        critic_loss = .5*(critic_loss + nn.functional.huber_loss(critic(features[0]).squeeze(-1), td))
    return loss, critic_loss, {**logs, **collision_logs}


def write_status(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def train_cuda(scene, output, dataset=None, *, updates=20000, horizon=ACTOR_HORIZON, seed=20261118,
               goal_source='bank', action_delay=20., obs_delay=1, kq_smooth=.01, kq_sigma=.0025,
               command_slew=-.10, command_accel=0., disable_away=True, num_envs=2048,
               wm_batch=512, actor_batch=1024, lr_scale=1.0, self_collision_fk_weight=0.,
               self_collision_margin=.03, self_collision_fit=None, api=None, dr=None, sysid_weight=0.,
               dr_recipes=16384, tracking_reward='legacy', tracking_log_scale=TRACKING_LOG_SCALE,
               tracking_log_weight=TRACKING_LOG_WEIGHT):
    tracking = tracking_config(tracking_reward, tracking_log_scale, tracking_log_weight)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not math.isfinite(sysid_weight) or sysid_weight < 0 or (sysid_weight > 0 and dr is None):
        raise ValueError('--sysid-weight must be finite, nonnegative, and requires --dr-profile')
    if dr is not None and (not isinstance(dr_recipes, int) or dr_recipes < 1):
        raise ValueError('dr_recipes must be a positive integer')
    if (updates < 1 or num_envs < 1 or wm_batch < 1 or actor_batch < 1
            or not math.isfinite(lr_scale) or lr_scale <= 0
            or not all(math.isfinite(x) and x >= 0 for x in (self_collision_fk_weight, self_collision_margin))
            or not 1 <= horizon <= 32 or not 0 <= obs_delay <= 2
            or not 0 <= seed < 2**32-3 or not math.isfinite(kq_smooth) or kq_smooth < 0
            or not 1e-10 <= kq_sigma <= 1 or not all(math.isfinite(x) and x <= 0 for x in (command_slew, command_accel))):
        raise ValueError('Invalid GPU training recipe')
    if goal_source not in {'bank', 'online'} or (dataset is not None) != (goal_source == 'bank'):
        raise ValueError('--goal-source bank requires --dataset; online forbids it')
    api = api or simulation_api()
    device = torch.device('cuda', torch.cuda.current_device())
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed+1)
    np_rng = np.random.default_rng(seed+2)
    model, spec = load_scene(scene)
    bank = head = None
    if dr is not None:
        if not hasattr(dr, 'context_dim'):
            from .dr import load_dr

            dr = load_dr((model, spec), dr)
        # Native-derived combined recipes (independent numpy streams; no torch RNG use).
        bank = RecipeBank(model, dr, dr_recipes, seed+5)
        if sysid_weight > 0 and not len(bank.active):
            raise ValueError('--sysid-weight needs at least one randomized (active) context column')
    clearance = None
    fit_digest = None
    if self_collision_fit is not None and not self_collision_fk_weight:
        raise ValueError('A tight FK fit requires positive weight')
    if self_collision_fk_weight:
        from .fk_clearance import FKClearance, load_tight_clearance

        if self_collision_fit is None:
            clearance = FKClearance(model)
        else:
            fit = json.loads(self_collision_fit.read_bytes())
            if fit['robot'] != digest(spec):
                raise ValueError('FK fit robot mismatch')
            fit_digest = digest(fit)
            clearance = load_tight_clearance(model, fit)
        clearance = clearance.to(device=device, dtype=torch.float32)
        if not clearance.pairs:
            raise ValueError('FK clearance enabled but no eligible self-collision pairs')
    goals, report = load_bank(dataset, spec) if dataset is not None else (None, None)
    n, dt, steps = model.nq, spec['ctrl_dt'], spec['substeps']
    cap = delay_steps(action_delay, spec)
    prior_width = max(2, (cap+steps-1)//steps)
    obs_width = max(1, obs_delay)
    if bank is not None:
        bank.to(device)
    plant = BatchedPlant(model, spec, num_envs, device, api, bank)
    context_dim = 0 if bank is None else bank.context_dim
    actor = actor_for(model, spec).to(device)
    wm = Dynamics(n, dt, context_dim).to(device)
    critic = build_mlp(4*n+12+context_dim, (128, 128), 1).to(device)
    target = build_mlp(4*n+12+context_dim, (128, 128), 1).to(device).requires_grad_(False)
    target.load_state_dict(critic.state_dict())
    wm_lr = critic_lr = 2e-4 * lr_scale
    actor_lr_max, actor_lr_min = 5e-5 * lr_scale, 5e-6 * lr_scale
    wm_opts = build_optimizers(wm, wm_lr)
    actor_opts = build_optimizers(actor, actor_lr_max)
    sysid = None
    if bank is not None and len(bank.active):
        # Training-only head, initialized off the global stream (as on CPU) so weight 0
        # and weight > 0 share every other initialization. Never part of actor.pt/ONNX.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+4)
            head = sysid_head(len(bank.active))
        head = head.to(device)
        if sysid_weight > 0:
            actor_opts = actor_opts + build_optimizers(head, actor_lr_max)
        sysid = dict(head=head, active=bank.active_index, weight=float(sysid_weight),
                     groups={k: v.to(device) for k, v in context_groups(dr.context_names, bank.active).items()},
                     scale=dr.context_scale.to(device, torch.float32)[bank.active_index])
    critic_opts = build_optimizers(critic, critic_lr)
    home = torch.tensor(spec['home_q'], dtype=torch.float32, device=device)
    capacity = REPLAY_TICKS
    long_batch = 64
    exploration_std = .003  # N53 collection noise in absolute command radians.
    recipe = dict(goal_source=goal_source, max_action_delay_ms=action_delay, max_action_delay_substeps=cap,
                  exploration_std_rad=exploration_std, wm_prediction='state_rate', wm_normalization_eps=.01,
                  wm_hidden_dims=[512, 512, 512],
                  max_observation_delay_frames=obs_delay, kq_smooth=kq_smooth, kq_sigma_rad=kq_sigma,
                  command_slew=command_slew, command_accel=command_accel, disable_away=disable_away,
                  horizon=horizon, seed=seed, mode_probabilities=MODE_PROBABILITIES, actor_lr=[actor_lr_max, actor_lr_min],
                  actor_lr_decay_updates=20000, actor_abi='tri-mode-direct-u-v1', ctrl_dt=dt, substeps=steps,
                  num_envs=num_envs, replay_ticks=capacity, wm_batch=wm_batch, actor_batch=actor_batch,
                  wm_minibatches=WM_MINIBATCHES, wm_long_batch=long_batch, wm_long_ranked_fraction=.25,
                  wm_warmup_calls=WM_WARMUP_CALLS, clip_norm=CLIP_NORM, optimizer='Muon+Adam',
                  switch_probability=SWITCH_PROBABILITY, staggered_resets=True)
    recipe.update(tracking)
    if lr_scale != 1.0:
        recipe.update(lr_scale=lr_scale, wm_lr=wm_lr, critic_lr=critic_lr)
    if clearance is not None:
        recipe.update(self_collision_fk_weight=self_collision_fk_weight, self_collision_margin=self_collision_margin,
                      fk_proxy='enclosing_capsule_and_obb_face_bound_v1', fk_geom_pairs=clearance.pairs, critic_real_td_mix=.5)
        if fit_digest is not None:
            recipe.update(fk_proxy=fit['proxy'], fk_fit_digest=fit_digest,
                          fk_pair_margins=fit['margins'])
    if bank is not None:
        recipe.update(dr_profile=dr.provenance['profile'], dr_profile_digest=dr.provenance['profile_digest'],
                      dr_bank_sha256=bank.sha256, dr_recipes=dr_recipes, dr_context_dim=context_dim,
                      dr_active_indices=bank.active.tolist(), sysid_weight=sysid_weight,
                      world_model_context=['command_delay_substeps/substeps', 'theta'],
                      critic_context=['command_delay_substeps/substeps', 'observation_delay_frames', 'theta'],
                      dr_njmax=plant.njmax, dr_witness_lanes=dict(zip(('0', '1'), (0., bank.anchors_kg[-1])))
                      if num_envs >= 2 else {})
    if goals is None:
        # Rotate fresh contact-screened HOLD targets. Replay owns the old reference IDs until
        # eviction; keep a rolling pool larger than the retained number of episodes.
        ticks = 64
        slots = capacity//(ticks-1)+2
        pool = slots*num_envs
        qs = torch.empty((pool, ticks, n), device=device)
        refs = (qs, torch.zeros_like(qs), torch.empty((pool, ticks, 7), device=device),
                torch.zeros(pool, dtype=torch.long, device=device))
    else:
        suites, q, dq, pose = zip(*goals, strict=True)
        refs = tuple(torch.as_tensor(np.stack(x), dtype=torch.float32, device=device) for x in (q, dq, pose)) + (
            torch.tensor([SUITES.index(s) for s in suites], device=device),)
        ticks = refs[0].shape[1]
    qs, _, poses, suites = refs
    length = ticks-1
    if length < 2:
        raise ValueError('CUDA training requires at least three reference frames')
    replay = Replay(capacity, device, episode_ticks=length)
    short = min(WM_SHORT_STEPS, length)
    long = min(WM_LONG_STEPS, length)
    recipe.update(wm_short_frames=short+1, wm_long_frames=long+1, switch_ticks=switch_ticks(length))
    tick = staggered_ticks(num_envs, length, device, rng)
    lane_ids = torch.arange(num_envs, device=device)
    case, delay, sensor, code, generation = (torch.zeros_like(tick) for _ in range(5))
    bias = torch.empty((num_envs, n), device=device)
    history = torch.empty((num_envs, 16, 3*n+1), device=device)
    states = torch.empty((num_envs, obs_width, 2*n), device=device)
    commands = torch.empty((num_envs, prior_width, n), device=device)
    episodes = torch.zeros(len(SUITES), dtype=torch.long, device=device)
    delay_seen = torch.zeros(cap+1, dtype=torch.bool, device=device)
    obs_seen = torch.zeros(obs_delay+1, dtype=torch.bool, device=device)
    reset_groups = 0
    real_ticks = 0
    mode_switches = torch.zeros((), dtype=torch.long, device=device)
    mode_seen = torch.zeros(3, dtype=torch.long, device=device)
    valid = torch.ones((), dtype=torch.bool, device=device)
    age_seen = np.zeros(length, dtype=np.int64)
    initial_ages = tick.cpu().numpy()
    lane_counts = np.bincount(initial_ages, minlength=length)
    # Reset membership depends only on initial phase and the common episode
    # length. Precompute the index lists; avoid a GPU nonzero on each tick.
    reset_lanes = [torch.tensor(ids, dtype=torch.long, device=device) for ids in
                   np.split(torch.argsort(tick).cpu().numpy(), np.cumsum(lane_counts)[:-1])]
    if bank is not None:
        # Physical recipes come from their own device generator: the goal/delay/noise
        # stream is identical with or without DR.
        dr_rng = torch.Generator(device=device).manual_seed(seed+6)
        lane_recipe = torch.zeros(num_envs, dtype=torch.long, device=device)
        recipe_used = torch.zeros(len(bank), dtype=torch.bool, device=device)
        theta_lo = torch.full((context_dim,), math.inf, device=device)
        theta_hi = torch.full((context_dim,), -math.inf, device=device)
        constraints = torch.zeros(3, device=device)
        dr_host = dict(reset_seconds=0., resets=0)

    @torch.no_grad()
    def reset(ids, initial=False):
        nonlocal reset_groups
        count = len(ids)
        if goals is None:
            # Per-lane rotating slots remain live until all citing replay rows expire.
            samples, _ = episode_bank(model, spec, np_rng, count, ticks, .22, suites=('HOLD',))
            case[ids] = generation[ids] % slots * num_envs + ids
            generation[ids] += 1
            qs[case[ids]] = torch.as_tensor(np.stack([row[1] for row in samples]), device=device)
            poses[case[ids]] = torch.as_tensor(np.stack([row[3] for row in samples]), device=device)
        else:
            case[ids] = torch.randint(len(qs), (count,), generator=rng, device=device)
        selected = case[ids]
        episodes.scatter_add_(0, suites[selected], torch.ones_like(selected))
        reset_groups += 1
        q0 = qs[selected, tick[ids]]
        if bank is None:
            x = plant.reset(q0, None if initial else ids)
        else:
            started = time.perf_counter()
            lane_recipe[ids] = bank.sample(count, dr_rng)
            if initial and num_envs >= 2:
                # Witness lanes for the first episode only: exact 0 kg and maximum-load anchors.
                lane_recipe[:2] = torch.tensor([0, bank.offset-1], device=device)
            drawn = lane_recipe[ids]
            recipe_used[drawn] = True
            theta = bank.context(drawn)
            theta_lo.copy_(torch.minimum(theta_lo, theta.amin(0)))
            theta_hi.copy_(torch.maximum(theta_hi, theta.amax(0)))
            x = plant.reset(q0, None if initial else ids, drawn)
            dr_host['reset_seconds'] += time.perf_counter()-started
            dr_host['resets'] += 1
        delay[ids] = torch.randint(cap+1, (count,), generator=rng, device=device)
        sensor[ids] = torch.randint(obs_delay+1, (count,), generator=rng, device=device)
        delay_seen[delay[ids]] = True
        obs_seen[sensor[ids]] = True
        bias[ids] = .0015*torch.randn(q0.shape, generator=rng, device=device)
        code[ids] = schedule(count, device, rng, length)
        history[ids] = append_history(None, x, q0, bias[ids], rng)
        states[ids] = x[:, None]
        commands[ids] = q0[:, None]

    @torch.no_grad()
    def collect(count):
        nonlocal history, states, commands, real_ticks
        for _ in range(count):
            if not real_ticks:
                reset(lane_ids, initial=True)
            else:
                ids = reset_lanes[(-real_ticks) % length]
                if len(ids):
                    reset(ids)
            mode = mode_at(code, tick)
            mode_seen.scatter_add_(0, mode, torch.ones_like(mode))
            mode_switches.add_(((tick == code//9) & (tick < length)).sum())
            age_seen[:] += np.roll(lane_counts, real_ticks % length)
            x = plant.state()
            actor.obs_normalizer.update(history[:, -1, :-1])
            q, pose = goals_at(actor, refs, case, tick, code, mode)
            issued = actor.rollout(history, pose, q, mode)
            issued += exploration_std*torch.randn(issued.shape, generator=rng, device=device)
            queue = torch.cat((issued[:, None], commands), 1)
            applied = (queue*delay_weights(delay, steps, queue.shape[1])[..., None]).sum(1)
            nxt = plant.step(queue, delay, validation=valid)
            wm.update_normalization(x, applied)
            extra = {'issued': issued} if clearance is not None else {}
            if bank is not None:
                # Index of the immutable recipe that produced this pre-reset successor.
                extra['recipe'] = lane_recipe
                constraints.copy_(torch.maximum(constraints, plant.constraint_witness()))
            replay.append(state=x, applied=applied, next_state=nxt, history=history, states=states,
                          commands=commands, delay=delay, sensor=sensor, bias=bias, case=case,
                          mode_code=code, tick=tick, done=tick == length-1, **extra)
            history = append_history(history, lane_at(torch.cat((nxt[:, None], states), 1), sensor), issued, bias, rng)
            states, commands = push(states, nxt), queue[:, :-1]
            tick.add_(1).remainder_(length)
            real_ticks += 1

    counts = dict.fromkeys(('actor', 'world_model', 'critic'), 0)
    clipped = dict.fromkeys(counts, 0)
    output.mkdir(parents=True, exist_ok=False)
    lineage = dict(robot=digest(spec), dataset=None if report is None else report['sha256'], **tracking)
    runtime = dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                   mjlab=version('mjlab'), mujoco_warp=version('mujoco-warp'),
                   physics_cuda_graphs=bool(plant.sim.use_cuda_graph))
    contexts = None if bank is None else bank.theta_rows
    rows = []
    started = time.monotonic()

    def status(phase):
        elapsed = time.monotonic()-started
        write_status(output/'status.json', dict(phase=phase, device=str(device), update=len(rows), pid=os.getpid(),
                     finite_gradients=phase not in ('nonfinite', 'diverged'), cumulative_clipped_steps=sum(clipped.values()),
                     clipped_by_optimizer=clipped, updates_per_sec=len(rows)/elapsed,
                     elapsed_seconds=elapsed, real_transitions=real_ticks*num_envs, runtime=runtime, **tracking))

    def gradients(opts, loss):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for opt in opts for g in opt.param_groups for p in g['params']]
        return nn.utils.clip_grad_norm_(params, CLIP_NORM)

    def step(opts):
        for opt in opts:
            opt.step()

    def wm_step(batch):
        loss, mse = dynamics_loss(wm, batch, steps)
        grad = gradients(wm_opts, loss)
        step(wm_opts)
        return torch.stack((grad, loss.detach(), mse))

    wm_short = CapturedUpdate(wm_step)
    wm_long = CapturedUpdate(wm_step)

    def wm_update():
        # One short graph replayed ten times: distinct samples and optimizer steps.
        stats = [wm_short(sample_dynamics(replay, wm_batch, short, rng, contexts=contexts)).clone()
                 for _ in range(WM_MINIBATCHES)]
        stats.append(wm_long(sample_dynamics(replay, long_batch, long, rng, True, contexts)).clone())
        return torch.stack(stats)

    def grad_norm(module):
        grads = [p.grad.norm() for p in module.parameters() if p.grad is not None]
        return torch.stack(grads).norm() if grads else torch.zeros((), device=device)

    def policy_gradients(starts):
        # The world model must remain differentiable with respect to its inputs.
        wm.requires_grad_(False)
        loss, critic_loss, logs = imagine(actor, wm, critic, target, starts, refs, home, recipe, rng, clearance,
                                          sysid)
        actor_grad = gradients(actor_opts, loss)
        # Clipped encoder/head gradient witnesses (head is zero unless the aux is weighted).
        witness = () if sysid is None else (grad_norm(actor.history_encoder), grad_norm(head))
        wm.requires_grad_(True)
        critic_grad = gradients(critic_opts, critic_loss)
        return torch.stack((actor_grad, loss.detach(), critic_grad, critic_loss.detach(), *logs.values(), *witness))

    policy = CapturedUpdate(policy_gradients, rng=rng)
    policy_keys = ['actor_grad', 'actor_loss', 'critic_grad', 'critic_loss', 'imagined_return']
    if kq_smooth:
        policy_keys.extend(('kq_raw', 'kq_weighted'))

    if sysid is not None:
        policy_keys.extend(('sysid_mse', 'sysid_weighted'))
        for name in sysid['groups']:
            policy_keys.extend((f'sysid_mse_{name}', f'sysid_rms_{name}'))

    policy_fields = ('state', 'history', 'commands', 'states', 'delay', 'sensor', 'bias', 'tick', 'case', 'mode_code')
    if clearance is not None:
        policy_fields += ('issued', 'next_state')
        policy_keys.extend(('fk_penalty_m2', 'fk_reward_rate', 'fk_real_penalty_m2', 'fk_real_reward_rate'))
    if bank is not None:
        policy_fields += ('recipe',)
    if sysid is not None:
        policy_keys.extend(('sysid_grad_history_encoder', 'sysid_grad_head'))
    pending = []

    def flush(stream):
        if not pending:
            return
        # One device-to-host transfer per log interval, not per rollout or
        # optimizer step. Retain individual norms for nonfinite/clip accounting.
        packet = torch.cat((valid.float()[None], *(row[2] for row in pending))).tolist()
        if not packet[0]:
            status('diverged')
            raise RuntimeError('MuJoCo Warp rollout diverged or reset')
        offset = 1
        wm_size = (WM_MINIBATCHES+1)*3
        for i, lr, values in pending:
            end = offset+values.numel()
            data = packet[offset:end]
            offset = end
            if not all(map(math.isfinite, data)):
                status('nonfinite')
                raise RuntimeError('Nonfinite learner loss or gradient')
            grad, loss, mse = (data[k:wm_size:3] for k in range(3))
            counts['world_model'] += WM_MINIBATCHES+1
            clipped['world_model'] += sum(g > CLIP_NORM for g in grad)
            if not i:
                continue
            row = dict(update=i, actor_lr=lr, wm_grad=max(grad[:-1]),
                       wm_loss=sum(loss[:-1])/WM_MINIBATCHES,
                       world_model_mse=sum(mse[:-1])/WM_MINIBATCHES,
                       wm_long_grad=grad[-1], wm_long_loss=loss[-1], wm_long_mse=mse[-1],
                       **dict(zip(policy_keys, data[wm_size:], strict=True)))
            if lr_scale != 1.0:
                row.update(wm_lr=wm_lr, critic_lr=critic_lr)
            for key, norm in (('actor', row['actor_grad']), ('critic', row['critic_grad'])):
                counts[key] += 1
                clipped[key] += int(norm > CLIP_NORM)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            rows.append(row)
            if i in (1, updates) or i % 50 == 0:
                print(f"update={i} wm_mse={row['world_model_mse']:.6g} actor_loss={row['actor_loss']:.6g}", flush=True)
        pending.clear()

    status('warmup')
    with (output/'metrics.jsonl').open('x', buffering=1) as stream:
        # The lower N53 collection ratio regressed held-out Panda tracking.
        # Preserve the qualified URDF data/update ratio and all optimizer steps.
        collect(2*long-1)
        for _ in range(WM_WARMUP_CALLS):
            collect(4)
            pending.append((0, None, wm_update().flatten()))
        flush(stream)
        for i in range(1, updates+1):
            collect(4)
            wm_stats = wm_update()
            starts = replay.sample(actor_batch, 1, rng, *policy_fields)
            if bank is not None:
                starts['theta'] = bank.context(starts['recipe'])
            policy_stats = policy(starts)
            phase = min((i-1)/19999, 1.)
            lr = actor_lr_min+.5*(actor_lr_max-actor_lr_min)*(1+math.cos(math.pi*phase))
            for opt in actor_opts:
                for group in opt.param_groups:
                    group['lr'] = lr
            # Keep the scheduled stock Muon step (host LR) outside capture.
            step(actor_opts)
            step(critic_opts)
            with torch.no_grad():
                for dst, src in zip(target.parameters(), critic.parameters(), strict=True):
                    dst.lerp_(src, TAU)
            pending.append((i, lr, torch.cat((wm_stats.flatten(), policy_stats))))
            if i in (1, updates) or i % 10 == 0:
                flush(stream)
                status('training')
    runtime['learner_cuda_graphs'] = all(g.graph is not None for g in (wm_short, wm_long, policy))
    checkpoint = output/'actor.pt'
    torch.save(dict(schema=1, lineage=lineage, actor=actor.cpu().state_dict(), actor_updates=counts['actor']), checkpoint)
    result = dict(schema=1, device='cuda', updates=counts, recipe=recipe, lineage=lineage, runtime=runtime,
                  checkpoint_sha256=sha(checkpoint), training_episodes=dict(zip(SUITES, episodes.tolist(), strict=True)),
                  real_delay_substeps=delay_seen.nonzero().flatten().tolist(),
                  real_observation_frames=obs_seen.nonzero().flatten().tolist(), metrics=rows,
                  elapsed_seconds=time.monotonic()-started, real_transitions=num_envs*real_ticks,
                  reset_groups=reset_groups, mode_switches=int(mode_switches),
                  real_mode_counts=mode_seen.tolist(), real_age_counts=age_seen.tolist(),
                  peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20)
    if bank is not None:
        readback = bank.readback(plant.fields, lane_recipe)
        used, lo, hi, witness, readback = torch.cat((recipe_used.sum()[None].float(), theta_lo, theta_hi,
                                                     constraints, readback[None])).cpu().split(
            (1, context_dim, context_dim, 3, 1))
        result['dr'] = dict(bank=bank.provenance(), sysid_weight=sysid_weight, recipes_used=int(used),
                            theta_min_seen=lo.tolist(), theta_max_seen=hi.tolist(),
                            final_lane_readback_max_abs=float(readback), njmax=plant.njmax,
                            max_nefc=float(witness[0]), max_frictionloss_rows=float(witness[1]),
                            max_abs_qfrc_constraint=float(witness[2]),
                            reset_host_seconds=dr_host['reset_seconds'], reset_calls=dr_host['resets'])
        if not float(readback) <= 0 or not float(witness[0]) <= plant.njmax:
            status('diverged')
            raise RuntimeError(f'DR readback/constraint witness failed: {result["dr"]}')
        if head is not None:
            # Diagnostic sidecar only: actor.pt keys and the ONNX ABI never contain SysID or truth.
            sidecar = output/'sysid_head.pt'
            torch.save(dict(schema=1, active_indices=bank.active.tolist(), weight=sysid_weight,
                            head=head.cpu().state_dict()), sidecar)
            result['dr']['sysid_head_sha256'] = sha(sidecar)
    save_json(output/'training.json', result)
    status('complete')
    return result
