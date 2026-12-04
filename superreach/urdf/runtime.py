"""One causal observation and issued-command contract for native and imagined steps."""
import copy
import math

import mujoco as mj
import numpy as np
import torch

from ..actor import Actor
from ..geometry import TCP


def actor_for(model, spec):
    return Actor(TCP(model, n_joints=model.nq).float(), home=spec['home_q'])


def delay_steps(ms, spec):
    if not math.isfinite(ms) or not 0 <= ms <= 40:
        raise ValueError('Action delays must be between 0 and 40 ms')
    steps = ms / (1000*spec['sim_dt'])
    # Nearest substep (half up), e.g. 10 ms = 5 substeps at 2 ms.
    return math.floor(steps + .5 + 1e-10)


def applied_commands(issued, prior, delay, substeps):
    """Prior newest first; each command is held for exactly one control interval."""
    queue = [issued, *prior]
    return [queue[max(0, (delay + substeps-1-i)//substeps)] for i in range(substeps)]


def append_history(history, state, issued, bias=None, rng=None):
    if bias is not None:
        n = issued.shape[-1]
        noise = torch.randn(state.shape, generator=rng, device=state.device)
        state = state + torch.cat((bias + .0025*noise[:, :n], .065*noise[:, n:]), -1)
    row = torch.cat((state, issued, torch.ones_like(issued[:, :1])), -1)
    if history is None:
        history = row[:, None].repeat(1, 16, 1)
        history[:, :-1, -1] = 0.
        return history
    return torch.cat((history[:, 1:], row[:, None]), 1)


class Plant:
    """Native plant. With ``dr`` (a bound DR profile) it owns a private physics model.

    The caller's model stays pristine for FK, validity and goal generation; DR draws use the
    profile's own payload/hardware generators so the sensor-noise stream is unchanged.
    """
    def __init__(self, model, spec, seed, dr=None):
        self.dr = dr
        if dr is not None:
            dr.check_model(model)
            model = copy.deepcopy(model)
            self.scratch = mj.MjData(model)
            self.dr_rngs = dr.make_rngs(seed)
            self.payload_row = self.hardware = None
        self.model = model
        self.data = mj.MjData(model)
        self.spec = spec
        self.steps = spec['substeps']
        self.rng = torch.Generator().manual_seed(seed)

    @property
    def theta(self):
        """Normalized privileged physical context [1, context_dim] of the current episode."""
        if self.dr is None or self.payload_row is None:
            raise RuntimeError('Physical context requires a DR-enabled plant after reset')
        return self.dr.read_theta(self.model, self.hardware).float()

    def switch_payload(self, row):
        """Evaluation-only payload jump: swap inertia, keep q/dq/time/ctrl/history/queues.

        The next ``step`` integrates under the new payload; no impulse or momentum transfer.
        """
        if self.dr is None or self.payload_row is None:
            raise RuntimeError('Payload switches require a DR-enabled plant after reset')
        row = self.dr.check_row(row).clone()
        self.dr.apply(self.model, self.scratch, row, self.hardware)
        mj.mj_forward(self.model, self.data)
        self.payload_row = row

    def state(self):
        return torch.tensor(np.r_[self.data.qpos, self.data.qvel], dtype=torch.float32)[None]

    def reset(self, q, delay=0, obs_delay=0, noisy=False, payload_row=None, hardware=None):
        if self.dr is None:
            if payload_row is not None or hardware is not None:
                raise ValueError('payload_row/hardware require a DR-enabled plant')
        else:
            # Fixed rows bypass (and do not advance) their own stream; streams are independent.
            row = self.dr.sample_payload(self.dr_rngs['payload']) if payload_row is None else self.dr.check_row(payload_row)
            hw = (self.dr.sample_hardware(self.dr_rngs['hardware']) if hardware is None
                  else self.dr.check_hardware(hardware))
            self.dr.apply(self.model, self.scratch, row, hw)
            self.payload_row, self.hardware = row.clone(), hw.clone()
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = q
        self.data.ctrl[:] = q
        mj.mj_forward(self.model, self.data)
        self.delay, self.obs_delay = delay, obs_delay
        self._time = 0.
        u = torch.tensor(q, dtype=torch.float32)[None]
        self.commands = [u] * max(2, (delay+self.steps-1)//self.steps)
        self.states = [self.state()] * max(1, obs_delay)
        self.bias = .0015*torch.randn(u.shape, generator=self.rng) if noisy else None
        self.history = append_history(None, self.states[0], u, self.bias, self.rng)

    def step(self, issued):
        if issued.shape != (1, self.model.nu) or not torch.isfinite(issued).all():
            raise ValueError('Invalid issued command')
        issued = issued.detach().clone()
        applied = applied_commands(issued, self.commands, self.delay, self.steps)
        for command in applied:
            self.data.ctrl[:] = command.numpy()[0]
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.mean_ctrl = torch.stack(applied).mean(0)
        state = self.state()
        if (not torch.isfinite(state).all() or not np.isclose(self.data.time, self._time + self.spec['ctrl_dt'])
                or np.any(np.abs(self.data.qvel) > 1e4)):
            raise RuntimeError('MuJoCo rollout diverged or reset')
        self._time = self.data.time
        self.history = append_history(self.history, [state, *self.states][self.obs_delay], issued, self.bias, self.rng)
        self.commands = [issued, *self.commands[:-1]]
        self.states = [state, *self.states[:-1]]
        return state
