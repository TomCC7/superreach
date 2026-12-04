"""SuperMimic-derived dynamics, replay and learner utilities for fixed-base URDFs."""
import torch
from torch import nn

from ..networks import RunningMeanStd, build_mlp

CLIP_NORM = 200.
REPLAY_TICKS = 1000
ACTOR_HORIZON = 32
WM_SHORT_STEPS = 7   # 8 N53 frames
WM_LONG_STEPS = 32   # 33 N53 frames
WM_MINIBATCHES = 10
WM_WARMUP_CALLS = 20
MODE_PROBABILITIES = (.4, .3, .3)
SWITCH_PROBABILITY = .15


def switch_ticks(length):
    """Inclusive N53 switch window, scaled for non-300-tick references."""
    return max(1, round(80*length/300)), min(length-1, round(220*length/300))


def schedule(n, device, rng, length):
    first = torch.bucketize(torch.rand(n, device=device, generator=rng),
                            torch.tensor([.4, .7], device=device))
    second = (first+torch.randint(1, 3, (n,), device=device, generator=rng)) % 3
    switch = torch.rand(n, device=device, generator=rng) < SWITCH_PROBABILITY
    lo, hi = switch_ticks(length)
    tick = torch.randint(lo, hi+1, (n,), device=device, generator=rng)
    return first+3*second+9*torch.where(switch, tick, length)


def mode_at(code, tick):
    code = code.long()
    return torch.where(tick < code//9, code % 3, (code//3) % 3)


def staggered_ticks(worlds, length, device, rng):
    """Spread lane ages uniformly, even when the number of lanes is small."""
    offset = torch.randint(length, (), device=device, generator=rng)
    lanes = torch.randperm(worlds, device=device, generator=rng)
    return (lanes*length//worlds + offset) % length


class Replay:
    """N53 env-stratified, done-aware replay adapted to time-major transitions.

    Each row includes its actual pre-reset successor, so a terminal row can
    end a window. The prefix sum over dones excludes interior resets exactly.
    """
    def __init__(self, capacity, device, *, episode_ticks=None):
        self.capacity, self.device = capacity, device
        # The native collector has fixed-length, staggered episodes and aborts
        # on unexpected resets. Other callers use the general done-aware index.
        self.episode_ticks = episode_ticks
        self.total = 0
        self.data = {}
        self._windows = {}

    def append(self, **row):
        for name, value in row.items():
            if name not in self.data:
                self.data[name] = value.new_empty((self.capacity, *value.shape))
            self.data[name][self.total % self.capacity].copy_(value)
        self.total += 1
        self._windows.clear()

    def sample(self, count, length, rng, *fields):
        n = min(self.total, self.capacity)
        if not 1 <= length <= n:
            raise ValueError(f'Cannot sample {length} transitions from {n} replay ticks')
        base = self.total - n
        if length == 1:
            lane = torch.randint(self.data['state'].shape[1], (count,), device=self.device, generator=rng)
            start = torch.randint(n, (count,), device=self.device, generator=rng)
        elif self.episode_ticks is not None and length <= self.episode_ticks and n >= 2*length-1:
            # There is at least one valid start per lane. Rank the valid starts
            # analytically instead of scanning all retained rows on every append.
            period = self.episode_ticks
            width = period-length+1
            lane = torch.randint(self.data['state'].shape[1], (count,), device=self.device, generator=rng)
            first = self.data['tick'][base % self.capacity, lane]
            end = first+n-length+1
            offset = first.clamp_max(width)
            total = (end//period)*width + (end % period).clamp_max(width) - offset
            rank = (torch.rand(count, device=self.device, generator=rng)*total).int() + offset
            start = (rank//width)*period + rank % width - first
        else:
            if length not in self._windows:
                ages = torch.arange(n, device=self.device)
                done = self.data['done'][(base+ages) % self.capacity].T
                prefix = nn.functional.pad(done.cumsum(dim=1, dtype=torch.int32), (1, 0))
                starts = n-length+1
                valid = prefix[:, length-1:n] == prefix[:, :starts]
                ranks = valid.cumsum(dim=1, dtype=torch.int32)
                eligible = (ranks[:, -1] > 0).nonzero().flatten()
                if not len(eligible):
                    raise RuntimeError(f'No reset-free replay windows of length {length}')
                self._windows[length] = ranks, eligible
            ranks, eligible = self._windows[length]
            lane = eligible[torch.randint(len(eligible), (count,), device=self.device, generator=rng)]
            rank = (torch.rand(count, device=self.device, generator=rng)*ranks[lane, -1]).int()
            start = torch.searchsorted(ranks[lane], rank[:, None], right=True).squeeze(1)
        slot = (base + start + torch.arange(length, device=self.device)[:, None]) % self.capacity
        return {name: self.data[name][slot, lane] for name in fields}


class DynamicsNormalization(RunningMeanStd):
    """Empirical standardization for the WM, not the actor's proprioceptive RMS."""
    def forward(self, x):
        # The actor's .25-unit floor suppresses most variation in applied commands
        # during WM identification. The N53 WM uses empirical std plus epsilon.
        return (x - self.mean) / (self.variance.sqrt() + .01)


class Dynamics(nn.Module):
    """Predict rates for q/dq and integrate them over one real control period.

    ``context`` > 0 appends the episode's normalized physical theta (already
    centered/scaled by the bound DR profile) after the command delay. State and
    action normalization and the state-rate objective are unchanged; a zero
    context reproduces the nominal module, initialization and inputs exactly.
    """
    def __init__(self, n, dt, context=0):
        super().__init__()
        self.dt = dt
        self.context = context
        self.state_normalizer = DynamicsNormalization(2*n)
        self.action_normalizer = DynamicsNormalization(n)
        self.mlp = build_mlp(3*n+1+context, (512, 512, 512), 2*n)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @torch.no_grad()
    def update_normalization(self, state, applied):
        self.state_normalizer.update(state)
        self.action_normalizer.update(applied)

    def forward(self, state, applied, delay, theta=None):
        if (theta is None) != (not self.context):
            raise ValueError(f'Dynamics expects {self.context} physical context columns')
        parts = (self.state_normalizer(state), self.action_normalizer(applied), delay[..., None])
        x = torch.cat(parts if theta is None else (*parts, theta), -1)
        return state + self.dt*self.mlp(x)


def fit_dynamics(wm, replay, count, horizon, rng, substeps, *, slow_ranked=False, contexts=None):
    """Unroll from frame zero, with no teacher forcing (N53 WM learner)."""
    return dynamics_loss(wm, sample_dynamics(replay, count, horizon, rng, slow_ranked, contexts), substeps)


def sample_dynamics(replay, count, horizon, rng, slow_ranked=False, contexts=None):
    """Reset-free real windows. With ``contexts`` (an immutable ``[recipes, C]`` table),
    each step's theta is looked up from the replayed recipe index of that same transition.
    The lookup draws no random numbers, so the replay RNG stream is unchanged."""
    fields = ('state', 'applied', 'next_state', 'delay') + (() if contexts is None else ('recipe',))
    real = replay.sample(2*count if slow_ranked else count, horizon, rng, *fields)
    if contexts is not None:
        real['theta'] = contexts[real.pop('recipe')]
    if slow_ranked:
        ordinary = count-count//4
        speed = real['state'][..., real['state'].shape[-1]//2:].norm(dim=-1).amax(0)
        slow = speed[ordinary:].topk(count//4, largest=False).indices+ordinary
        keep = torch.cat((torch.arange(ordinary, device=speed.device), slow))
        real = {name: x[:, keep] for name, x in real.items()}
    return real


def dynamics_loss(wm, real, substeps):
    state = real['state'][0]
    errors = []
    theta = real.get('theta')
    for t, (applied, nxt, delay) in enumerate(zip(real['applied'], real['next_state'], real['delay'], strict=True)):
        state = wm(state, applied, delay/substeps) if theta is None else wm(state, applied, delay/substeps, theta[t])
        errors.append((state-nxt).square())
    q, dq = torch.stack(errors).chunk(2, dim=-1)
    q_mse, dq_mse = q.mean(), dq.mean()
    # N53 gencoord Bryson weights, with raw mixed-unit MSE kept for diagnostics.
    return .5*(q_mse/.1**2 + dq_mse/3.14**2), .5*(q_mse+dq_mse).detach()


class CapturedUpdate:
    """SuperMimic's eager warmup → static input copy → CUDA graph replay."""
    def __init__(self, fn, *, rng=None):
        self.fn = fn
        self.rng = rng
        self.warmup = 3
        self.graph = None

    def __call__(self, inputs):
        if self.warmup:
            self.warmup -= 1
            return self.fn(inputs)
        if self.graph is None:
            self.inputs = {key: value.clone() for key, value in inputs.items()}
            graph = torch.cuda.CUDAGraph()
            if self.rng is not None:
                graph.register_generator_state(self.rng)
            # Private pools: short/long WM captures share optimizer state and
            # replay in a different order from capture (short replays ten times).
            with torch.cuda.graph(graph):
                self.outputs = self.fn(self.inputs)
            self.graph = graph
        else:
            for key, value in inputs.items():
                self.inputs[key].copy_(value)
        self.graph.replay()
        return self.outputs


def build_optimizers(module, lr):
    """Port of vendored build_optimizers: hidden Linear weights use Muon."""
    hidden = [linear.weight for seq in module.modules() if isinstance(seq, nn.Sequential)
              for linear in [layer for layer in seq if isinstance(layer, nn.Linear)][1:-1]]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for p in module.parameters() if id(p) not in hidden_ids]
    opts = [torch.optim.Adam(rest, lr=lr, fused=rest[0].is_cuda, capturable=rest[0].is_cuda)]
    if hidden:
        opts.append(torch.optim.Muon(hidden, lr=lr, adjust_lr_fn='match_rms_adamw'))
    return opts
