"""Causal tri-mode goal conditioning to absolute joint-position commands."""
import torch
from torch import nn
from .geometry import canonical, inv, log_rotation, mul
from .networks import RunningMeanStd, build_mlp

MASKS = ((1,1,0),(1,0,0),(1,1,1))


def sysid_head(theta_dim):
    """Training-only 10→64→theta head; never part of Actor state or the exported ABI."""
    if theta_dim < 1:
        raise ValueError('SysID head needs at least one active theta column')
    return build_mlp(10, (64,), theta_dim)


class Actor(nn.Module):
    def __init__(self, fk, home):
        super().__init__()
        self.fk = fk
        self.n = n = len(home)
        self.proprio = 3*n
        self.register_buffer("masks", torch.tensor(MASKS, dtype=torch.float32))
        self.obs_normalizer = RunningMeanStd(3*n)
        self.history_encoder = build_mlp(16*(3*n+1), (128, 64), 10)
        # Preserve the seeded initialization of tri-mode-direct-u-v1.
        initial = build_mlp(4*n+19, (256, 256), n)
        with torch.random.fork_rng(devices=[]):
            self.decoder = build_mlp(3*n+42, (256, 256), n)
            with torch.no_grad():
                self.decoder[0].weight[:, :3*n+10].copy_(initial[0].weight[:, :3*n+10])
                self.decoder[0].bias.copy_(initial[0].bias)
                for dst, src in zip(self.decoder[1:], initial[1:], strict=True):
                    dst.load_state_dict(src.state_dict(), strict=True)
            self.eef_encoder = nn.Sequential(build_mlp(7, (64,), 32), nn.LayerNorm(32))
            self.joint_encoder = nn.Sequential(build_mlp(n, (64,), 32), nn.LayerNorm(32))
        nn.init.zeros_(self.decoder[-1].weight)
        with torch.no_grad():
            self.decoder[-1].bias.copy_(torch.tensor(home))

    def history_features(self, h):
        valid = h[..., self.proprio:self.proprio+1]
        x = self.obs_normalizer(torch.where(valid.bool(), h[..., :self.proprio], 0.))
        return torch.cat((torch.where(valid.bool(), x, 0.), valid), -1)

    def history_latent(self, history):
        """Causal 10D history latent exactly as consumed by the decoder (no truth inputs)."""
        return self.history_encoder(self.history_features(history).flatten(1))

    def features(self, history, goal, goal_q, mode):
        q = history[:, -1, :self.n]
        p,r = self.fk(q)
        m = self.masks[mode.long()]
        active_rot = m[:,1:2].bool()
        # Mask before quaternion operations so hidden invalid values cannot leak.
        dr = log_rotation(mul(inv(r),canonical(torch.where(active_rot,goal[:,3:7],r))))
        dp = goal[:,:3]-p
        dq = torch.where(m[:,2:3].bool(),goal_q-q,0.)
        return dp/.5, torch.where(active_rot,dr,0.)/torch.pi, dq/torch.pi, m

    def rollout(self, history, goal, goal_q, mode, noise=None):
        h = self.history_features(history)
        dp,dr,dq,m = self.features(history,goal,goal_q,mode)
        ze = self.eef_encoder(torch.cat((dp,dr,m[:,1:2]),-1))
        zj = self.joint_encoder(dq)
        cmd = torch.where(m[:,2:3].bool(),zj,ze)
        u = self.decoder(torch.cat((h[:,-1,:self.proprio],self.history_encoder(h.flatten(1)),cmd),-1))
        return u if noise is None else u+noise

    def command(self,obs,noise=None):
        return self.rollout(obs['history'],obs['goal_pose'],obs['goal_q'],obs['mode'],noise)

    def forward(self,obs):
        return self.command(obs)

    @torch.no_grad()
    def update_normalization(self,obs):
        self.obs_normalizer.update(obs['history'][:,-1,:self.proprio])
