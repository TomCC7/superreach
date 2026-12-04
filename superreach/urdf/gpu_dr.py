"""Native-derived combined payload+hardware recipe banks for MuJoCo Warp lanes.

Each recipe is one ``(payload_row, hardware)`` draw from the bound profile
(``superreach.urdf.dr.BoundDR``) applied by that profile's own ``apply`` -- the
same composition plus ``mj_setConst`` used by the native CPU plant -- to a
private copy of the pristine scene. The bank stores MuJoCo's raw *and* derived
constants for the combined payload and arm perturbation, so it never uses
payload-only derived rows after an arm inertia edit and never writes a native
catalog key that MuJoCo Warp does not store (``dof_M0``).

At a lane reset the trainer draws recipe indices on the device (separate
generator) and gathers the rows into per-world Warp model arrays that were
expanded once, before the final physics graph capture. There is no
``set_const``, host transfer, ``nonzero`` or graph recapture per reset and
unselected lanes are untouched. Replay stores only the recipe index; the bank
is immutable for the whole run, so a replayed index can never resolve to a
later episode's context.
"""
import hashlib

import mujoco as mj
import numpy as np
import torch

# The only raw fields a physical DR treatment may write (plan section 2). Caps,
# geometry and kinematics are never randomized.
RAW_FIELDS = ('body_mass', 'body_ipos', 'body_inertia', 'body_iquat', 'dof_damping',
              'dof_frictionloss', 'dof_armature', 'actuator_gainprm', 'actuator_biasprm')
# mj_setConst outputs stored by MuJoCo Warp. They are gathered per world.
DERIVED_FIELDS = ('body_subtreemass', 'body_invweight0', 'dof_invweight0', 'actuator_acc0',
                  'tendon_invweight0', 'tendon_length0', 'cam_pos0', 'cam_poscom0', 'cam_mat0',
                  'light_pos0', 'light_poscom0', 'light_dir0')
# Native-only outputs of mj_setConst, checked against mujoco-warp 3.11.0 sources:
# dof_M0 is recomputed locally inside Warp set_const (not stored); Warp has no
# actuator_length0 or body_sameframe (it always transforms by body_ipos/iquat);
# Warp's dof_length is a single unbatched array read only by sleep/islands, which
# ``attach`` requires disabled.
NATIVE_ONLY = frozenset({'dof_M0', 'actuator_length0', 'tendon_lengthspring', 'body_sameframe', 'dof_length'})
# Every model array under these prefixes is compared, so an unexpected geometry,
# kinematic, limit or cap edit by a profile is rejected instead of silently dropped.
_WATCHED = ('body_', 'dof_', 'jnt_', 'actuator_', 'geom_', 'site_', 'cam_', 'light_', 'tendon_',
            'eq_', 'qpos0', 'qpos_spring')
_STATS = ('meaninertia', 'meanmass', 'meansize', 'extent')


def _watched(model):
    return sorted(name for name in dir(model) if name.startswith(_WATCHED)
                  and isinstance(getattr(model, name, None), np.ndarray))


def _stats(model):
    return {name: float(getattr(model.stat, name)) for name in _STATS}


def mount_truth(model, body):
    """Native readback of [mass, COM xyz, full symmetric tensor] for one body (float64)."""
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, model.body_iquat[body])
    rot = rot.reshape(3, 3)
    tensor = rot @ np.diag(model.body_inertia[body]) @ rot.T
    return np.r_[model.body_mass[body], model.body_ipos[body],
                 tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]


class RecipeBank:
    """Immutable native recipes: raw+derived rows, realized theta and payload metadata.

    Rows ``[0, anchor_rows)`` are centered anchor payloads with exactly nominal
    hardware (witness/eval rows, never drawn by training). Rows after that are
    ``recipes`` draws from the profile's own payload and hardware streams, so its
    exact-empty and exact-nominal mixtures are reproduced, not re-implemented.
    """

    def __init__(self, model, bind, recipes, seed):
        if not isinstance(recipes, int) or recipes < 1:
            raise ValueError('A DR recipe bank needs at least one sampled recipe')
        bind.check_model(model)
        self.context_dim = int(bind.context_dim)
        self.active = np.asarray(torch.as_tensor(bind.active_indices).cpu(), dtype=np.int64)
        if (self.active.ndim != 1 or len(set(self.active.tolist())) != len(self.active)
                or (len(self.active) and not 0 <= self.active.min() <= self.active.max() < self.context_dim)):
            raise ValueError('DR profile context/active columns are inconsistent')
        anchors_kg = list(bind.provenance['anchors_kg'])
        anchor_rows = torch.stack([bind.row_for_kg(kg) for kg in anchors_kg])
        anchor_hw = bind.nominal_hardware.expand(len(anchors_kg), -1)
        rows, hardware = bind.sample(bind.make_rngs(seed), recipes)
        rows = torch.cat((anchor_rows, torch.as_tensor(rows, dtype=torch.float64)))
        hardware = torch.cat((anchor_hw, torch.as_tensor(hardware, dtype=torch.float64)))
        self.offset, self.recipes, self.seed = len(anchors_kg), recipes, seed
        self.anchors_kg = anchors_kg

        names = _watched(model)
        nominal = {name: np.array(getattr(model, name), copy=True) for name in names}
        nominal_stats = _stats(model)
        # One private model; apply composes every field from the immutable base and
        # recomputes all derived constants, so nothing carries between recipes.
        m = _private(model)
        scratch = mj.MjData(m)
        snapshots = {}
        changed, stats_changed = set(), set()
        truth, dofs, meaninertia = [], [], []
        for i in range(len(rows)):
            bind.apply(m, scratch, rows[i], hardware[i])
            diff = {name for name in names if not np.array_equal(getattr(m, name), nominal[name])}
            illegal = diff - set(RAW_FIELDS) - set(DERIVED_FIELDS) - NATIVE_ONLY
            if illegal:
                raise ValueError(f'DR profile edited non-physical model fields: {sorted(illegal)}')
            for name in diff - changed:
                snapshots[name] = np.repeat(nominal[name][None], len(rows), 0)
            changed |= diff
            for name in changed:
                snapshots[name][i] = getattr(m, name)
            stats_changed |= {k for k, v in _stats(m).items() if v != nominal_stats[k]}
            meaninertia.append(m.stat.meaninertia)
            truth.append(mount_truth(m, bind.mount_body))
            dofs.append(np.r_[m.dof_damping, m.dof_frictionloss, m.dof_armature])
        if any(not np.array_equal(getattr(model, n), nominal[n]) for n in names):
            raise RuntimeError('DR apply mutated the pristine scene model')

        # Effective context: the profile's normalized theta, cross-checked against
        # values read back from the applied native models (plan step 4).
        raw = bind.raw_theta(rows, hardware).numpy()
        s = bind.hardware_slices
        realized = np.concatenate([raw[:, 10+s[k].start:10+s[k].stop] for k in
                                   ('dof_damping', 'dof_frictionloss', 'dof_armature')], 1)
        self.readback_error = dict(mount_truth=float(np.abs(np.stack(truth)-raw[:, :10]).max()),
                                   dof_passive=float(np.abs(np.stack(dofs)-realized).max()))
        if self.readback_error['mount_truth'] > 1e-9*max(1., np.abs(raw[:, :10]).max()) \
                or self.readback_error['dof_passive'] > 1e-12:
            raise RuntimeError(f'Native readback disagrees with profile theta: {self.readback_error}')
        theta = bind.theta(rows, hardware).numpy()
        if theta.shape != (len(rows), self.context_dim) or not np.isfinite(theta).all():
            raise ValueError('DR theta has the wrong width or is nonfinite')

        self.raw = tuple(name for name in RAW_FIELDS if name in changed)
        self.derived = tuple(name for name in DERIVED_FIELDS if name in changed)
        self.native_only = tuple(sorted(changed & NATIVE_ONLY))
        self.stats = ('meaninertia',) if 'meaninertia' in stats_changed else ()
        self.native_only_stats = tuple(sorted(stats_changed - {'meaninertia'}))
        self.fields = self.raw + self.derived
        self.host = {name: snapshots[name] for name in self.fields}
        if self.stats:
            self.host['stat.meaninertia'] = np.asarray(meaninertia)
        self.nominal = {name: nominal[name] for name in self.fields}
        self.nominal['stat.meaninertia'] = np.asarray(nominal_stats['meaninertia'])
        self.theta = theta
        self.payload_kg = rows[:, 0].numpy()
        self.nominal_hardware = (hardware == bind.nominal_hardware).all(-1).numpy()
        digest = hashlib.sha256()
        for name in sorted(self.host):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(self.host[name], dtype='<f8').tobytes())
        for value in (theta, rows.numpy(), hardware.numpy()):
            digest.update(np.ascontiguousarray(value, dtype='<f8').tobytes())
        self.sha256 = digest.hexdigest()
        self.profile = bind.provenance
        self.device = None

    def __len__(self):
        return len(self.theta)

    def to(self, device):
        """Fixed-address float32 device copies (Warp model precision)."""
        self.rows = {name: torch.as_tensor(value, dtype=torch.float32, device=device).contiguous()
                     for name, value in self.host.items()}
        self.theta_rows = torch.as_tensor(self.theta, dtype=torch.float32, device=device).contiguous()
        self.active_index = torch.as_tensor(self.active, dtype=torch.long, device=device)
        self.device = torch.device(device)
        return self

    def sample(self, count, rng):
        """Uniform indices into the sampled region; the profile's own mixtures live in the draws."""
        return self.offset + torch.randint(self.recipes, (count,), generator=rng, device=self.device)

    def context(self, recipe):
        return self.theta_rows[recipe]

    def write(self, views, recipe, ids=None):
        """Gather recipe rows into per-world model views; ``ids=None`` writes every world in order."""
        for name, view in views.items():
            rows = self.rows[name][recipe]
            if ids is None:
                view.copy_(rows.reshape(view.shape))
            else:
                view[ids] = rows.reshape((len(ids), *view.shape[1:]))

    @torch.no_grad()
    def readback(self, views, recipe):
        """Max |live - bank| over all written fields, one recipe per world (bounded flushes only)."""
        return torch.stack([(view.reshape(len(recipe), -1) - self.rows[name][recipe].reshape(len(recipe), -1))
                            .abs().amax() for name, view in views.items()]).amax()

    def provenance(self):
        sampled = slice(self.offset, None)
        theta = self.theta[sampled]
        return dict(kind='native_combined_recipe_bank_v1', sha256=self.sha256, recipes=self.recipes,
                    anchor_rows=self.offset, anchors_kg=self.anchors_kg, seed=self.seed, mujoco=mj.__version__,
                    raw_fields=list(self.raw), derived_fields=list(self.derived),
                    native_only_fields=list(self.native_only), stat_fields=list(self.stats),
                    native_only_stats=list(self.native_only_stats), readback_error=self.readback_error,
                    context_dim=self.context_dim, active_indices=self.active.tolist(),
                    sampled_empty_fraction=float((self.payload_kg[sampled] == 0).mean()),
                    sampled_nominal_hardware_fraction=float(self.nominal_hardware[sampled].mean()),
                    sampled_payload_kg_max=float(self.payload_kg[sampled].max()),
                    theta_min=theta.min(0).tolist(), theta_max=theta.max(0).tolist(),
                    theta_mean=theta.mean(0).tolist(), profile=self.profile)


def context_group(name):
    """Field group of one profile context column name (for auxiliary-loss logging)."""
    if name.startswith('mount_'):
        return {'mass': 'mount_mass', 'com': 'mount_com'}.get(name.split('_')[1], 'mount_inertia')
    suffix = name.rsplit('.', 1)[-1]
    if suffix.startswith('com_d'):
        return 'link_com'
    return {'mass_scale': 'link_mass', 'inertia_scale': 'link_inertia', 'kp_scale': 'kp',
            'kv_scale': 'kv'}.get(suffix, suffix)


def context_groups(names, active):
    """Positions within the active-column vector, per field group (fixed index tensors)."""
    groups = {}
    for position, column in enumerate(np.asarray(active).tolist()):
        groups.setdefault(context_group(names[column]), []).append(position)
    return {name: torch.tensor(cols, dtype=torch.long) for name, cols in groups.items()}


def _private(model):
    import copy

    return copy.deepcopy(model)


def njmax_budget(model):
    """Constraint rows per world: Warp's own heuristic plus one frictionloss row per DOF.

    MuJoCo Warp sizes ``njmax`` once from the compiled (zero-friction) model; DR
    frictionloss adds up to ``nv`` rows per world that the heuristic never saw.
    """
    from mujoco_warp._src.io import _default_njmax

    return int(_default_njmax(model, None)) + int(model.nv)


def attach(sim, model, bank):
    """Expand mutated model arrays once, then recapture; return fixed-address torch views.

    mjlab's public ``expand_model_fields`` only tiles top-level arrays, and Warp
    indexes ``stat.meaninertia`` per world modulo its length, so the nested
    statistic is replaced first; the public expansion then recaptures the
    step/forward/reset graphs after every replacement.
    """
    import warp as wp

    if 'dof_length' in bank.native_only and model.opt.enableflags & mj.mjtEnableBit.mjENBL_SLEEP:
        raise ValueError('DR changes dof_length, which Warp reads unbatched for sleep; disable sleep')
    worlds = sim.num_envs
    wp_model = sim.wp_model
    if bank.stats and wp_model.stat.meaninertia.shape[0] != worlds:
        with wp.ScopedDevice(sim.wp_device):
            wp_model.stat.meaninertia = wp.array(np.full(worlds, model.stat.meaninertia, dtype=np.float32),
                                                 dtype=float)
    missing = [name for name in bank.fields if not hasattr(wp_model, name)]
    if missing:
        raise ValueError(f'MuJoCo Warp model lacks DR fields: {missing}')
    if bank.fields:
        sim.expand_model_fields(tuple(bank.fields))
    else:
        sim.create_graph()
    views = {name: wp.to_torch(getattr(wp_model, name)) for name in bank.fields}
    if bank.stats:
        views['stat.meaninertia'] = wp.to_torch(wp_model.stat.meaninertia)
    for name, view in views.items():
        if view.shape[0] != worlds or view[0].numel() != bank.rows[name][0].numel():
            raise ValueError(f'Warp DR field {name} has shape {tuple(view.shape)} for {worlds} worlds')
    stream = torch.cuda.ExternalStream(wp.get_stream(sim.wp_device).cuda_stream)
    return views, stream
