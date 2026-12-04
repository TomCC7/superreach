"""Opt-in, scene-bound physical domain randomization and rigid payload catalogs.

Contract shared by the native CPU plant and the batched Warp plant
------------------------------------------------------------------
``bound = load_dr(scene, profile_path)`` validates a profile against one compiled scene and
returns a :class:`BoundDR`.  Everything below is deterministic given (scene, profile):

* ``bound.catalog`` -- float64 ``[rows, 10]`` raw payload attachments in mount-body
  coordinates: ``[kg, com_x, com_y, com_z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` with the
  payload's *own* inertia about its own COM.  Rows ``[0, anchors)`` are centered anchors
  (``row_for_kg``); a zero-kg row is exactly zero and leaves the model bitwise nominal.
* ``bound.hardware_dim`` -- width ``5*L + 5*n`` of a realized hardware draw, laid out by
  ``bound.hardware_slices``: link mass scale ``[L]``, link COM offset in body axes
  ``[L*3]`` (m), link principal-inertia scale ``[L]``, absolute dof damping/frictionloss/
  armature ``[n]`` each, actuator Kp and Kv scales ``[n]`` each.  ``bound.nominal_hardware``
  reproduces the compiled scene exactly.
* ``bound.make_rngs(seed)`` gives independent payload and hardware generators (never the
  goal/noise RNG).  ``bound.sample(rngs, count=None)`` draws ``(payload_row, hardware)``;
  each call advances each stream by a fixed amount independent of the mixture coin.
* ``bound.compose(rows, hardware)`` is batched torch (any device; float64 recommended) and
  returns the full mutable model fields in ``MUTABLE_FIELDS`` order.  Hardware is applied
  to the immutable base first; the payload is then merged once into the (possibly
  perturbed) mount body.  Nothing accumulates across resets.
* ``bound.apply(model, scratch, row, hardware)`` writes those fields into a *private*
  native model and recomputes ``DERIVED_FIELDS`` with ``mj_setConst(model, scratch)``.  A
  Warp implementation must write the same raw fields and refresh the same derived ones
  (``mjwarp.set_const`` or a verified gathered table); never write ``dof_M0`` blindly.
* ``bound.theta(rows, hardware)`` is the normalized privileged context ``[B, context_dim]``
  = final mount-body truth (10) + realized hardware (``hardware_dim``), i.e. ``10+10n`` on a
  one-body-per-joint chain.  ``bound.active_indices`` are the varying columns (constant
  columns have scale 1 and must be excluded from auxiliary losses).
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .scene import digest, layout, load_scene, mount_frame

SCHEMA = 'superreach.urdf.dr/1'
UNITS = 'SI: m, kg, s, rad, N*m, kg*m^2'
PRESETS = Path(__file__).with_name('presets')
PAYLOAD_DIM = 10
MUTABLE_FIELDS = ('body_mass', 'body_ipos', 'body_inertia', 'body_iquat', 'dof_damping', 'dof_frictionloss',
                  'dof_armature', 'actuator_gainprm', 'actuator_biasprm')
DERIVED_FIELDS = ('body_subtreemass', 'body_invweight0', 'dof_invweight0', 'dof_M0', 'actuator_acc0',
                  'stat.meaninertia')
_KEYS = dict(
    top={'schema', 'name', 'description', 'units', 'binding', 'seeds', 'payload', 'hardware'},
    binding={'scene_digest', 'joint_names', 'mujoco'},
    seeds={'catalog'},
    payload={'mount_site', 'max_kg', 'anchors_kg', 'rows', 'center_m', 'offset_m', 'radius_m',
             'empty_probability', 'catalog_sha256'},
    hardware={'nominal_probability', 'link_mass_scale', 'link_com_offset_m', 'link_inertia_scale',
              'damping_add', 'frictionloss_add', 'armature', 'kp_scale', 'kv_scale'},
    armature={'mode', 'range'},
)


def preset(name):
    path = PRESETS/f'{name}.json'
    if not path.is_file():
        raise ValueError(f'Unknown DR preset: {name}')
    return path


def _keys(obj, kind):
    if not isinstance(obj, dict):
        raise ValueError(f'DR profile {kind} must be an object')
    if set(obj) != _KEYS[kind]:
        extra, missing = sorted(set(obj) - _KEYS[kind]), sorted(_KEYS[kind] - set(obj))
        raise ValueError(f'DR profile {kind}: unknown fields {extra}, missing fields {missing}')
    return obj


def _finite(value, label):
    if isinstance(value, bool):
        raise ValueError(f'Invalid {label}')
    try:
        x = np.array(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid {label}') from exc
    if not np.isfinite(x).all():
        raise ValueError(f'Invalid {label}: values must be finite')
    return x


def _probability(value, label):
    x = _finite(value, label)
    if x.shape != () or not 0 <= x <= 1:
        raise ValueError(f'Invalid {label}: expected a probability')
    return float(x)


def _ranges(value, n, label, nominal, minimum=None, exclusive=False):
    """One [lo, hi] for every entry, or n pairs. Bounds must contain the nominal value."""
    x = _finite(value, label)
    if x.shape == (2,):
        x = np.repeat(x[None], n, 0)
    if x.shape != (n, 2):
        raise ValueError(f'Invalid {label}: expected [lo, hi] or {n} pairs')
    if np.any(x[:, 0] > x[:, 1]):
        raise ValueError(f'Invalid {label}: lower bound exceeds upper bound')
    if np.any(x[:, 0] > nominal) or np.any(x[:, 1] < nominal):
        raise ValueError(f'Invalid {label}: range must contain the nominal value {nominal}')
    if minimum is not None and (np.any(x <= minimum) if exclusive else np.any(x < minimum)):
        raise ValueError(f'Invalid {label}: values below the physical minimum')
    return x


def _vector3(value, label, minimum=None):
    x = _finite(value, label)
    if x.shape == ():
        x = np.repeat(x, 3)
    if x.shape != (3,) or (minimum is not None and np.any(x < minimum)):
        raise ValueError(f'Invalid {label}: expected 3 values')
    return x


def validate_profile(profile, n):
    """Strictly parse a profile for an n-joint scene into resolved numeric bounds."""
    p = _keys(profile, 'top')
    if p['schema'] != SCHEMA:
        raise ValueError(f'Unknown DR profile schema: {p["schema"]!r}')
    if p['units'] != UNITS:
        raise ValueError(f'DR profile units must be exactly {UNITS!r}')
    if not isinstance(p['name'], str) or not p['name'] or not isinstance(p['description'], str):
        raise ValueError('DR profile name/description must be strings')
    b = _keys(p['binding'], 'binding')
    for key in ('scene_digest', 'mujoco'):
        if b[key] is not None and not isinstance(b[key], str):
            raise ValueError(f'Invalid binding.{key}')
    if b['joint_names'] is not None and (not isinstance(b['joint_names'], list)
                                         or not all(isinstance(x, str) for x in b['joint_names'])):
        raise ValueError('Invalid binding.joint_names')
    s = _keys(p['seeds'], 'seeds')
    if not isinstance(s['catalog'], int) or isinstance(s['catalog'], bool) or not 0 <= s['catalog'] < 2**63:
        raise ValueError('Invalid seeds.catalog')

    pay = _keys(p['payload'], 'payload')
    if not isinstance(pay['mount_site'], str) or not pay['mount_site']:
        raise ValueError('Invalid payload.mount_site')
    max_kg = float(_finite(pay['max_kg'], 'payload.max_kg'))
    if not 0 < max_kg <= 1000:
        raise ValueError('Invalid payload.max_kg')
    anchors = _finite(pay['anchors_kg'], 'payload.anchors_kg')
    if (anchors.ndim != 1 or anchors.size == 0 or anchors[0] != 0 or np.any(np.diff(anchors) <= 0)
            or anchors[-1] > max_kg):
        raise ValueError('Invalid payload.anchors_kg: sorted unique kg in [0, max_kg] starting at 0')
    rows = pay['rows']
    if not isinstance(rows, int) or isinstance(rows, bool) or not anchors.size < rows <= 1_000_000:
        raise ValueError('Invalid payload.rows: must exceed anchor count')
    radius = float(_finite(pay['radius_m'], 'payload.radius_m'))
    if not 0 < radius <= 1:
        raise ValueError('Invalid payload.radius_m')
    if pay['catalog_sha256'] is not None and (not isinstance(pay['catalog_sha256'], str)
                                              or len(pay['catalog_sha256']) != 64):
        raise ValueError('Invalid payload.catalog_sha256')

    h = _keys(p['hardware'], 'hardware')
    arm = _keys(h['armature'], 'armature')
    if arm['mode'] not in ('add', 'scale'):
        raise ValueError('Invalid hardware.armature.mode: expected add or scale')
    return dict(
        binding=b, catalog_seed=s['catalog'],
        payload=dict(mount_site=pay['mount_site'], max_kg=max_kg, anchors_kg=anchors, rows=rows,
                     center_m=_vector3(pay['center_m'], 'payload.center_m'),
                     offset_m=_vector3(pay['offset_m'], 'payload.offset_m', 0), radius_m=radius,
                     empty_probability=_probability(pay['empty_probability'], 'payload.empty_probability'),
                     catalog_sha256=pay['catalog_sha256']),
        hardware=dict(
            nominal_probability=_probability(h['nominal_probability'], 'hardware.nominal_probability'),
            link_mass_scale=_ranges(h['link_mass_scale'], 1, 'hardware.link_mass_scale', 1, 0, True)[0],
            link_com_offset_m=_vector3(h['link_com_offset_m'], 'hardware.link_com_offset_m', 0),
            link_inertia_scale=_ranges(h['link_inertia_scale'], 1, 'hardware.link_inertia_scale', 1, 0, True)[0],
            damping_add=_ranges(h['damping_add'], n, 'hardware.damping_add', 0),
            frictionloss_add=_ranges(h['frictionloss_add'], n, 'hardware.frictionloss_add', 0),
            armature_mode=arm['mode'],
            armature=_ranges(arm['range'], n, 'hardware.armature.range', 1 if arm['mode'] == 'scale' else 0,
                             0, arm['mode'] == 'scale'),
            kp_scale=_ranges(h['kp_scale'], n, 'hardware.kp_scale', 1, 0, True),
            kv_scale=_ranges(h['kv_scale'], n, 'hardware.kv_scale', 1, 0, True)))


# ---------- torch rigid-body helpers (batched, device agnostic) ----------

def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat(r):
    """Rotation matrix to unit quaternion (w >= 0), branch-free over the batch."""
    m = r.reshape(-1, 3, 3)
    t = torch.stack((1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                     1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]), -1)
    k = t.argmax(-1)
    s = torch.sqrt(t.gather(1, k[:, None]).clamp_min(1e-300))[:, 0]*2
    cand = torch.stack((
        torch.stack((s/4, (m[:, 2, 1]-m[:, 1, 2])/s, (m[:, 0, 2]-m[:, 2, 0])/s, (m[:, 1, 0]-m[:, 0, 1])/s), -1),
        torch.stack(((m[:, 2, 1]-m[:, 1, 2])/s, s/4, (m[:, 0, 1]+m[:, 1, 0])/s, (m[:, 0, 2]+m[:, 2, 0])/s), -1),
        torch.stack(((m[:, 0, 2]-m[:, 2, 0])/s, (m[:, 0, 1]+m[:, 1, 0])/s, s/4, (m[:, 1, 2]+m[:, 2, 1])/s), -1),
        torch.stack(((m[:, 1, 0]-m[:, 0, 1])/s, (m[:, 0, 2]+m[:, 2, 0])/s, (m[:, 1, 2]+m[:, 2, 1])/s, s/4), -1)), 1)
    q = cand[torch.arange(len(m), device=m.device), k]
    q = q*torch.where(q[:, :1] < 0, -1., 1.).to(q)
    return (q/q.norm(dim=-1, keepdim=True)).reshape(*r.shape[:-2], 4)


def sym6(t):
    """[..., 3, 3] symmetric tensor -> [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]."""
    return torch.stack((t[..., 0, 0], t[..., 1, 1], t[..., 2, 2], t[..., 0, 1], t[..., 0, 2], t[..., 1, 2]), -1)


def unsym6(v):
    xx, yy, zz, xy, xz, yz = v.unbind(-1)
    return torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), -1).reshape(*v.shape[:-1], 3, 3)


def tensor_in_body(inertia, iquat):
    r = quat_to_mat(iquat)
    return r @ torch.diag_embed(inertia) @ r.transpose(-1, -2)


def _shift(d):
    """Parallel-axis term |d|^2 E - d d^T for a unit point mass."""
    eye = torch.eye(3, dtype=d.dtype, device=d.device)
    return (d*d).sum(-1)[..., None, None]*eye - d[..., :, None]*d[..., None, :]


def physical_inertia(principal, tol=1e-12):
    """Positive principal moments satisfying the rigid-body triangle inequality."""
    a, b, c = principal.unbind(-1)
    scale = principal.abs().amax(-1).clamp_min(1e-300)
    return (principal > 0).all(-1) & (a+b >= c - tol*scale) & (a+c >= b - tol*scale) & (b+c >= a - tol*scale)


# ---------- bound profile ----------

class BoundDR:
    def __init__(self, model, spec, profile, source=None):
        # Identity first, so a profile for another robot fails as such before width checks.
        b = _keys(_keys(profile, 'top')['binding'], 'binding')
        if b['scene_digest'] is not None and b['scene_digest'] != digest(spec):
            raise ValueError('DR profile is bound to a different scene digest')
        if b['joint_names'] is not None and b['joint_names'] != spec['joint_names']:
            raise ValueError('DR profile is bound to different joint names')
        if b['mujoco'] is not None and b['mujoco'] != mj.__version__:
            raise ValueError(f'DR profile requires MuJoCo {b["mujoco"]}, running {mj.__version__}')
        lay = layout(model, spec)
        n = lay['n']
        cfg = validate_profile(profile, n)
        pay, hw = cfg['payload'], cfg['hardware']
        mount = mount_frame(model, pay['mount_site'], lay['bodies'][-1])
        base_arm = model.dof_armature.copy()
        if hw['armature_mode'] == 'scale' and np.any(base_arm <= 0):
            raise ValueError('Armature scale mode requires positive compiled armature; use additive bounds')
        for label, base, add in (('damping', model.dof_damping, hw['damping_add']),
                                 ('frictionloss', model.dof_frictionloss, hw['frictionloss_add']),
                                 *((('armature', base_arm, hw['armature']),) if hw['armature_mode'] == 'add' else ())):
            if np.any(base + add[:, 0] < 0):
                raise ValueError(f'Invalid hardware.{label}: realized value below zero')
        self.profile, self.config, self.layout, self.mount = profile, cfg, lay, mount
        self.n, self.links = n, list(lay['bodies'])
        L = len(self.links)
        self.mount_body = mount['body']
        self.scene_digest = digest(spec)
        f64 = torch.float64
        self.base = {k: torch.tensor(np.array(getattr(model, k)), dtype=f64) for k in MUTABLE_FIELDS}
        self._base_native = {k: np.array(getattr(model, k)) for k in MUTABLE_FIELDS}

        # Hardware layout, realized nominal values and bounds.
        sizes = dict(link_mass_scale=L, link_com_offset=3*L, link_inertia_scale=L, dof_damping=n,
                     dof_frictionloss=n, dof_armature=n, kp_scale=n, kv_scale=n)
        self.hardware_slices, start = {}, 0
        for key, size in sizes.items():
            self.hardware_slices[key] = slice(start, start+size)
            start += size
        self.hardware_dim = start
        lo = np.concatenate([np.full(L, hw['link_mass_scale'][0]), np.tile(-hw['link_com_offset_m'], L),
                             np.full(L, hw['link_inertia_scale'][0]), model.dof_damping + hw['damping_add'][:, 0],
                             model.dof_frictionloss + hw['frictionloss_add'][:, 0],
                             (base_arm * hw['armature'][:, 0]) if hw['armature_mode'] == 'scale'
                             else base_arm + hw['armature'][:, 0], hw['kp_scale'][:, 0], hw['kv_scale'][:, 0]])
        hi = np.concatenate([np.full(L, hw['link_mass_scale'][1]), np.tile(hw['link_com_offset_m'], L),
                             np.full(L, hw['link_inertia_scale'][1]), model.dof_damping + hw['damping_add'][:, 1],
                             model.dof_frictionloss + hw['frictionloss_add'][:, 1],
                             (base_arm * hw['armature'][:, 1]) if hw['armature_mode'] == 'scale'
                             else base_arm + hw['armature'][:, 1], hw['kp_scale'][:, 1], hw['kv_scale'][:, 1]])
        nominal = np.concatenate([np.ones(L), np.zeros(3*L), np.ones(L), model.dof_damping, model.dof_frictionloss,
                                  base_arm, np.ones(n), np.ones(n)])
        self.hardware_low, self.hardware_high = lo, hi
        self.nominal_hardware = torch.tensor(nominal, dtype=f64)

        # Deterministic payload catalog.
        self.catalog, self.catalog_kg, self.catalog_offset = self._catalog()
        self.anchor_count = len(pay['anchors_kg'])
        self.catalog_sha256 = hashlib.sha256(b''.join(np.ascontiguousarray(x, '<f8').tobytes() for x in (
            self.catalog.numpy(), self.catalog_kg, self.catalog_offset))).hexdigest()
        if pay['catalog_sha256'] is not None and pay['catalog_sha256'] != self.catalog_sha256:
            raise ValueError('DR profile catalog hash is stale for this scene/profile')
        self.compose(self.catalog, self.nominal_hardware.expand(len(self.catalog), -1))  # validates every row

        # Context normalization: payload columns from the catalog envelope, hardware from bounds.
        corners = torch.tensor(np.stack((lo, hi)), dtype=f64)
        truth = torch.cat((self._truth(self.compose(self.catalog, self.nominal_hardware.expand(len(self.catalog), -1))),
                           self._truth(self.compose(torch.zeros(1, PAYLOAD_DIM, dtype=f64), self.nominal_hardware[None]))))
        tlo, thi = truth.amin(0).numpy(), truth.amax(0).numpy()
        clo, chi = np.r_[tlo, corners[0].numpy()], np.r_[thi, corners[1].numpy()]
        width = (chi - clo)/2
        active = width > 1e-12*np.maximum(1, np.abs(clo + chi)/2)
        self.context_center = torch.tensor((clo + chi)/2, dtype=f64)
        self.context_scale = torch.tensor(np.where(active, width, 1.), dtype=f64)
        self.active_indices = torch.tensor(np.flatnonzero(active), dtype=torch.long)
        self.context_dim = PAYLOAD_DIM + self.hardware_dim
        names = model.body
        self.context_names = (['mount_mass', 'mount_com_x', 'mount_com_y', 'mount_com_z', 'mount_Ixx', 'mount_Iyy',
                               'mount_Izz', 'mount_Ixy', 'mount_Ixz', 'mount_Iyz']
                              + [f'{names(b).name}.mass_scale' for b in self.links]
                              + [f'{names(b).name}.com_d{a}' for b in self.links for a in 'xyz']
                              + [f'{names(b).name}.inertia_scale' for b in self.links]
                              + [f'{j}.{k}' for k in ('damping', 'frictionloss', 'armature', 'kp_scale', 'kv_scale')
                                 for j in spec['joint_names']])
        self.provenance = dict(
            schema=SCHEMA, profile=profile['name'], profile_digest=digest(profile),
            profile_sha256=None if source is None else hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            scene_digest=self.scene_digest, mujoco=mj.__version__, units=UNITS,
            catalog_seed=cfg['catalog_seed'], catalog_rows=pay['rows'], catalog_sha256=self.catalog_sha256,
            rng_streams=dict(payload='SeedSequence(seed, spawn_key=(1,))', hardware='SeedSequence(seed, spawn_key=(2,))'),
            mount=dict(site=pay['mount_site'], body=names(self.mount_body).name,
                       site_pos=mount['pos'].tolist(), site_quat=mount['quat'].tolist(),
                       overlaps_randomized_link=self.mount_body in self.links),
            links=[names(b).name for b in self.links], joints=list(spec['joint_names']),
            armature_mode=hw['armature_mode'], hardware_low=lo.tolist(), hardware_high=hi.tolist(),
            nominal_probability=hw['nominal_probability'], empty_probability=pay['empty_probability'],
            anchors_kg=pay['anchors_kg'].tolist(), context_names=self.context_names,
            context_center=self.context_center.tolist(), context_scale=self.context_scale.tolist(),
            active_indices=self.active_indices.tolist(), mutable_fields=list(MUTABLE_FIELDS),
            derived_fields=list(DERIVED_FIELDS))

    # ----- payload rows -----
    def _row(self, kg, offset):
        pay = self.config['payload']
        kg = np.asarray(kg, dtype=float)
        local = pay['center_m'] + np.asarray(offset, dtype=float)
        com = self.mount['pos'] + local @ self.mount['rot'].T
        own = .4*kg*pay['radius_m']**2  # solid sphere: isotropic, so tool rotation leaves it unchanged
        row = np.concatenate([kg[..., None], com, own[..., None].repeat(3, -1), np.zeros(kg.shape + (3,))], -1)
        return np.where(kg[..., None] > 0, row, 0.)

    def _catalog(self):
        pay = self.config['payload']
        rng = np.random.default_rng(self.config['catalog_seed'])
        free = pay['rows'] - len(pay['anchors_kg'])
        kg = np.r_[pay['anchors_kg'], rng.uniform(0, pay['max_kg'], free)]
        offset = np.r_[np.zeros((len(pay['anchors_kg']), 3)), rng.uniform(-1, 1, (free, 3))*pay['offset_m']]
        return torch.tensor(self._row(kg, offset), dtype=torch.float64), kg, offset

    def row_for_kg(self, kg):
        """Centered row for a fixed evaluation payload; 0 kg is the exact nominal bypass."""
        kg = float(kg)
        if not math.isfinite(kg) or not 0 <= kg <= self.config['payload']['max_kg']:
            raise ValueError(f'Payload must be in [0, {self.config["payload"]["max_kg"]}] kg')
        return torch.tensor(self._row(kg, np.zeros(3)), dtype=torch.float64)

    # ----- sampling -----
    def make_rngs(self, seed):
        return dict(payload=np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(1,)))),
                    hardware=np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(2,)))))

    def sample_payload(self, rng, count=None):
        shape = () if count is None else (count,)
        empty = rng.random(shape) < self.config['payload']['empty_probability']
        index = rng.integers(self.anchor_count, len(self.catalog), shape)
        rows = self.catalog[torch.as_tensor(index)]
        return torch.where(torch.from_numpy(np.asarray(empty))[..., None], torch.zeros_like(rows), rows)

    def sample_hardware(self, rng, count=None):
        shape = () if count is None else (count,)
        nominal = rng.random(shape) < self.config['hardware']['nominal_probability']
        u = rng.random(shape + (self.hardware_dim,))
        hw = torch.tensor(self.hardware_low + (self.hardware_high - self.hardware_low)*u, dtype=torch.float64)
        return torch.where(torch.from_numpy(np.asarray(nominal))[..., None], self.nominal_hardware.expand_as(hw), hw)

    def sample(self, rngs, count=None):
        return self.sample_payload(rngs['payload'], count), self.sample_hardware(rngs['hardware'], count)

    def check_row(self, row):
        row = torch.as_tensor(row, dtype=torch.float64)
        if row.shape[-1:] != (PAYLOAD_DIM,) or not torch.isfinite(row).all() or (row[..., 0] < 0).any():
            raise ValueError('Invalid payload row')
        return row

    def check_hardware(self, hw):
        hw = torch.as_tensor(hw, dtype=torch.float64)
        if hw.shape[-1:] != (self.hardware_dim,) or not torch.isfinite(hw).all():
            raise ValueError('Invalid hardware draw')
        lo, hi = (torch.tensor(x, dtype=torch.float64, device=hw.device) for x in (self.hardware_low, self.hardware_high))
        span = (hi - lo).abs().clamp_min(1.)
        if ((hw < lo - 1e-12*span) | (hw > hi + 1e-12*span)).any():
            raise ValueError('Hardware draw outside profile bounds')
        return hw

    # ----- composition -----
    def compose(self, rows, hardware, check=True):
        """Batched mutable model fields from immutable base, hardware first, then one payload merge."""
        rows, hw = torch.as_tensor(rows), torch.as_tensor(hardware)
        B, dev, dt = rows.shape[0], rows.device, rows.dtype
        base = {k: v.to(dev, dt) for k, v in self.base.items()}
        s = self.hardware_slices
        links = torch.tensor(self.links, device=dev)
        L = len(self.links)
        mass = base['body_mass'].expand(B, -1).clone()
        ipos = base['body_ipos'].expand(B, -1, -1).clone()
        inertia = base['body_inertia'].expand(B, -1, -1).clone()
        iquat = base['body_iquat'].expand(B, -1, -1).clone()
        mass[:, links] = base['body_mass'][links]*hw[:, s['link_mass_scale']]
        ipos[:, links] = base['body_ipos'][links] + hw[:, s['link_com_offset']].reshape(B, L, 3)
        inertia[:, links] = base['body_inertia'][links]*hw[:, s['link_inertia_scale'], None]

        k = self.mount_body
        m0, c0, I0 = mass[:, k], ipos[:, k], tensor_in_body(inertia[:, k], iquat[:, k])
        mp, cp, Ip = rows[:, 0], rows[:, 1:4], unsym6(rows[:, 4:10])
        loaded = mp > 0
        total = m0 + mp
        safe = torch.where(loaded, total, torch.ones_like(total))
        com = torch.where((m0 > 0)[:, None], (m0[:, None]*c0 + mp[:, None]*cp)/safe[:, None], cp)
        merged = I0 + m0[:, None, None]*_shift(c0 - com) + Ip + mp[:, None, None]*_shift(cp - com)
        eye = torch.eye(3, dtype=dt, device=dev).expand(B, 3, 3)
        merged = torch.where(loaded[:, None, None], (merged + merged.transpose(-1, -2))/2, eye)
        principal, axes = torch.linalg.eigh(merged)
        axes = axes*torch.where(torch.linalg.det(axes) < 0, -1., 1.).to(axes)[:, None, None]
        mass[:, k] = torch.where(loaded, total, m0)
        ipos[:, k] = torch.where(loaded[:, None], com, c0)
        inertia[:, k] = torch.where(loaded[:, None], principal, inertia[:, k])
        iquat[:, k] = torch.where(loaded[:, None], mat_to_quat(axes), iquat[:, k])

        arm = hw[:, s['dof_armature']]
        gain = base['actuator_gainprm'].expand(B, -1, -1).clone()
        bias = base['actuator_biasprm'].expand(B, -1, -1).clone()
        gain[..., 0] = base['actuator_gainprm'][:, 0]*hw[:, s['kp_scale']]
        bias[..., 1] = base['actuator_biasprm'][:, 1]*hw[:, s['kp_scale']]
        bias[..., 2] = base['actuator_biasprm'][:, 2]*hw[:, s['kv_scale']]
        out = dict(body_mass=mass, body_ipos=ipos, body_inertia=inertia, body_iquat=iquat,
                   dof_damping=hw[:, s['dof_damping']].clone(), dof_frictionloss=hw[:, s['dof_frictionloss']].clone(),
                   dof_armature=arm.clone(), actuator_gainprm=gain, actuator_biasprm=bias)
        if check:
            moved = inertia[:, links]
            if (not bool(physical_inertia(inertia[loaded, k]).all()) or not bool(physical_inertia(moved).all())
                    or bool((mass[:, links] <= 0).any())):
                raise ValueError('Composed inertia is not physical')
        return out

    def _truth(self, fields):
        k = self.mount_body
        return torch.cat((fields['body_mass'][:, k, None], fields['body_ipos'][:, k],
                          sym6(tensor_in_body(fields['body_inertia'][:, k], fields['body_iquat'][:, k]))), -1)

    def raw_theta(self, rows, hardware):
        rows, hardware = torch.as_tensor(rows), torch.as_tensor(hardware)
        return torch.cat((self._truth(self.compose(rows, hardware, check=False)), hardware), -1)

    def theta(self, rows, hardware):
        raw = self.raw_theta(rows, hardware)
        return (raw - self.context_center.to(raw))/self.context_scale.to(raw)

    def read_theta(self, model, hardware):
        """Read effective mount, link, DOF and actuator labels from the native model."""
        def tensor(field):
            return torch.from_numpy(np.array(getattr(model, field)))[None]

        links = self.links
        mass, ipos, inertia, iquat = (tensor(k) for k in MUTABLE_FIELDS[:4])
        kv = tensor('actuator_biasprm')[0, :, 2]
        kv0 = self.base['actuator_biasprm'][:, 2]
        mass_scale = mass[0, links] / self.base['body_mass'][links]
        com_offset = ipos[0, links] - self.base['body_ipos'][links]
        inertia_scale = (inertia[0, links] / self.base['body_inertia'][links]).mean(-1)
        if self.mount_body in links:
            # The final composed inertial row cannot encode both components independently.
            # This link's pre-merge values come from the same deterministic composition.
            k = links.index(self.mount_body)
            sl = self.hardware_slices
            hw = torch.as_tensor(hardware)
            mass_scale[k] = hw[sl['link_mass_scale']][k]
            com_offset[k] = hw[sl['link_com_offset']].reshape(-1, 3)[k]
            inertia_scale[k] = hw[sl['link_inertia_scale']][k]
        realized = torch.cat((mass_scale, com_offset.flatten(), inertia_scale,
                              tensor('dof_damping')[0], tensor('dof_frictionloss')[0], tensor('dof_armature')[0],
                              tensor('actuator_gainprm')[0, :, 0] / self.base['actuator_gainprm'][:, 0],
                              torch.where(kv0 != 0, kv / torch.where(kv0 != 0, kv0, 1.), 1.)))
        fields = dict(body_mass=mass, body_ipos=ipos, body_inertia=inertia, body_iquat=iquat)
        raw = torch.cat((self._truth(fields), realized[None]), -1)
        return (raw - self.context_center) / self.context_scale

    # ----- native application -----
    def check_model(self, model):
        if any(not np.array_equal(getattr(model, k), v) for k, v in self._base_native.items()):
            raise ValueError('Model fields differ from the scene this DR profile was bound to')

    def apply(self, model, scratch, row, hardware):
        """Write composed fields into a private native model and recompute derived constants."""
        row, hw = self.check_row(row).reshape(1, PAYLOAD_DIM), self.check_hardware(hardware).reshape(1, -1)
        fields = self.compose(row, hw)
        for key, value in fields.items():
            getattr(model, key)[:] = value[0].cpu().numpy()
        mj.mj_setConst(model, scratch)
        return fields

    @staticmethod
    def readback(model):
        out = {k: np.array(getattr(model, k)) for k in MUTABLE_FIELDS + DERIVED_FIELDS if '.' not in k}
        out['stat.meaninertia'] = np.array(model.stat.meaninertia)
        return out


def load_dr(scene, path):
    """Bind a DR profile JSON to a scene directory or an already loaded ``(model, spec)``."""
    model, spec = load_scene(Path(scene)) if isinstance(scene, (str, Path)) else scene
    path = Path(path)
    try:
        profile = json.loads(path.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read DR profile {path}: {exc}') from exc
    return BoundDR(model, spec, profile, source=path)


def private_model(model):
    return copy.deepcopy(model)
