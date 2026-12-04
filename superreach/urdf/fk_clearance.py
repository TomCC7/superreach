"""Differentiable sampled-pose self clearance for prepared fixed-base scenes."""
from itertools import combinations

import mujoco as mj
import numpy as np
import torch
from torch import nn

from ..geometry import inv, mul, rotate


def collision_pairs(model):
    """Eligible robot geom pairs, before spatial broadphase (no world obstacles)."""
    if model.opt.disableflags & (mj.mjtDisableBit.mjDSBL_CONTACT | mj.mjtDisableBit.mjDSBL_CONSTRAINT):
        return []
    body = model.geom_bodyid
    weld = model.body_weldid
    parent = model.body_parentid
    excluded = set(model.exclude_signature.tolist())
    explicit = {tuple(sorted((a, b))) for a, b in zip(model.pair_geom1.tolist(), model.pair_geom2.tolist(), strict=True)}
    filter_parent = not model.opt.disableflags & mj.mjtDisableBit.mjDSBL_FILTERPARENT
    pairs = []
    for a, b in combinations(np.flatnonzero(body).tolist(), 2):
        if (a, b) not in explicit:
            i, j = sorted((int(body[a]), int(body[b])))
            wa, wb = weld[i], weld[j]
            if wa == wb or ((i << 16) | j) in excluded:
                continue
            if filter_parent and wa and wb and (wa == weld[parent[wb]] or wb == weld[parent[wa]]):
                continue
            if not ((model.geom_contype[a] & model.geom_conaffinity[b]) or
                    (model.geom_contype[b] & model.geom_conaffinity[a])):
                continue
        pairs.append((a, b))
    return pairs


def enclose(vertices):
    """Fit a convex enclosing capsule; minimize volume over sampled axes/radii."""
    center = vertices.mean(axis=0)
    _, axes = np.linalg.eigh((vertices-center).T @ (vertices-center))
    best = None
    for axis in np.concatenate((axes.T, np.eye(3))):
        z = (vertices-center) @ axis
        flat = vertices-z[:, None]*axis
        # Center the cross section on its projected bounds, in the axis-normal plane.
        offset = (flat.min(axis=0)+flat.max(axis=0))/2-center
        offset -= (offset @ axis)*axis
        radial2 = ((flat-center-offset)**2).sum(axis=1)
        for r in np.linspace(np.sqrt(radial2.max()), np.sqrt((radial2+z**2).max()), 12):
            reach = np.sqrt(np.maximum(0., r*r-radial2))
            lo, hi = (z+reach).min(), (z-reach).max()
            if lo > hi:
                lo = hi = (lo+hi)/2
            volume = r*r*((hi-lo)+4*r/3)
            if best is None or volume < best[0]:
                best = volume, center+offset+np.stack((lo*axis, hi*axis)), r+1e-8
    assert best is not None
    return best[1:]


def geom_capsule(model, g):
    kind = model.geom_type[g]
    size = model.geom_size[g]
    points = np.zeros((2, 3))
    if kind == mj.mjtGeom.mjGEOM_SPHERE:
        radius = size[0]
    elif kind in (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_CYLINDER):
        points[:, 2] = [-size[1], size[1]]
        radius = size[0]
    elif kind == mj.mjtGeom.mjGEOM_BOX:
        axis = size.argmax()
        points[:, axis] = [-size[axis], size[axis]]
        radius = np.linalg.norm(np.delete(size, axis))
    elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
        axis = size.argmax()
        radius = np.delete(size, axis).max()
        points[:, axis] = [-(size[axis]-radius), size[axis]-radius]
    elif kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start+count].astype(np.float64)
        points, radius = enclose(vertices)
    else:
        raise ValueError(f'Unsupported robot collision geom {g}: type {kind}')
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, model.geom_quat[g])
    mat = mat.reshape(3, 3)
    # A mesh can sit well inside its capsule near the end caps. A second
    # enclosing shape tightens the bound without making penetration invisible.
    points = points @ mat.T + model.geom_pos[g]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        vertices_body = vertices @ mat.T + model.geom_pos[g]
        lo, hi = vertices_body.min(0), vertices_body.max(0)
        return points, radius, (lo+hi)/2, np.array([1., 0., 0., 0.]), (hi-lo)/2
    if kind == mj.mjtGeom.mjGEOM_CAPSULE:
        box_center, half = np.zeros(3), np.array([radius, radius, radius+size[1]])
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        box_center, half = np.zeros(3), np.full(3, radius)
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        box_center, half = np.zeros(3), np.array([radius, radius, size[1]])
    else:
        box_center, half = np.zeros(3), size.copy()
    return points, radius, mat @ box_center + model.geom_pos[g], model.geom_quat[g].copy(), half


def segment_distance(a, b, c, d):
    """Exact segment distance (including parallel lines and point segments)."""
    u, v, w = b-a, d-c, a-c
    # Envelope theorem: the derivative uses the closest parameters, not their
    # derivatives. At ties, choose one minimizer; norm has zero gradient at zero.
    with torch.no_grad():
        dot = lambda x, y: (x*y).sum(dim=-1)
        uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
        uw, vw = dot(u, w), dot(v, w)
        denom_u = torch.where(uu > 0, uu, 1.)
        denom_v = torch.where(vv > 0, vv, 1.)
        n = torch.linalg.cross(u, v)
        det = dot(n, n)
        denom = torch.where(det > 0, det, 1.)
        s0 = dot(torch.linalg.cross(v, w), n)/denom
        t0 = dot(torch.linalg.cross(u, w), n)/denom
        valid = (det > 0) & (s0 >= 0) & (s0 <= 1) & (t0 >= 0) & (t0 <= 1)
        s = torch.stack((torch.zeros_like(uu), torch.ones_like(uu), (-uw/denom_u).clamp(0, 1),
                         ((uv-uw)/denom_u).clamp(0, 1), s0.clamp(0, 1)), -1)
        t = torch.stack(((vw/denom_v).clamp(0, 1), ((vw+uv)/denom_v).clamp(0, 1), torch.zeros_like(vv),
                         torch.ones_like(vv), t0.clamp(0, 1)), -1)
        residual = w.unsqueeze(-2) + s.unsqueeze(-1)*u.unsqueeze(-2) - t.unsqueeze(-1)*v.unsqueeze(-2)
        sq = residual.square().sum(dim=-1)
        sq[..., -1].masked_fill_(~valid, torch.inf)
        pick = sq.argmin(-1, keepdim=True)
        s, t = s.gather(-1, pick), t.gather(-1, pick)
    return torch.linalg.vector_norm(w+s*u-t*v, dim=-1)


class FKClearance(nn.Module):
    """Compile static pair/proxy tables once; forward accepts (..., nq) radians."""
    def __init__(self, model, pairs=None):
        super().__init__()
        self.pairs = tuple(collision_pairs(model) if pairs is None else pairs)
        geoms = sorted({g for pair in self.pairs for g in pair})
        bodies = sorted({int(model.geom_bodyid[g]) for g in geoms})
        needed = set(bodies)
        for body in reversed(range(1, model.nbody)):
            if body in needed:
                needed.add(int(model.body_parentid[body]))
        self.chain = []
        self.bodies = tuple(bodies)
        self.nq = model.nq
        self.register_buffer('basis', torch.eye(3, dtype=torch.float64))
        self.register_buffer('q0', torch.from_numpy(model.qpos0.copy()))
        for i in sorted(needed-{0}):
            j = int(model.body_jntadr[i])
            count = model.body_jntnum[i]
            if count > 1 or (count and model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE):
                raise ValueError('FK clearance expects at most one revolute joint per body')
            joint = int(model.jnt_qposadr[j]) if count else None
            self.chain.append((i, int(model.body_parentid[i]), joint))
            for name, array in [('p', model.body_pos[i]), ('r', model.body_quat[i])]:
                self.register_buffer(f'{name}{i}', torch.from_numpy(array.copy()))
            if count:
                self.register_buffer(f'axis{i}', torch.from_numpy(model.jnt_axis[j].copy()))
                self.register_buffer(f'pivot{i}', torch.from_numpy(model.jnt_pos[j].copy()))
        capsules = [geom_capsule(model, g) for g in geoms]
        ids = {g: k for k, g in enumerate(geoms)}
        def indices(values):
            return torch.tensor(values, dtype=torch.long)
        self.register_buffer('geom_body', indices([bodies.index(model.geom_bodyid[g]) for g in geoms]))
        self.register_buffer('points', torch.from_numpy(np.asarray([x[0] for x in capsules]).reshape(-1, 2, 3)))
        for i, name, width in ((2, 'box_center', 3), (3, 'box_quat', 4), (4, 'box_half', 3)):
            self.register_buffer(name, torch.from_numpy(np.asarray([x[i] for x in capsules]).reshape(-1, width)))
        self.register_buffer('left', indices([ids[a] for a, _ in self.pairs]))
        self.register_buffer('right', indices([ids[b] for _, b in self.pairs]))
        self.register_buffer('radii', torch.tensor([capsules[ids[a]][1]+capsules[ids[b]][1]
                                                    for a, b in self.pairs], dtype=torch.float64))

    def geom_frames(self, q):
        xyz = q.new_zeros((*q.shape[:-1], 3))
        rot = torch.cat((torch.ones_like(xyz[..., :1]), xyz), -1)
        world = {0: (xyz, rot)}
        def buf(name):
            return getattr(self, name).to(dtype=q.dtype)
        q0 = buf('q0')
        for i, parent, j in self.chain:
            xyz, rot = world[parent]
            xyz = xyz + rotate(rot, buf(f'p{i}'))
            rot = mul(rot, buf(f'r{i}'))
            if j is not None:
                pivot = buf(f'pivot{i}')
                anchor = xyz + rotate(rot, pivot)
                h = .5*(q[..., j:j+1]-q0[j])
                rot = mul(rot, torch.cat((h.cos(), h.sin()*buf(f'axis{i}')), -1))
                xyz = anchor - rotate(rot, pivot)
            world[i] = xyz, rot
        xyz, rot = (torch.stack([world[i][k] for i in self.bodies], -2).index_select(-2, self.geom_body) for k in (0, 1))
        return xyz, rot

    def endpoints(self, q):
        if not self.pairs:
            return q.new_empty((*q.shape[:-1], 0, 2, 3))
        xyz, rot = self.geom_frames(q)
        return xyz.unsqueeze(-2) + rotate(rot.unsqueeze(-2), self.points.to(dtype=q.dtype))

    def forward(self, q):
        if not self.pairs:
            return q[..., :0]
        xyz, rot = self.geom_frames(q)
        ends = xyz.unsqueeze(-2) + rotate(rot.unsqueeze(-2), self.points.to(dtype=q.dtype))
        a, b = ends.index_select(-3, self.left).unbind(-2)
        c, d = ends.index_select(-3, self.right).unbind(-2)
        capsule = segment_distance(a, b, c, d) - self.radii.to(dtype=q.dtype)
        return torch.maximum(capsule, self.box_clearance(q, xyz, rot))

    def box_clearance(self, q, xyz, rot):
        center = xyz + rotate(rot, self.box_center.to(dtype=q.dtype))
        quat = mul(rot, self.box_quat.to(dtype=q.dtype))
        axes = rotate(quat.unsqueeze(-2), self.basis.to(dtype=q.dtype))
        delta = center.index_select(-2, self.right)-center.index_select(-2, self.left)
        u, v = (axes.index_select(-3, idx) for idx in (self.left, self.right))
        hu, hv = (self.box_half.to(dtype=q.dtype).index_select(0, idx) for idx in (self.left, self.right))
        # A separating projection onto any unit axis is a lower bound on
        # positive Euclidean clearance; use the six box face normals.
        relative = (u @ v.transpose(-1, -2)).abs()
        du = (u @ delta.unsqueeze(-1)).squeeze(-1).abs()-hu-(relative @ hv.unsqueeze(-1)).squeeze(-1)
        dv = (v @ delta.unsqueeze(-1)).squeeze(-1).abs()-hv-(relative.transpose(-1, -2) @ hu.unsqueeze(-1)).squeeze(-1)
        return torch.maximum(du.amax(-1), dv.amax(-1))

    def penalty(self, q, margin):
        return (margin-self(q)).relu().square().sum(dim=-1)


def mesh_vertices(model, g):
    mesh = model.geom_dataid[g]
    start, size = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    verts = model.mesh_vert[start:start+size].astype(np.float64)
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, model.geom_quat[g])
    return verts @ mat.reshape(3, 3).T + model.geom_pos[g]


def primitives(model, g, parts):
    """Fit local capsules to convex mesh slabs, including interpolated cut faces."""
    if model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
        pts, radius, *_ = geom_capsule(model, g)
        return np.repeat(pts[None], parts, axis=0), np.full(parts, radius)
    mesh = model.geom_dataid[g]
    start, size = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    verts = np.unique(model.mesh_vert[start:start+size].astype(np.float64), axis=0)
    centered = verts - verts.mean(0)
    _, basis = np.linalg.eigh(centered.T @ centered)
    z = centered @ basis[:, -1]
    cuts = np.linspace(z.min(), z.max(), parts+1)
    # Every hull edge is among vertex pairs. Extra crossing points are inside
    # the hull, so do not change the convex hull of the clipped slice.
    faces = [np.empty((0, 3))]
    for cut in cuts[1:-1]:
        i, j = np.flatnonzero(z < cut), np.flatnonzero(z > cut)
        mix = ((cut-z[i, None])/(z[j]-z[i, None])).reshape(-1, 1)
        a, b = np.repeat(verts[i], len(j), axis=0), np.tile(verts[j], (len(i), 1))
        faces.append(a + mix*(b-a))
    faces.append(np.empty((0, 3)))
    fits = [enclose(np.concatenate((verts[(z >= lo) & (z <= hi)], faces[i], faces[i+1])))
            for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True))]
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, model.geom_quat[g])
    return np.stack([pts for pts, _ in fits]) @ mat.reshape(3, 3).T + model.geom_pos[g], np.array([r for _, r in fits])


def native_depth(model, pairs, poses):
    data = mj.MjData(model)
    lookup = {p: i for i, p in enumerate(pairs)}
    depth = np.zeros((len(poses), len(pairs)))
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_collision(model, data)
        for c in data.contact:
            if c.dist < 0:
                j = lookup.get(tuple(sorted(c.geom.tolist())))
                if j is not None:
                    depth[i, j] = max(depth[i, j], -c.dist)
    return depth


class TightFKClearance(FKClearance):
    """Per-pair calibrated union of capsules combined with the v1 OBB bound."""

    def __init__(self, model, pairs, margins=None, supports=(), parts=3):
        super().__init__(model, pairs=pairs)
        geoms = sorted({g for pair in self.pairs for g in pair})
        fits = [primitives(model, g, parts) for g in geoms]
        ids = {g: i for i, g in enumerate(geoms)}
        count = len(pairs)
        margins = np.zeros(count) if margins is None else margins
        self.register_buffer('sub_points', torch.tensor(np.array([x[0] for x in fits]).reshape(-1, parts, 2, 3)))
        self.register_buffer('sub_radii', torch.tensor(np.array([
            fits[ids[a]][1][:, None]+fits[ids[b]][1] for a, b in pairs]).reshape(-1, parts, parts)))
        self.supports = []
        for pair, axes in supports:
            a, b = pairs[pair]
            axes = np.asarray(axes)
            va, vb = (mesh_vertices(model, g) for g in (a, b))
            for key, x in (("axis", axes), ("max", (va @ axes.T).max(0)), ("verts", vb)):
                self.register_buffer(f'support_{key}{pair}', torch.tensor(x, dtype=torch.float64))
            self.supports.append((pair, ids[a], ids[b]))
        self.register_buffer('margins', torch.as_tensor(margins, dtype=torch.float64))

    def forward(self, q):
        if not self.pairs:
            return q[..., :0]
        xyz, rot = self.geom_frames(q)
        points = self.sub_points.to(q.dtype)
        ends = xyz[..., None, None, :] + rotate(rot[..., None, None, :], points)
        a, b = ends.index_select(-4, self.left).unbind(-2)
        c, d = ends.index_select(-4, self.right).unbind(-2)
        gap = segment_distance(*torch.broadcast_tensors(a.unsqueeze(-2), b.unsqueeze(-2),
                                                        c.unsqueeze(-3), d.unsqueeze(-3)))
        gap = (gap - self.sub_radii.to(q.dtype)).amin(dim=(-1, -2))
        gap = torch.maximum(gap, self.box_clearance(q, xyz, rot))
        if not self.supports:
            return gap
        corrected = {}
        for pair, a, b in self.supports:
            axes, support, verts = (getattr(self, f'support_{key}{pair}').to(q.dtype) for key in ('axis', 'max', 'verts'))
            world = rotate(rot[..., a, None, :], axes)
            local = rotate(inv(rot[..., b, None, :]), world)
            # The support-function derivative uses the selected vertex, not the
            # discrete selector. Avoid storing the vertex scan on the tape.
            with torch.no_grad():
                pick = (local @ verts.T).argmin(-1)
            sep = ((xyz[..., b, None, :]-xyz[..., a, None, :])*world).sum(-1)
            sep = sep + (verts[pick]*local).sum(-1) - support
            corrected[pair] = torch.maximum(gap[..., pair], sep.amax(-1))
        return torch.stack([corrected.get(i, gap[..., i]) for i in range(len(self.pairs))], -1)

    def penalty(self, q, margin):
        return (self.margins.to(q.dtype)-self(q)).relu().square().sum(dim=-1)



TIGHT_PROXY = 'slab_capsules_convex_support_v2'


def fit_tight_clearance(model, limits, hold, *, margin=.012, samples=20_000, seed=76):
    """Fit fixed tables; the forward path never sees native contacts or goals."""
    eligible = collision_pairs(model)
    poses = np.random.default_rng(seed).uniform(*np.asarray(limits).T, size=(samples, model.nq))
    depths = native_depth(model, eligible, poses)
    pairs = [pair for pair, hit in zip(eligible, depths.any(0), strict=True) if hit]
    if not pairs or not len(hold) or native_depth(model, eligible, hold).any():
        raise ValueError('Needs native-clear calibration poses and observed collision pairs')
    q = torch.as_tensor(hold, dtype=torch.float64)
    initial = TightFKClearance(model, pairs)
    base = initial(q).numpy()
    xyz, rot = initial.geom_frames(q)
    ids = {g: j for j, g in enumerate(sorted({g for pair in pairs for g in pair}))}
    supports = []
    data = mj.MjData(model)
    for j, (a, b) in enumerate(pairs):
        if any(model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH for g in (a, b)):
            continue
        needs = base[:, j] < margin
        if not needs.any():
            continue
        axes = []
        for i in np.flatnonzero(needs):
            data.qpos[:] = hold[i]
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            witness = np.zeros(6)
            gap = mj.mj_geomDistance(model, data, a, b, 1., witness)
            axis = witness[3:]-witness[:3]
            norm = np.linalg.norm(axis)
            if gap > 0 and norm > 1e-8:
                axes.append(rotate(inv(rot[i, ids[a]]), torch.tensor(axis/norm)).numpy())
        if not axes:
            continue
        axes = torch.tensor(np.asarray(axes))
        pa, pb = ids[a], ids[b]
        va, vb = (torch.tensor(mesh_vertices(model, g)) for g in (a, b))
        world = rotate(rot[:, pa, None], axes)
        local = rotate(inv(rot[:, pb, None]), world)
        sep = ((xyz[:, pb, None]-xyz[:, pa, None])*world).sum(-1)
        sep += (local @ vb.T).amin(-1) - (va @ axes.T).amax(0)
        # Preserve at least 0.1 mm numerical slack where the hull supports it.
        # Greedily select fixed geometric axes; never use a pose lookup at runtime.
        sep = sep.numpy()
        need = (base[:, j] < .0005) & (sep.max(1) >= .0005)
        chosen = []
        for _ in range(len(axes)):
            if not need.any():
                break
            scores = (sep[need] >= .0005).sum(0)
            best = int(scores.argmax())
            chosen.append(best)
            need &= sep[:, best] < .0005
        if chosen:
            supports.append([j, axes[chosen].tolist()])
    bounds = TightFKClearance(model, pairs, supports=supports)(q).numpy().min(0)
    margins = np.clip(bounds-.0001, 0, margin)
    return dict(proxy=TIGHT_PROXY, pairs=pairs, supports=supports, margins=margins.tolist(),
                pruned=[p for p in eligible if p not in pairs], fit_samples=samples, fit_seed=seed)


def load_tight_clearance(model, fit):
    pairs = [tuple(p) for p in fit['pairs']]
    if (fit['proxy'] != TIGHT_PROXY or not pairs or sorted(set(pairs)) != pairs
            or not set(pairs).issubset(collision_pairs(model))):
        raise ValueError('Invalid tight FK pair table')
    margins = np.asarray(fit['margins'], dtype=float)
    if margins.shape != (len(pairs),) or not np.isfinite(margins).all() or (margins < 0).any():
        raise ValueError('Invalid tight FK margin table')
    for j, axes in fit['supports']:
        axes = np.asarray(axes)
        if (not 0 <= j < len(pairs) or axes.ndim != 2 or axes.shape[1] != 3 or not len(axes)
                or not np.allclose(np.linalg.norm(axes, axis=-1), 1.)):
            raise ValueError('Invalid tight FK support axes')
    return TightFKClearance(model, pairs, margins, fit['supports'])
