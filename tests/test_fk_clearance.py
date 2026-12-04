"""Native geometry and autograd contracts for the optional clearance reward."""
import mujoco as mj
import numpy as np
import pytest
import torch

from superreach.urdf.fk_clearance import FKClearance, collision_pairs, segment_distance


@pytest.mark.parametrize('ends,expected', [
    ([(0, 0, 0), (2, 0, 0), (1, -1, 1), (1, 1, 1)], 1.),  # Skew, interior optimum.
    ([(0, 0, 0), (2, 0, 0), (1, 1, 0), (3, 1, 0)], 1.),    # Parallel, overlapping intervals.
    ([(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 1, 0)], 2**.5),  # Endpoint pair.
    ([(0, 0, 0), (2, 0, 0), (1, 0, 0), (1, 0, 0)], 0.),    # Coincident point and segment.
    ([(0, 0, 0), (0, 0, 0), (2, 0, 0), (2, 0, 0)], 2.),    # Two point segments.
])
def test_segment_distance_and_finite_subgradient(ends, expected):
    x = torch.tensor(ends, dtype=torch.float64, requires_grad=True)
    value = segment_distance(*x)
    torch.testing.assert_close(value, x.new_tensor(expected), rtol=0, atol=1e-12)
    value.backward()
    assert torch.isfinite(x.grad).all()
    if expected:
        assert x.grad.abs().sum() > 0


def model(xml):
    return mj.MjModel.from_xml_string(xml)


def test_pair_admission_matches_native_filters():
    # All shapes overlap at reset; isolate structural admission from broadphase.
    m = model('''<mujoco><worldbody>
      <geom name="world" type="sphere" size=".1"/>
      <body name="base"><geom name="base_g" type="sphere" size=".1"/>
        <body name="arm"><joint/><geom name="arm_g" type="sphere" size=".1"/>
          <body name="fixed"><geom name="fixed_g" type="sphere" size=".1"/>
            <body name="wrist"><joint/><geom name="wrist_g" type="sphere" size=".1"/>
              <body name="tip"><joint/>
                <geom name="tip_g" type="sphere" size=".1"/>
                <geom name="visual" type="sphere" size=".1" contype="0" conaffinity="0"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </worldbody><contact>
        <exclude body1="base" body2="wrist"/>
        <pair geom1="fixed_g" geom2="visual"/>
    </contact></mujoco>''')
    data = mj.MjData(m)
    for disable_parent in (False, True):
        if disable_parent:
            m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_FILTERPARENT
        mj.mj_forward(m, data)
        actual = {tuple(sorted(c.geom.tolist())) for c in data.contact if min(c.geom) > 0}
        assert actual == set(collision_pairs(m))
        assert (1, 2) in actual  # World-welded base-parent still eligible.
        assert (1, 4) not in actual  # Explicitly excluded.
        assert (3, 6) in actual  # Explicit pair overrides zero masks.
        assert ((3, 4) in actual) == disable_parent


def test_fk_native_noncentral_pivot_and_clearance_gradient():
    m = model('''<mujoco><compiler angle="radian"/><worldbody>
      <body pos=".55 -.18 0"><geom type="sphere" size=".15"/></body>
      <body quat=".92387953 0 0 .38268343">
        <joint pos=".2 .1 0" axis="0 0 1" ref=".15"/>
        <geom pos=".5 0 0" type="sphere" size=".18"/>
        <body pos=".4 -.1 0" quat=".70710678 0 0 -.70710678">
          <geom pos=".3 .1 0" type="sphere" size=".12"/>
        </body>
      </body>
    </worldbody></mujoco>''')
    fk, data = FKClearance(m), mj.MjData(m)
    q = torch.linspace(-1.7, 2.3, 61, dtype=torch.double).unsqueeze(-1).requires_grad_()
    native = []
    for row in q.detach().numpy():
        data.qpos[:] = row
        mj.mj_forward(m, data)
        native.append([np.linalg.norm(data.geom_xpos[a]-data.geom_xpos[b])-m.geom_size[a, 0]-m.geom_size[b, 0]
                       for a, b in fk.pairs])
    torch.testing.assert_close(fk(q), torch.tensor(np.asarray(native)), atol=1e-10, rtol=0)
    raw = fk.penalty(q, .03)
    colliding = next(i for i, row in enumerate(native) if min(row) < -.01)
    safe = next(i for i, row in enumerate(native) if min(row) > .03)
    assert raw[colliding] > 0 and raw[safe] == 0
    raw.sum().backward()
    assert torch.isfinite(q.grad).all() and q.grad[colliding].abs() > 0 and q.grad[safe] == 0
    assert torch.autograd.gradcheck(lambda x: fk.penalty(x, .03), (q[colliding].detach().requires_grad_(),))


def test_no_collision_pairs_produce_zero_penalty():
    m = model('<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>')
    fk = FKClearance(m)
    q = torch.randn(2, 3, 1, requires_grad=True)
    p = fk.penalty(q, .03)
    assert p.shape == (2, 3) and not p.any()
    p.sum().backward()
    assert torch.equal(q.grad, torch.zeros_like(q))



def test_tight_fk_calibration_and_penetration_gradient():
    from superreach.urdf.fk_clearance import fit_tight_clearance, load_tight_clearance, native_depth

    m = model("""<mujoco><worldbody>
      <body><geom type="sphere" size=".10" pos=".4 0 0"/></body>
      <body><joint type="hinge" axis="0 0 1"/><geom type="sphere" size=".10" pos=".4 0 0"/></body>
      <body pos="2 0 0"><geom type="sphere" size=".10"/></body>
    </worldbody></mujoco>""")
    hold = np.array([[1.0], [1.3]])
    fit = fit_tight_clearance(m, [[-1., 1.]], hold, samples=500)
    fk = load_tight_clearance(m, fit)
    assert len(fk.pairs) == len(fit['pruned']) == 1
    assert fk.penalty(torch.from_numpy(hold).float(), .03).count_nonzero() == 0
    q = torch.tensor([.31], dtype=torch.float64, requires_grad=True)
    assert native_depth(m, fk.pairs, q.detach().numpy()[None]).item() > 0
    (gradient,) = torch.autograd.grad(fk.penalty(q, .03), q)
    assert torch.isfinite(gradient).all() and gradient.abs().item() > 0
    assert torch.autograd.gradcheck(lambda x: fk.penalty(x, .03), (q,))
