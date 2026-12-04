"""Physical DR schema, payload oracle, native application and payload-jump contract."""
import copy
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import torch

from superreach.urdf.dr import (DERIVED_FIELDS, MUTABLE_FIELDS, PAYLOAD_DIM, load_dr, mat_to_quat, preset,
                                quat_to_mat, unsym6)
from superreach.urdf.runtime import Plant
from superreach.urdf.scene import digest, layout, load_scene, prepare

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/'examples/simple_6dof_arm.urdf'
PANDA_SCENE = os.environ.get('SUPERREACH_TEST_PANDA_SCENE')
PANDA = Path(PANDA_SCENE or '.')
PANDA_DIGEST = '3615e25cd2eba0d1677ddac35412ece8efc048f0374269512e7445f079c5c8a5'
needs_panda = pytest.mark.skipif(not PANDA_SCENE, reason='Set SUPERREACH_TEST_PANDA_SCENE to the pinned Panda fixture')


# ---------- fixtures ----------

def chain_urdf(path, n):
    """n-joint box chain with alternating axes and a collision base (no penetration at zero q)."""
    links = ['<link name="base"><inertial><mass value="2"/><inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/>'
             '</inertial><collision><geometry><cylinder radius=".08" length=".08"/></geometry></collision></link>']
    for i in range(1, n+1):
        links.append(f'<link name="l{i}"><inertial><origin xyz=".08 0 0"/><mass value="{.3 - .02*i}"/>'
                     f'<inertia ixx=".0002" ixy="0" ixz="0" iyy=".001" iyz="0" izz=".0011"/></inertial>'
                     f'<collision><origin xyz=".09 0 0"/><geometry><box size=".14 .03 .03"/></geometry></collision></link>')
        parent, origin, axis = ('base', '0 0 .1', '0 0 1') if i == 1 else (f'l{i-1}', '.18 0 0', '0 1 0' if i % 2 else '1 0 0')
        links.append(f'<joint name="j{i}" type="revolute"><parent link="{parent}"/><child link="l{i}"/>'
                     f'<origin xyz="{origin}"/><axis xyz="{axis}"/><limit lower="-1.3" upper="1.3" effort="20" velocity="3"/>'
                     f'<dynamics damping=".05"/></joint>')
    path.write_text(f'<?xml version="1.0"?><robot name="chain{n}">{"".join(links)}</robot>')
    return path


@pytest.fixture(scope='module')
def example(tmp_path_factory):
    scene = tmp_path_factory.mktemp('example')/'scene'
    prepare(EXAMPLE, scene)
    return scene


@pytest.fixture(scope='module')
def panda():
    if not PANDA_SCENE:
        pytest.skip('Set SUPERREACH_TEST_PANDA_SCENE to the pinned Panda fixture')
    return load_dr(PANDA, preset('panda-tight-v1'))


def profile(name='general-fixed-arm-v1'):
    return json.loads(preset(name).read_text())


def write(tmp_path, data, name='profile.json'):
    path = tmp_path/name
    path.write_text(json.dumps(data))
    return path


def corner(bound, which):
    return torch.tensor(bound.hardware_high if which == 'high' else bound.hardware_low, dtype=torch.float64)


# ---------- step 1: schema, admission, identity ----------

def mutate(data, keys, value):
    data = copy.deepcopy(data)
    target = data
    for key in keys[:-1]:
        target = target[key]
    if value is KeyError:
        del target[keys[-1]]
    else:
        target[keys[-1]] = value
    return data


BAD = [
    (('schema',), 'superreach.urdf.dr/0', 'schema'),
    (('units',), 'mm', 'units'),
    (('extra',), 1, 'unknown fields'),
    (('payload', 'radius_m'), KeyError, 'missing fields'),
    (('hardware', 'surprise'), 1, 'unknown fields'),
    (('hardware', 'armature', 'mode'), 'mul', 'armature.mode'),
    (('payload', 'max_kg'), -1, 'max_kg'),
    (('payload', 'max_kg'), float('nan'), 'NaN'),  # rejected at JSON parse
    (('payload', 'anchors_kg'), [.5, 1], 'anchors_kg'),
    (('payload', 'anchors_kg'), [0, 1, 1], 'anchors_kg'),
    (('payload', 'anchors_kg'), [0, 3], 'anchors_kg'),
    (('payload', 'rows'), 5, 'rows'),
    (('payload', 'rows'), 2048.0, 'rows'),
    (('payload', 'offset_m'), [-.01, 0, 0], 'offset_m'),
    (('payload', 'empty_probability'), 1.5, 'probability'),
    (('payload', 'mount_site'), 'nonexistent_tool', 'Unknown payload mount site'),
    (('payload', 'catalog_sha256'), '0'*64, 'catalog hash is stale'),
    (('hardware', 'link_mass_scale'), [1.1, .9], 'lower bound exceeds'),
    (('hardware', 'link_mass_scale'), [1.01, 1.1], 'contain the nominal'),
    (('hardware', 'link_inertia_scale'), [0, 1.1], 'physical minimum'),
    (('hardware', 'damping_add'), [-1, .2], 'below zero'),
    (('hardware', 'frictionloss_add'), [[0, .1]]*5, 'pairs'),
    (('hardware', 'kp_scale'), ['a', 1], 'kp_scale'),
    (('hardware', 'nominal_probability'), True, 'nominal_probability'),
    (('hardware', 'armature'), dict(mode='scale', range=[.75, 1.25]), 'positive compiled armature'),
    (('binding', 'scene_digest'), '0'*64, 'different scene digest'),
    (('binding', 'joint_names'), ['a']*6, 'different joint names'),
    (('binding', 'mujoco'), '0.0.1', 'requires MuJoCo'),
    (('seeds', 'catalog'), -1, 'seeds.catalog'),
]


@pytest.mark.parametrize('keys,value,match', BAD, ids=['.'.join(b[0]) + f'-{i}' for i, b in enumerate(BAD)])
def test_profile_rejections(example, tmp_path, keys, value, match):
    with pytest.raises(ValueError, match=match):
        load_dr(example, write(tmp_path, mutate(profile(), keys, value)))


def test_malformed_files_and_wrong_robot(example, tmp_path):
    (tmp_path/'bad.json').write_text('{"schema": ')
    with pytest.raises(ValueError, match='Cannot read DR profile'):
        load_dr(example, tmp_path/'bad.json')
    (tmp_path/'nan.json').write_text(preset('general-fixed-arm-v1').read_text().replace('0.035', 'NaN'))
    with pytest.raises(ValueError, match='Cannot read DR profile'):
        load_dr(example, tmp_path/'nan.json')
    with pytest.raises(ValueError, match='Cannot read DR profile'):
        load_dr(example, tmp_path/'missing.json')
    with pytest.raises(ValueError, match='Unknown DR preset'):
        preset('nope')
    # The Panda-calibrated profile is bound to the Panda scene; any other robot is refused.
    with pytest.raises(ValueError, match='different scene digest'):
        load_dr(example, preset('panda-tight-v1'))
    # A mount site that does not move with the last joint is the wrong tool.
    model, spec = load_scene(example)
    edit = mj.MjSpec.from_string((example/'scene.xml').read_text())
    edit.body('base').add_site(name='base_tool')
    moved = edit.compile()
    with pytest.raises(ValueError, match='does not move with the last'):
        load_dr((moved, spec), write(tmp_path, mutate(profile(), ('payload', 'mount_site'), 'base_tool')))
    # Unexpected actuator transmissions are rejected rather than assumed to be position servos.
    bad = copy.deepcopy(model)
    bad.actuator_gear[2, 0] = 2
    with pytest.raises(ValueError, match='unit-gear'):
        layout(bad, spec)
    bad = copy.deepcopy(model)
    bad.actuator_biasprm[1, 1] = -1
    with pytest.raises(ValueError, match='position servo'):
        layout(bad, spec)


@needs_panda
def test_panda_identity_and_provenance(panda):
    model, spec = load_scene(PANDA)
    assert digest(spec) == PANDA_DIGEST == panda.provenance['scene_digest']
    p = panda.provenance
    assert p['catalog_sha256'] == profile('panda-tight-v1')['payload']['catalog_sha256']
    assert p['mujoco'] == mj.__version__ == '3.11.0'
    assert p['mount'] == dict(site='arm_tcp_site', body='panda_link8', site_pos=[0, 0, 0], site_quat=[1, 0, 0, 0],
                              overlaps_randomized_link=False)
    assert p['links'] == [f'panda_link{i}' for i in range(1, 8)] and p['joints'] == spec['joint_names']
    assert panda.context_dim == 10 + 10*7 == 80 and panda.hardware_dim == 70
    inactive = sorted(set(range(80)) - set(panda.active_indices.tolist()))
    assert [p['context_names'][i] for i in inactive] == (['mount_Ixy', 'mount_Ixz', 'mount_Iyz']
                                                         + [f'panda_joint{i}.kp_scale' for i in range(1, 8)]
                                                         + [f'panda_joint{i}.kv_scale' for i in range(1, 8)])
    lo, hi = np.array(p['hardware_low']), np.array(p['hardware_high'])
    s = panda.hardware_slices
    np.testing.assert_array_equal(hi[s['dof_armature']], [.2]*4 + [.08]*3)
    np.testing.assert_array_equal(hi[s['dof_frictionloss']], [.6]*4 + [.35]*3)
    np.testing.assert_array_equal(hi[s['dof_damping']], [.3]*4 + [.15]*3)
    np.testing.assert_array_equal(lo[s['link_mass_scale']], [.95]*7)
    np.testing.assert_array_equal(hi[s['link_inertia_scale']], [1.08]*7)
    np.testing.assert_array_equal(hi[s['link_com_offset']], [.003]*21)
    np.testing.assert_array_equal(lo[s['kp_scale']], hi[s['kp_scale']])
    # Payload envelope: COM ±15 mm XY, ±20 mm Z about +35 mm tool Z; 0–3 kg.
    off = panda.catalog_offset[panda.anchor_count:]
    assert np.abs(off[:, :2]).max() <= .015 and np.abs(off[:, 2]).max() <= .02 and np.abs(off).max() > .019
    assert panda.catalog_kg.max() <= 3 and json.dumps(p, allow_nan=False)
    # Binding does not touch scene identity.
    assert load_scene(PANDA)[1] == spec


@pytest.mark.parametrize('n', [1, 2, 7])
def test_widths(tmp_path, n):
    scene = tmp_path/'scene'
    prepare(chain_urdf(tmp_path/'chain.urdf', n), scene)
    bound = load_dr(scene, preset('general-fixed-arm-v1'))
    model, spec = load_scene(scene)
    assert bound.context_dim == 10 + 10*n and bound.hardware_dim == 10*n
    assert bound.provenance['mount']['overlaps_randomized_link']  # EE link is a moving link here
    assert len(bound.context_names) == bound.context_dim
    rows, hw = bound.sample(bound.make_rngs(3), count=64)
    assert rows.shape == (64, PAYLOAD_DIM) and hw.shape == (64, 10*n)
    theta = bound.theta(rows, hw)
    assert theta.shape == (64, 10 + 10*n) and torch.isfinite(theta).all()
    plant = Plant(model, spec, 0, dr=bound)
    plant.reset(np.zeros(n))
    for _ in range(3):
        plant.step(torch.full((1, n), .05))
    assert plant.theta.shape == (1, 10 + 10*n)


# ---------- step 2: native payload oracle ----------

def test_catalog_determinism_and_anchors(example, panda, tmp_path):
    again = load_dr(PANDA, preset('panda-tight-v1'))
    assert again.catalog_sha256 == panda.catalog_sha256 and torch.equal(again.catalog, panda.catalog)
    assert len(panda.catalog) == 2048 and panda.anchor_count == 7
    for i, kg in enumerate([0, .5, 1, 1.5, 2, 2.5, 3]):
        assert torch.equal(panda.catalog[i], panda.row_for_kg(kg))
        assert panda.catalog_kg[i] == kg and not panda.catalog_offset[i].any()
    assert not panda.catalog[0].any()  # exact zero bypass row; never an epsilon mass
    np.testing.assert_allclose(panda.catalog[1:7, 3].numpy(), .035)
    np.testing.assert_allclose(panda.catalog[:, 4].numpy(), .4*panda.catalog_kg*.04**2, rtol=1e-15)
    with pytest.raises(ValueError, match='Payload must be'):
        panda.row_for_kg(3.01)
    other = write(tmp_path, mutate(profile('panda-tight-v1'), ('seeds', 'catalog'), 1))
    with pytest.raises(ValueError, match='stale'):
        load_dr(PANDA, other)
    unpinned = load_dr(PANDA, write(tmp_path, mutate(json.loads(other.read_text()), ('payload', 'catalog_sha256'), None),
                                    'u.json'))
    assert unpinned.catalog_sha256 != panda.catalog_sha256
    assert torch.equal(unpinned.catalog[:7], panda.catalog[:7])


@needs_panda
def test_sampling_streams_and_distribution(panda, tmp_path):
    rows, hw = panda.sample(panda.make_rngs(11), count=20000)
    rows2, hw2 = panda.sample(panda.make_rngs(11), count=20000)
    assert torch.equal(rows, rows2) and torch.equal(hw, hw2)
    empty = (rows == 0).all(-1)
    assert .085 < empty.float().mean() < .115
    anchors = panda.catalog[1:7]
    assert not (rows[:, None] == anchors[None]).all(-1).any()  # non-anchor pool only
    nominal = (hw == panda.nominal_hardware).all(-1)
    assert .085 < nominal.float().mean() < .115
    assert ((empty & nominal).float().mean() - empty.float().mean()*nominal.float().mean()).abs() < .005
    lo, hi = torch.tensor(panda.hardware_low), torch.tensor(panda.hardware_high)
    assert ((hw >= lo) & (hw <= hi)).all()
    assert torch.equal(hw[:, panda.hardware_slices['kp_scale']], torch.ones(20000, 7))
    # Fixed per-call stream advancement regardless of the mixture coin.
    no_empty = load_dr(PANDA, write(tmp_path, mutate(profile('panda-tight-v1'), ('payload', 'empty_probability'), 0.)))
    a, b = panda.make_rngs(5), no_empty.make_rngs(5)
    for _ in range(50):
        panda.sample(a), no_empty.sample(b)
    assert a['payload'].bit_generator.state == b['payload'].bit_generator.state
    assert a['hardware'].bit_generator.state == b['hardware'].bit_generator.state
    # Batched and sequential sampling share one distribution law, and streams are independent.
    c = panda.make_rngs(5)
    panda.sample_payload(c['payload'], 100)
    torch.testing.assert_close(panda.sample_hardware(c['hardware']), panda.sample_hardware(panda.make_rngs(5)['hardware']))


def payload_fixture(xml, body, row):
    """Independent oracle: an explicit welded child body carrying the payload inertia."""
    edit = mj.MjSpec.from_file(str(xml))
    kg, com, inertia = float(row[0]), row[1:4].tolist(), unsym6(row[4:10]).numpy()
    if kg > 0:
        edit.body(body).add_body(name='payload_fixture', pos=com, ipos=[0, 0, 0], mass=kg,
                                 fullinertia=[inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]],
                                 explicitinertial=True)
    return edit


def hardware_fixture(edit, bound, model, hw, links):
    s = bound.hardware_slices
    hw = hw.numpy()
    for i, b in enumerate(links):
        e = edit.body(model.body(b).name)
        e.mass = model.body_mass[b]*hw[s['link_mass_scale']][i]
        e.ipos = model.body_ipos[b] + hw[s['link_com_offset']].reshape(-1, 3)[i]
        e.inertia = model.body_inertia[b]*hw[s['link_inertia_scale']][i]
        e.iquat = model.body_iquat[b]
        e.explicitinertial = True
    for i, name in enumerate(bound.provenance['joints']):
        j = edit.joint(name)
        j.damping[0] = hw[s['dof_damping']][i]
        j.frictionloss = hw[s['dof_frictionloss']][i]
        j.armature = hw[s['dof_armature']][i]
        a = edit.actuator(name + '_pd')
        a.gainprm[0] = model.actuator_gainprm[i, 0]*hw[s['kp_scale']][i]
        a.biasprm[1] = model.actuator_biasprm[i, 1]*hw[s['kp_scale']][i]
        a.biasprm[2] = model.actuator_biasprm[i, 2]*hw[s['kv_scale']][i]
    return edit


def dynamics(model, q, dq):
    data = mj.MjData(model)
    data.qpos[:], data.qvel[:] = q, dq
    mj.mj_forward(model, data)
    full = np.zeros((model.nv, model.nv))
    mj.mj_fullM(model, data, full)
    return data.qfrc_bias.copy(), full, data.qfrc_passive.copy(), data.site_xpos.copy()


def poses(spec, count, seed=0):
    rng = np.random.default_rng(seed)
    lim = np.array(spec['limits'])
    return [np.array(spec['home_q'])] + [rng.uniform(lim[:, 0], lim[:, 1]) for _ in range(count-1)]


def apply_private(bound, model, row, hw):
    private = copy.deepcopy(model)
    bound.apply(private, mj.MjData(private), row, hw)
    return private


@needs_panda
@pytest.mark.parametrize('case', ['anchor3', 'eccentric', 'hardware_high', 'joint_sample'])
def test_panda_native_oracle(panda, case):
    model, spec = load_scene(PANDA)
    rng = panda.make_rngs(17)
    rows, hws = panda.sample(rng, count=64)
    heavy = int(torch.argmax(rows[:, 0]*(rows[:, 1:4] - torch.tensor([0, 0, .035])).norm(dim=-1)))
    row, hw = dict(anchor3=(panda.row_for_kg(3), panda.nominal_hardware),
                   eccentric=(rows[heavy], panda.nominal_hardware),
                   hardware_high=(panda.row_for_kg(0), corner(panda, 'high')),
                   joint_sample=(panda.row_for_kg(3), hws[3]))[case]
    private = apply_private(panda, model, row, hw)
    oracle = hardware_fixture(payload_fixture(PANDA/'scene.xml', 'panda_link8', row), panda, model, hw,
                              panda.links).compile()
    for q in poses(spec, 5):
        for dq in (np.zeros(7), np.linspace(-.5, .5, 7)):
            got, want = dynamics(private, q, dq), dynamics(oracle, q, dq)
            for g, w in zip(got[:3], want[:3]):
                np.testing.assert_allclose(g, w, rtol=1e-9, atol=1e-11)
            np.testing.assert_array_equal(got[3], dynamics(model, q, dq)[3])  # TCP/FK untouched
    # Merged single body equals an independently compiled explicit inertial on panda_link8.
    mount = panda.mount_body
    edit = hardware_fixture(mj.MjSpec.from_file(str(PANDA/'scene.xml')), panda, model, hw, panda.links)
    tensor = (quat_to_mat(torch.tensor(private.body_iquat[mount])) @ torch.diag(torch.tensor(private.body_inertia[mount]))
              @ quat_to_mat(torch.tensor(private.body_iquat[mount])).T).numpy()
    if row[0] > 0:
        b = edit.body('panda_link8')
        b.mass, b.ipos, b.inertia = float(row[0]), row[1:4].tolist(), [0, 0, 0]
        b.fullinertia = [tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]
        b.explicitinertial = True
        np.testing.assert_allclose(tensor, unsym6(row[4:10]).numpy(), rtol=1e-12, atol=1e-18)  # M=0 base: payload only
        assert private.body_mass[mount] == row[0]
        np.testing.assert_array_equal(private.body_ipos[mount], row[1:4].numpy())
    explicit = edit.compile()
    for key in ('body_mass', 'body_ipos', 'body_subtreemass', 'body_invweight0', 'dof_invweight0', 'dof_M0',
                'actuator_acc0', 'dof_damping', 'dof_frictionloss', 'dof_armature'):
        np.testing.assert_allclose(getattr(private, key), getattr(explicit, key), rtol=1e-9, atol=1e-12, err_msg=key)
    np.testing.assert_allclose(private.stat.meaninertia, explicit.stat.meaninertia, rtol=1e-9)
    # Unchanged geometry and the caller's pristine model.
    for key in ('body_pos', 'body_quat', 'geom_size', 'site_pos', 'jnt_range', 'actuator_forcerange', 'jnt_actfrcrange'):
        np.testing.assert_array_equal(getattr(private, key), getattr(model, key))
    panda.check_model(model)
    if case == 'anchor3':
        data = mj.MjData(private)
        data.qpos[:] = spec['home_q']
        mj.mj_forward(private, data)
        ratio = np.abs(data.qfrc_bias)/np.array(spec['effort'])
        assert .3 < ratio.max() < .45  # matches the read-only 3 kg HOME probe (0.370)


def test_overlapping_mount_merges_after_link_perturbation(tmp_path):
    """EE link is also randomized: perturb its base inertial, then merge the payload once."""
    scene = tmp_path/'scene'
    prepare(chain_urdf(tmp_path/'chain.urdf', 3), scene)
    bound = load_dr(scene, preset('general-fixed-arm-v1'))
    model, spec = load_scene(scene)
    assert bound.mount_body == bound.links[-1]
    row = bound.catalog[100]
    hw = corner(bound, 'high')
    private = apply_private(bound, model, row, hw)
    oracle = hardware_fixture(payload_fixture(scene/'scene.xml', model.body(bound.mount_body).name, row), bound,
                              model, hw, bound.links).compile()
    for q in poses(spec, 4):
        got, want = dynamics(private, q, np.full(3, .3)), dynamics(oracle, q, np.full(3, .3))
        for g, w in zip(got[:3], want[:3]):
            np.testing.assert_allclose(g, w, rtol=1e-9, atol=1e-12)
    # Gains are randomized in the generic profile and written consistently.
    np.testing.assert_array_equal(private.actuator_biasprm[:, 1], -private.actuator_gainprm[:, 0])
    assert not np.array_equal(private.actuator_gainprm[:, 0], model.actuator_gainprm[:, 0])


@needs_panda
def test_nominal_exact_and_roundtrip(panda):
    model, spec = load_scene(PANDA)
    pristine = bound_fields(model)
    private = copy.deepcopy(model)
    scratch = mj.MjData(private)
    panda.apply(private, scratch, panda.row_for_kg(0), panda.nominal_hardware)
    nominal = bound_fields(private)
    for key in MUTABLE_FIELDS + DERIVED_FIELDS:
        np.testing.assert_array_equal(nominal[key], pristine[key], err_msg=key)
    panda.apply(private, scratch, panda.catalog[1234], corner(panda, 'high'))
    loaded = bound_fields(private)
    assert not np.array_equal(loaded['body_subtreemass'], pristine['body_subtreemass'])
    panda.apply(private, scratch, panda.catalog[0], panda.nominal_hardware)  # nonzero -> nominal: no accumulation
    for key, value in bound_fields(private).items():
        np.testing.assert_array_equal(value, pristine[key], err_msg=key)
    # Compose is per-row: batched result equals singleton results exactly.
    rows, hw = panda.sample(panda.make_rngs(4), count=32)
    batched = panda.compose(rows, hw)
    for i in (0, 7, 31):
        single = panda.compose(rows[i:i+1], hw[i:i+1])
        for key in MUTABLE_FIELDS:
            assert torch.equal(single[key][0], batched[key][i]), key
    # Applied fields read back exactly what was composed; theta normalization is invertible.
    panda.apply(private, scratch, rows[5], hw[5])
    for key in MUTABLE_FIELDS:
        np.testing.assert_array_equal(getattr(private, key), batched[key][5].numpy(), err_msg=key)
    raw = panda.raw_theta(rows, hw)
    torch.testing.assert_close(panda.theta(rows, hw)*panda.context_scale + panda.context_center, raw, rtol=0, atol=1e-15)
    inactive = sorted(set(range(80)) - set(panda.active_indices.tolist()))
    assert torch.equal(panda.theta(rows, hw)[:, inactive], torch.zeros(32, len(inactive), dtype=torch.float64))
    th = panda.theta(panda.catalog, panda.nominal_hardware.expand(2048, -1))[:, :10]
    assert th.abs().max() <= 1 + 1e-12
    hw_theta = panda.theta(rows, hw)[:, 10:]
    assert hw_theta.abs().max() <= 1 + 1e-12
    q = mat_to_quat(quat_to_mat(torch.tensor(private.body_iquat)))
    torch.testing.assert_close(quat_to_mat(q), quat_to_mat(torch.tensor(private.body_iquat)))


def bound_fields(model):
    out = {k: np.array(getattr(model, k)) for k in MUTABLE_FIELDS + DERIVED_FIELDS if '.' not in k}
    out['stat.meaninertia'] = np.array(model.stat.meaninertia)
    return out


# ---------- Plant integration ----------

def test_plant_default_path_unchanged(example):
    model, spec = load_scene(example)
    bound = load_dr(example, preset('general-fixed-arm-v1'))
    plain, dr = Plant(model, spec, 9), Plant(model, spec, 9, dr=bound)
    assert plain.model is model and dr.model is not model
    with pytest.raises(ValueError, match='DR-enabled'):
        plain.reset(np.zeros(6), payload_row=bound.row_for_kg(1))
    with pytest.raises(RuntimeError, match='DR-enabled'):
        plain.theta
    with pytest.raises(RuntimeError, match='DR-enabled'):
        plain.switch_payload(bound.row_for_kg(1))
    # Zero payload + nominal hardware: bitwise identical rollout and the same sensor-noise stream.
    plain.reset(np.zeros(6), delay=4, noisy=True)
    dr.reset(np.zeros(6), delay=4, noisy=True, payload_row=bound.row_for_kg(0), hardware=bound.nominal_hardware)
    for t in range(6):
        u = torch.full((1, 6), .02*t)
        assert torch.equal(plain.step(u), dr.step(u))
    assert torch.equal(plain.history, dr.history)
    bound.check_model(model)  # caller's model never mutated


@needs_panda
def test_plant_streams_and_fixed_rows(panda):
    model, spec = load_scene(PANDA)
    a, b = Plant(model, spec, 3, dr=panda), Plant(model, spec, 3, dr=panda)
    home = np.array(spec['home_q'])
    a.reset(home)
    b.reset(home, payload_row=panda.row_for_kg(2))
    assert torch.equal(a.hardware, b.hardware)  # payload override does not touch the hardware stream
    assert torch.equal(b.payload_row, panda.row_for_kg(2))
    assert a.model.body_mass[panda.mount_body] == a.payload_row[0]
    a.reset(home)
    b.reset(home)  # b's payload stream was not advanced by the fixed row
    c = panda.make_rngs(3)
    rows = [panda.sample_payload(c['payload']) for _ in range(2)]
    assert torch.equal(a.payload_row, rows[1]) and torch.equal(b.payload_row, rows[0])
    torch.testing.assert_close(a.theta, panda.theta(a.payload_row[None], a.hardware[None]).float())
    assert a.theta.dtype == torch.float32 and a.theta.shape == (1, 80)


@needs_panda
def test_panda_extreme_rollout_witnesses_friction(panda):
    model, spec = load_scene(PANDA)
    plant = Plant(model, spec, 0, dr=panda)
    eccentric = panda.catalog[int(torch.argmax(panda.catalog[:, 0]*panda.catalog[:, 1:3].norm(dim=-1)))]
    plant.reset(spec['home_q'], payload_row=eccentric, hardware=corner(panda, 'high'))
    hold = torch.tensor(spec['home_q'], dtype=torch.float32)[None]
    for _ in range(50):
        plant.step(hold)
    data = plant.data
    assert np.all(np.isfinite(data.qpos)) and np.abs(data.qvel).max() < 1
    assert np.any(data.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_DOF)
    assert (data.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_DOF).sum() == 7  # one per DOF, all active
    assert np.abs(data.qfrc_constraint).max() > 0
    assert data.warning[mj.mjtWarning.mjWARN_CNSTRFULL].number == 0
    assert data.warning[mj.mjtWarning.mjWARN_BADQACC].number == 0
    # Joint torque stays within caps (provisional native-screen witness, not a qualification).
    effort = np.array(spec['effort'])
    assert np.all(np.abs(data.actuator_force) <= effort + 1e-9)


@needs_panda
def test_payload_jump_preserves_state_and_history(panda):
    model, spec = load_scene(PANDA)
    home = np.array(spec['home_q'])
    hold = torch.tensor(home, dtype=torch.float32)[None] + .01
    jump, steady, ref = (Plant(model, spec, 1, dr=panda) for _ in range(3))
    hw = panda.sample_hardware(panda.make_rngs(1)['hardware'])
    for p in (jump, steady):
        p.reset(home, delay=6, obs_delay=1, noisy=True, payload_row=panda.row_for_kg(0), hardware=hw)
    ref.reset(home, delay=6, obs_delay=1, noisy=True, payload_row=panda.row_for_kg(3), hardware=hw)
    for _ in range(20):
        assert torch.equal(jump.step(hold), steady.step(hold))
    before = dict(q=jump.data.qpos.copy(), dq=jump.data.qvel.copy(), t=jump.data.time, ctrl=jump.data.ctrl.copy(),
                  history=jump.history.clone(), commands=[c.clone() for c in jump.commands],
                  states=[s.clone() for s in jump.states], bias=jump.bias.clone(), rng=jump.rng.get_state())
    jump.switch_payload(panda.row_for_kg(3))  # attach
    assert np.array_equal(jump.data.qpos, before['q']) and np.array_equal(jump.data.qvel, before['dq'])
    assert jump.data.time == before['t'] and np.array_equal(jump.data.ctrl, before['ctrl'])
    assert torch.equal(jump.history, before['history']) and torch.equal(jump.bias, before['bias'])
    assert all(torch.equal(a, b) for a, b in zip(jump.commands, before['commands']))
    assert all(torch.equal(a, b) for a, b in zip(jump.states, before['states']))
    assert torch.equal(jump.rng.get_state(), before['rng'])
    for key, value in bound_fields(ref.model).items():  # same model as a fresh 3 kg reset
        np.testing.assert_array_equal(value, bound_fields(jump.model)[key], err_msg=key)
    assert torch.equal(jump.theta, ref.theta) and not torch.equal(jump.theta, steady.theta)
    x_jump, x_steady = jump.step(hold), steady.step(hold)
    assert not torch.equal(x_jump, x_steady)  # next interval integrates under the new payload
    # An inertia swap, not an impulse: q stays continuous (sub-mrad after one 20 ms tick).
    assert (x_jump - x_steady)[:, :7].abs().max() < 2e-3
    jump.switch_payload(panda.row_for_kg(0))  # detach restores the exact nominal-payload model
    for key, value in bound_fields(steady.model).items():
        np.testing.assert_array_equal(value, bound_fields(jump.model)[key], err_msg=key)
    with pytest.raises(ValueError, match='Invalid payload row'):
        jump.switch_payload(torch.full((10,), float('nan')))
