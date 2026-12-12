"""Compile a local URDF into a portable, hash-bound MuJoCo scene."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def numbers(value, n, label, minimum=None):
    x = np.atleast_1d(np.array(value, dtype=float))
    if x.shape == (1,) and label != 'home q':
        x = np.repeat(x, n)
    if x.shape != (n,) or not np.isfinite(x).all() or (minimum is not None and np.any(x < minimum)):
        raise ValueError(f'Invalid {label}: expected {n} finite values')
    return x


def substep_count(ctrl_dt, sim_dt):
    if not all(np.isfinite(x) and x > 0 for x in (ctrl_dt, sim_dt)):
        raise ValueError('Timesteps must be finite and positive')
    ratio = ctrl_dt / sim_dt
    if not 1 <= ratio <= 1000 or not np.isclose(ratio, round(ratio), atol=1e-9, rtol=0):
        raise ValueError('Control dt must be an integer multiple of sim dt (1–1000 substeps)')
    return round(ratio)


def prepare(urdf, output, ee=None, kp=50., kd=4., ctrl_dt=.02, sim_dt=.002, home=None,
            package_root=None, drop_visual_meshes=False, *, exclude_contact=()):
    from ..geometry import TCP

    nstep = substep_count(ctrl_dt, sim_dt)
    robot = ET.parse(urdf).getroot()
    if robot.tag != 'robot':
        raise ValueError('Expected an expanded URDF <robot>')
    joints = robot.findall('joint')
    moving = {j.attrib['name']: j for j in joints if j.get('type') != 'fixed'}
    if not moving or any(j.get('type') != 'revolute' or j.find('mimic') is not None for j in moving.values()):
        raise ValueError('Only independent bounded revolute joints and fixed joints are supported')
    try:
        parents = {joint.attrib['link'] for joint in robot.findall('joint/parent')}
    except KeyError as exc:
        raise ValueError('Every joint parent must reference a link') from exc
    leaves = [link.attrib['name'] for link in robot.findall('link') if link.attrib['name'] not in parents]
    if ee is None:
        if len(leaves) != 1:
            raise ValueError('Choose --end-effector-link for a URDF with multiple leaf links')
        ee = leaves[0]
    if not any(link.get('name') == ee for link in robot.findall('link')):
        raise ValueError(f'Unknown end-effector link: {ee}')

    # Resolve local mesh URIs before native import, preserving scale/material assignments.
    if drop_visual_meshes:
        for link in robot.findall('link'):
            for visual in link.findall('visual'):
                if visual.find('geometry/mesh') is not None:
                    link.remove(visual)
    assets = {}
    for mesh in robot.iter('mesh'):
        name = mesh.attrib['filename']
        if name.startswith('package://'):
            if package_root is None:
                raise ValueError('package:// meshes require --package-root (parent of package directories)')
            path = (package_root / name.removeprefix('package://')).resolve()
            if not path.is_relative_to(package_root.resolve()):
                raise ValueError('Mesh is outside --package-root')
        elif '://' in name:
            raise ValueError(f'Unsupported mesh URI: {name}')
        else:
            path = urdf.parent / name
        if path.suffix.lower() not in {'.stl', '.obj', '.msh'}:
            raise ValueError(f'Unsupported MuJoCo mesh format: {path.suffix}; convert it or use --drop-visual-meshes for visuals')
        blob = path.read_bytes()
        key = hashlib.sha256(blob).hexdigest() + path.suffix.lower()
        assets[key] = blob
        mesh.set('filename', key)
    # Ignore source MuJoCo compiler extensions; set explicit import conventions.
    for extension in robot.findall('mujoco'):
        robot.remove(extension)
    ET.SubElement(ET.SubElement(robot, 'mujoco'), 'compiler', fusestatic='false', discardvisual='false')
    native = mj.MjSpec.from_string(ET.tostring(robot, encoding='unicode'), assets=assets)
    imported = native.compile()
    scene = ET.fromstring(native.to_xml())
    if exclude_contact:
        body_names = {b.get('name') for b in scene.iter('body')}
        pairs = set()
        contact = ET.SubElement(scene, 'contact')
        for a, b in exclude_contact:
            pair = tuple(sorted((a, b)))
            if not a or not b or a == b or a not in body_names or b not in body_names or pair in pairs:
                raise ValueError(f'Invalid or duplicate contact exclusion: {a}, {b}')
            pairs.add(pair)
            ET.SubElement(contact, 'exclude', body1=a, body2=b)
    compiler = scene.find('compiler')
    if compiler is None:
        compiler = ET.SubElement(scene, 'compiler')
    compiler.set('angle', 'radian')
    option = scene.find('option')
    if option is None:
        option = ET.SubElement(scene, 'option')
    option.set('timestep', str(sim_dt))
    option.set('integrator', 'implicitfast')
    bodies = [b for b in scene.iter('body') if b.get('name') == ee]
    if len(bodies) != 1:
        raise ValueError(f'End-effector link did not compile to one body: {ee}')
    ET.SubElement(bodies[0], 'site', name='arm_tcp_site', size='.008', rgba='1 .2 .1 1')
    names = [imported.joint(i).name for i in range(imported.njnt)]
    n = len(names)
    if set(names) != set(moving) or n != len(moving):
        raise ValueError('Compiled joints do not match URDF joints')
    kp, kd = numbers(kp, n, 'kp', 0), numbers(kd, n, 'kd', 0)
    if (kp == 0).any():
        raise ValueError('kp must be positive')
    act = ET.SubElement(scene, 'actuator')
    limits, efforts, velocities = [], [], []
    for name, p, d in zip(names, kp, kd, strict=True):
        limit = moving[name].find('limit')
        try:
            if limit is None:
                raise ValueError('missing limit element')
            lo, hi, force, vel = (float(limit.attrib[k]) for k in ('lower', 'upper', 'effort', 'velocity'))
        except (AttributeError, KeyError, ValueError) as exc:
            raise ValueError(f'{name}: expected lower/upper/effort/velocity limits') from exc
        if not np.isfinite([lo, hi, force, vel]).all() or lo >= hi or force <= 0 or vel <= 0:
            raise ValueError(f'{name}: invalid limits')
        limits.append([lo, hi]); efforts.append(force); velocities.append(vel)
        ET.SubElement(act, 'position', name=name+'_pd', joint=name, kp=str(p), kv=str(d),
                      ctrllimited='false', forcelimited='true', forcerange=f'{-force} {force}')
    limits = np.array(limits)
    q = np.clip(np.zeros(n), *limits.T) if home is None else numbers(home, n, 'home q')
    if not ((q >= limits[:, 0]) & (q <= limits[:, 1])).all():
        raise ValueError('Home configuration violates joint limits')
    xml = ET.tostring(scene, encoding='unicode')
    model = mj.MjModel.from_xml_string(xml, assets=assets)
    TCP(model, n_joints=n)  # validates that the TCP chain covers every controlled joint
    if not model.jnt_limited.all() or not np.allclose(model.jnt_range, limits, rtol=1e-5, atol=1e-7):
        raise ValueError('Compiled joint limits differ from URDF')
    if not np.any(model.geom_contype | model.geom_conaffinity):
        raise ValueError('URDF has no enabled collision geometry')
    data = mj.MjData(model)
    if not configuration(model, data, q):
        raise ValueError('Home configuration has a penetrating contact; choose --home-q')
    output.mkdir(parents=True, exist_ok=False)
    (output/'scene.xml').write_text(xml+'\n')
    for name, blob in assets.items():
        (output/name).write_bytes(blob)
    spec = dict(schema=1, urdf_sha256=sha(urdf), mujoco=mj.__version__, end_effector_link=ee,
                drop_visual_meshes=drop_visual_meshes, joint_names=names, limits=limits.tolist(), effort=efforts, velocity=velocities,
                kp=kp.tolist(), kd=kd.tolist(), home_q=q.tolist(), ctrl_dt=ctrl_dt, sim_dt=sim_dt,
                substeps=nstep, files={name: sha(output/name) for name in ['scene.xml', *assets]})
    save_json(output/'robot_spec.json', spec)
    return spec


def load_scene(path):
    spec = json.loads((path/'robot_spec.json').read_text())
    if spec['schema'] != 1 or 'scene.xml' not in spec['files']:
        raise ValueError('Unknown robot spec schema')
    for name, expected in spec['files'].items():
        if Path(name).name != name or sha(path/name) != expected:
            raise ValueError(f'Scene asset mismatch: {name}')
    model = mj.MjModel.from_xml_path(str((path/'scene.xml').resolve()))
    n = len(spec['joint_names'])
    if (model.nq, model.nv, model.nu) != (n, n, n) or [model.joint(i).name for i in range(n)] != spec['joint_names']:
        raise ValueError('Unexpected joint/actuator order')
    if (spec['substeps'] != substep_count(spec['ctrl_dt'], spec['sim_dt'])
            or not np.isclose(model.opt.timestep, spec['sim_dt'])
            or not np.array_equal(model.actuator_trnid[:, 0], np.arange(n))
            or model.actuator_ctrllimited.any()):
        raise ValueError('Scene timing or actuator contract mismatch')
    return model, spec


def layout(model, spec):
    """Validated name-based joint->DOF/body/actuator lookup for physical randomization.

    Requires one hinge DOF and one distinct moving body per controlled joint, and unit-gear
    joint position actuators (fixed gain, affine bias with bias_q == -Kp, bias_dq <= 0).
    """
    names = spec['joint_names']
    n = len(names)
    joints = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name) for name in names]
    if any(j < 0 for j in joints) or model.njnt != n or model.nu != n:
        raise ValueError('Scene joints/actuators do not match robot spec')
    if any(model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE for j in joints):
        raise ValueError('Physical randomization supports hinge joints only')
    dofs = [int(model.jnt_dofadr[j]) for j in joints]
    bodies = [int(model.jnt_bodyid[j]) for j in joints]
    if dofs != list(range(n)) or len(set(bodies)) != n or any(model.body_jntnum[b] != 1 for b in bodies):
        raise ValueError('Expected one hinge DOF on one distinct moving body per joint')
    actuators = []
    for name, j in zip(names, joints, strict=True):
        hits = [a for a in range(model.nu) if model.actuator_trnid[a, 0] == j]
        if len(hits) != 1:
            raise ValueError(f'{name}: expected exactly one actuator')
        a = hits[0]
        gear = model.actuator_gear[a]
        if (model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT or gear[0] != 1 or np.any(gear[1:] != 0)
                or model.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE
                or model.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[a] != mj.mjtBias.mjBIAS_AFFINE):
            raise ValueError(f'{name}: expected a unit-gear joint position actuator')
        kp, bias = model.actuator_gainprm[a, 0], model.actuator_biasprm[a]
        if not kp > 0 or bias[0] != 0 or bias[1] != -kp or bias[2] > 0 or np.any(model.actuator_gainprm[a, 1:] != 0):
            raise ValueError(f'{name}: actuator is not a position servo (bias_q == -Kp, bias_dq <= 0)')
        actuators.append(a)
    if actuators != list(range(n)):
        raise ValueError('Actuators must be ordered like joints')
    return dict(n=n, joints=joints, dofs=dofs, bodies=bodies, actuators=actuators,
                body_names=[model.body(b).name for b in bodies])


def mount_frame(model, site, last_body):
    """Body and local site transform of a payload mount, required to move with the last joint."""
    s = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, site)
    if s < 0:
        raise ValueError(f'Unknown payload mount site: {site}')
    body = b = int(model.site_bodyid[s])
    while b != last_body and b != 0:
        b = int(model.body_parentid[b])
    if b != last_body:
        raise ValueError(f'Payload mount site {site} does not move with the last controlled joint')
    rot = np.zeros(9)
    mj.mju_quat2Mat(rot, model.site_quat[s])
    return dict(site=s, body=body, pos=model.site_pos[s].copy(), quat=model.site_quat[s].copy(), rot=rot.reshape(3, 3))


def configuration(model, data, q):
    data.qpos[:] = q
    data.qvel[:] = 0
    mj.mj_forward(model, data)
    return not any(c.dist < 0 for c in data.contact)
