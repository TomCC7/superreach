"""CPU-only coverage of the optional planner and the existing bank contract."""
import builtins
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from superreach.urdf import __main__ as cli
from superreach.urdf.curobo_data import planner_urdf, resample, successful_plans
from superreach.urdf.data import SUITES, load_bank, write_bank
from superreach.urdf.scene import load_scene, prepare, sha


URDF = Path(__file__).resolve().parents[1] / 'examples/simple_6dof_arm.urdf'


def test_cli_backend_flags(tmp_path, monkeypatch):
    p = cli.parser()
    common = ['--output', str(tmp_path/'out')]
    scene = ['--scene', str(tmp_path/'scene')]
    assert p.parse_args(['generate-data', *common, *scene]).data_backend == 'cpu'
    args = p.parse_args(['run-e2e', *common, '--urdf', str(URDF), '--data-backend', 'curobo',
                         '--device', 'cpu', '--batch-size', '12'])
    assert (args.data_backend, args.device, args.batch_size) == ('curobo', 'cpu', 12)

    from superreach.urdf import curobo_data
    sentinel = dict(counts=dict.fromkeys(SUITES, 4))

    def backend(scene, output, urdf, package_root, count, ticks, radius, seed, batch, max_batches):
        assert (urdf, count, ticks, radius, batch, max_batches) == (URDF, 4, 301, None, 16, 5)
        return sentinel

    monkeypatch.setattr(curobo_data, 'generate_curobo', backend)
    monkeypatch.setattr(sys, 'argv', ['superreach.urdf', 'generate-data', *common, *scene,
                                     '--backend', 'curobo', '--urdf', str(URDF),
                                     '--batch-size', '16', '--max-batches', '5'])
    assert cli.main() == 0


def test_cpu_independent_and_missing_curobo_diagnostic(tmp_path, monkeypatch, capsys):
    scene = tmp_path/'scene'
    spec = prepare(URDF, scene)
    original_import = builtins.__import__
    attempts = []

    def without_curobo(name, *args, **kwargs):
        if name.split('.')[0] == 'curobo':
            attempts.append(name)
            raise ModuleNotFoundError('test: cuRobo not installed')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_curobo)
    command = ['superreach.urdf', 'generate-data', '--scene', str(scene), '--output']
    monkeypatch.setattr(sys, 'argv', [*command, str(tmp_path/'cpu')])
    assert cli.main() == 0
    assert attempts == []
    rows, meta = load_bank(tmp_path/'cpu', spec)
    assert len(rows) == 12 and meta['ticks'] == 64 and meta['radius_rad'] == .22
    monkeypatch.setattr(sys, 'argv', [*command, str(tmp_path/'gpu'), '--backend', 'curobo', '--urdf', str(URDF)])
    with pytest.raises(SystemExit, match='2'):
        cli.main()
    assert attempts and 'cuRobo V2-Fast is unavailable' in capsys.readouterr().err
    assert not (tmp_path/'gpu').exists()


def test_timed_batch_roundtrip(tmp_path):
    scene = tmp_path/'scene'
    spec = prepare(URDF, scene)
    n = len(spec['joint_names'])
    names = spec['joint_names']
    # Singleton native seed axis, reversed joint order and poisoned padding/failed row.
    q = torch.full((2, 1, 5, n), float('nan'))
    q[1, 0, :3] = torch.stack([torch.arange(n) * t for t in (0., .03, .06)]).flip(-1)
    dq = torch.full_like(q, float('nan'))
    dq[1, 0, :3] = torch.arange(n).flip(-1)
    result = SimpleNamespace(success=torch.tensor([[False], [True]]),
                             interpolated_last_tstep=torch.tensor([[-1], [3]]),
                             interpolated_trajectory=SimpleNamespace(joint_names=names[::-1], position=q,
                                 velocity=dq, dt=torch.tensor([float('nan'), .03], dtype=torch.float64)))
    [(i, valid_q, valid_dq, dt)] = successful_plans(result, 2, names)
    assert i == 1 and valid_q.shape == (3, n) and dt == .03
    qr, dr = resample(valid_q, valid_dq, dt, 8, spec['ctrl_dt'])
    assert resample(valid_q, valid_dq, dt, 2, spec['ctrl_dt']) is None
    np.testing.assert_allclose(qr[1], np.arange(n) * .02, atol=1e-7)
    np.testing.assert_allclose(qr[-1], np.arange(n) * .06, atol=1e-7)
    np.testing.assert_array_equal(dr[1], np.arange(n))
    assert not dr[4:].any()

    from superreach.urdf.curobo_data import Native
    model, _ = load_scene(scene)
    native = Native(model, spec)
    pose, reason, frames, _ = native.path(qr, dr * .1)
    assert reason is None and frames == 8
    held = np.broadcast_to(qr[:1], qr.shape)
    stepped = qr[[0, 0, 0, 0, -1, -1, -1, -1]]
    rows = [(suite, joints, vel, native.path(joints, vel)[0].astype(np.float32)) for suite, joints, vel in
            zip(SUITES, (held, stepped, qr), (np.zeros_like(dr), np.zeros_like(dr), dr*.1), strict=True)]
    out = tmp_path/'data'
    write_bank(out, spec, rows, 8, .36, 11, 0)
    loaded, report = load_bank(out, spec)
    assert report['counts'] == dict.fromkeys(SUITES, 1)
    for actual, expect in zip(loaded, rows, strict=True):
        assert actual[0] == expect[0]
        for a, b in zip(actual[1:], expect[1:], strict=True):
            np.testing.assert_array_equal(a, b)


def test_planner_urdf_requires_matching_source(tmp_path):
    spec = prepare(URDF, tmp_path/'scene')
    different = tmp_path/'different.urdf'
    different.write_bytes(URDF.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='URDF does not match'):
        planner_urdf(different, None, spec, tmp_path)
    normalized, coverage = planner_urdf(URDF, None, spec, tmp_path)
    assert normalized.exists() and coverage


def test_planner_urdf_uses_only_verified_collision_assets(tmp_path):
    package = tmp_path/'arm'
    package.mkdir()
    mesh = package/'collision.stl'
    mesh.write_bytes(b'fixture: only bytes are consumed by the normalizer')
    source = tmp_path/'arm.urdf'
    source.write_text('''<robot name="arm"><link name="base">
      <visual><geometry><mesh filename="unused.dae"/></geometry></visual>
      <collision><origin xyz="0 0 .1"/><geometry>
        <mesh filename="package://arm/collision.stl" scale="1 2 3"/>
      </geometry></collision></link></robot>''')
    spec = {'urdf_sha256': sha(source), 'files': {sha(mesh) + '.stl': sha(mesh)}}
    normalized, coverage = planner_urdf(source, tmp_path, spec, tmp_path)
    assert coverage == {'base'}
    link = ET.parse(normalized).getroot().find('link')
    for tag in ['visual', 'collision']:
        geom = link.find(tag)
        assert geom.find('origin').get('xyz') == '0 0 .1'
        assert geom.find('geometry/mesh').attrib == {'filename': str(mesh), 'scale': '1 2 3'}
    mesh.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Collision mesh differs'):
        planner_urdf(source, tmp_path, spec, tmp_path)
