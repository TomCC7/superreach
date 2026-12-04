"""Validate treatment admission before any output is created."""
import sys

import pytest

from superreach.urdf.__main__ import main


@pytest.mark.parametrize(('args', 'error'), [
    (['train', '--scene', 'unused', '--sysid-weight', '.01'], 'requires --dr-profile'),
    (['train', '--scene', 'unused', '--sysid-weight', 'nan'], 'finite and nonnegative'),
    (['eval', '--scene', 'unused', '--dataset', 'unused', '--checkpoint', 'unused',
      '--payload-kg', '3'], 'Payload options require --dr-profile'),
    (['eval', '--scene', 'unused', '--dataset', 'unused', '--checkpoint', 'unused',
      '--payload-switch-kg', '3'], 'must be supplied together'),
])
def test_reject_dr_cli_without_outputs(tmp_path, monkeypatch, capsys, args, error):
    out = tmp_path/'output'
    monkeypatch.setattr(sys, 'argv', ['superreach-urdf', *args, '--output', str(out)])
    with pytest.raises(SystemExit, match='2'):
        main()
    assert error in capsys.readouterr().err
    assert not out.exists()
