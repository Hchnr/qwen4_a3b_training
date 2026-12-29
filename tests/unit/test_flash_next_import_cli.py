"""Production conversion CLI stays closed before allocating or writing."""

from pathlib import Path
import subprocess
import sys


def test_cli_blocks_before_allocating_or_creating_output(tmp_path):
    tool = Path(__file__).resolve().parents[2] / 'tools/flash_next_import.py'
    output = tmp_path / 'must-not-exist'
    result = subprocess.run([sys.executable, str(tool), '--run-config', str(tmp_path / 'no-config'),
                             '--output', str(output)], capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert 'conversion is disabled' in result.stderr and '1658-key HF round-trip' in result.stderr
    assert not output.exists()
