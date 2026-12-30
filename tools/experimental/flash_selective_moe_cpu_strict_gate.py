"""Reproduce the *failing*, bitwise-exact synthetic CPU A/B gate.

Exit nonzero on any mismatch. This is not real-model or GPU validation.
"""
from pathlib import Path
import runpy
import sys


if len(sys.argv) != 2 or sys.argv[1] not in ('one', 'four'):
    raise SystemExit('usage: flash_selective_moe_cpu_strict_gate.py one|four')
fixture = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                             'tests/unit/test_flash_next_selective_moe_experiment.py'))
indices = (0,) if sys.argv[1] == 'one' else (0, 2, 3, 4)
fixture['check_two_updates'](indices)
print('strict CPU toy gate passed')
