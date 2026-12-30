"""Run the unchanged bitwise CPU checkpoint gate; currently exits nonzero."""
from pathlib import Path
import runpy

fixture = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                             'tests/unit/test_flash_next_qsa_shared_teacher.py'))
fixture['strict_checkpoint_gate']()
print('strict checkpoint CPU gate passed')
