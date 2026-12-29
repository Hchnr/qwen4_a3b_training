import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

p=Path(__file__).resolve().parents[1]/'experimental/flash_next_nsys_guard_tiny_driver.py'
spec=importlib.util.spec_from_file_location('flash_tiny_driver',p)
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)


def test_memory_headroom_rejects_before_gpu_query(monkeypatch):
    class File:
        def __init__(self,path): self.path=path
        def read_text(self): return '100' if self.path.endswith('memory.current') else '200'
    monkeypatch.setattr(driver,'Path',File)
    monkeypatch.setattr(driver,'check_gpu_idle',lambda: pytest.fail('GPU must not be queried'))
    with pytest.raises(RuntimeError,match='headroom'):
        driver.check_resources()


def test_gpu_check_rejects_active_target_even_when_used_memory_is_low(monkeypatch):
    def run(args,**kwargs):
        if '--query-gpu=index,uuid,memory.used,utilization.gpu' in args:
            return SimpleNamespace(stdout='0, GPU-zero, 3, 0\n1, GPU-one, 3, 0\n')
        return SimpleNamespace(stdout='GPU-one, 123\n')
    monkeypatch.setattr(driver.subprocess,'run',run)
    with pytest.raises(RuntimeError,match='compute application'):
        driver.check_gpu_idle()


def test_step_reader_ignores_partial_log_line(tmp_path):
    log=tmp_path/'train.log';log.write_text('iteration 1/3 | done\niteration 2/3 | partial')
    assert driver.read_completed_step(log)==1
    log.write_text(log.read_text()+'\n')
    assert driver.read_completed_step(log)==2
