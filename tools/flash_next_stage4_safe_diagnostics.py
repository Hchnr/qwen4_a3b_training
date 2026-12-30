"""Allowlisted diagnostic phases and exception frames, never exception text."""
import json
import os
from pathlib import Path
import re
import sys

PHASES=frozenset(('rank','prewrap_start','groups_ready','source_settings','source_loader',
                  'entry_preflight','entry_binding','entry_plan_ids','entry_loader','entry_model',
                  'entry_observer','entry_identity','entry_bound','entry_callback','provider'))
FILES=frozenset(('flash_next_stage4_three_k_rank.py','flash_next_stage4_three_k_integration.py',
                 'flash_next_stage4_three_k_entry.py','flash_next_stage4_three_k_provider.py',
                 'flash_next_stage4_three_k_node_transport.py','flash_next_stage4_three_k_loader.py',
                 'flash_next_stage4_three_k_callback.py','flash_next_stage4_three_k_evidence.py',
                 'flash_next_stage4_three_k_launch_binding.py','flash_next_stage4_fresh_plan.py',
                 'flash_next_stage4_certificate_match.py','flash_next_stage4_three_k_fresh_solver.py',
                 'flash_next_stage4_no_save_replay.py','three_k_qsa_model_observer.py',
                 'three_k_qsa_admission.py','provider.py','action58.py','memory_diagnostic.py',
                 'train.py','fsdp.py','pre_wrap.py','setup.py'))
CLASSES=(RuntimeError,ValueError,TypeError,KeyError,AttributeError,ImportError,OSError,
         TimeoutError,MemoryError,AssertionError,IndexError,ZeroDivisionError)


def emit(phase, error=None):
    if phase not in PHASES:raise ValueError('diagnostic phase rejected')
    try:
        raw=os.environ.get('RANK','');rank=int(raw) if re.fullmatch(r'[0-9]{1,2}',raw) else None
        result={'status':'ERROR' if error is not None else 'ENTER','phase':phase,'rank':rank}
        if error is not None:
            chain=[];seen=set()
            while error is not None and id(error) not in seen and len(chain)<8:
                seen.add(id(error));frames=[];tb=error.__traceback__
                while tb is not None and len(frames)<24:
                    code=tb.tb_frame.f_code;name=Path(code.co_filename).name;function=code.co_name
                    if name in FILES and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,63}|<lambda>',function):
                        frames.append({'file':name,'function':function,'line':tb.tb_lineno})
                    tb=tb.tb_next
                category=next((cls.__name__ for cls in CLASSES if type(error) is cls),'OtherError')
                chain.append({'category':category,'frames':frames})
                error=error.__cause__ or error.__context__
            result['chain']=chain
        print(json.dumps(result,sort_keys=True),file=sys.stderr,flush=True)
    except Exception:
        pass
