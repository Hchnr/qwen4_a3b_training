"""Allowlisted diagnostic phases and exception frames, never exception text."""
import json
import os
from pathlib import Path
import re
import sys
import stat
import traceback
import itertools

PHASES=frozenset(('rank','collective','prewrap_start','groups_ready','source_settings','source_loader',
                  'entry_preflight','entry_binding','entry_plan_ids','entry_loader','entry_model',
                  'entry_observer','entry_identity','entry_bound','entry_callback','provider',
                  'expert_owner_preflight','expert_owner_start','expert_owner_done'))
FILES=frozenset(('flash_next_stage4_three_k_rank.py','flash_next_stage4_three_k_integration.py',
                 'flash_next_stage4_three_k_entry.py','flash_next_stage4_three_k_provider.py',
                 'flash_next_stage4_three_k_node_transport.py','flash_next_stage4_three_k_loader.py',
                 'flash_next_stage4_three_k_callback.py','flash_next_stage4_three_k_evidence.py',
                 'flash_next_stage4_three_k_launch_binding.py','flash_next_stage4_fresh_plan.py',
                 'flash_next_stage4_certificate_match.py','flash_next_stage4_three_k_fresh_solver.py',
                 'flash_next_stage4_no_save_replay.py','three_k_qsa_model_observer.py',
                 'three_k_qsa_admission.py','provider.py','action58.py','memory_diagnostic.py',
                 'flash_next_static_owner_ep8.py','expert_placement_reference.py',
                 'train.py','fsdp.py','pre_wrap.py','setup.py'))
CLASSES=(RuntimeError,ValueError,TypeError,KeyError,AttributeError,ImportError,OSError,
         TimeoutError,MemoryError,AssertionError,IndexError,ZeroDivisionError)
_private_sequence = itertools.count()


def write_private_traceback(error, phase='rank'):
    """Write the full exception chain only to a new, owner-only local file.

    The supervisor supplies an existing node-local run directory. An error
    writing this optional diagnostic must never expose exception text.
    """
    raw_rank = os.environ.get('RANK', '')
    root = Path(os.environ.get('QWEN_THREE_K_PRIVATE_RUN', ''))
    if (phase not in PHASES or not re.fullmatch(r'[0-9]{1,2}', raw_rank) or int(raw_rank) >= 16
            or not root.is_absolute() or not root.is_relative_to('/tmp')
            or root.resolve(strict=True) != root):
        raise ValueError('private traceback configuration rejected')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, flags)
    try:
        st = os.fstat(root_fd)
        if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise PermissionError('private run directory rejected')
        try:
            os.mkdir('private-tracebacks', 0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        sub_fd = os.open('private-tracebacks', flags, dir_fd=root_fd)
        try:
            st = os.fstat(sub_fd)
            if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
                raise PermissionError('private traceback directory rejected')
            filename = f'rank_{int(raw_rank):05d}_{phase}_{os.getpid()}_{next(_private_sequence)}.txt'
            fd = os.open(filename,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=sub_fd)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                seen = set()
                while error is not None and id(error) not in seen:
                    seen.add(id(error))
                    traceback.print_exception(type(error), error, error.__traceback__, file=stream, chain=False)
                    error = error.__cause__ or error.__context__
                    if error is not None:
                        stream.write('\n--- underlying exception ---\n')
        finally:
            os.close(sub_fd)
    finally:
        os.close(root_fd)


def emit(phase, error=None):
    if phase not in PHASES:raise ValueError('diagnostic phase rejected')
    if error is not None and 'QWEN_THREE_K_PRIVATE_RUN' in os.environ:
        try:
            write_private_traceback(error, phase)
        except Exception:
            print('private traceback unavailable', file=sys.stderr, flush=True)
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
