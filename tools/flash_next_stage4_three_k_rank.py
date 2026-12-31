"""Opt-in single-rank 3K research launcher adapter.

Requires an external bounded two-node rank supervisor to supply WORLD env,
node-local private output/caches and inherited anonymous receipt pipes. This
module does not allocate GPUs, coordinate supervisors, or approve an MFU run.
Run with the ordinary qwen_sft.train CLI arguments after the module name.
"""
import json
import os
from pathlib import Path
import sys
from contextlib import ExitStack
from unittest.mock import patch

from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from tools.flash_next_stage4_three_k_evidence import ThreeKRuntimeEvidence
from tools.flash_next_stage4_three_k_integration import ThreeKIntegration
from tools.flash_next_stage4_three_k_launch_binding import SameDataLedger
from tools.flash_next_stage4_three_k_loader import source_settings_for_3k_variant
from tools.flash_next_stage4_safe_diagnostics import emit


class RankRunner:
    def __init__(self,*,variant,steps,nonce,ledger,root):
        if (variant not in ('A_prime','B') or type(steps) is not int or not 1<=steps<=60
                or type(nonce) is not str or len(nonce)!=64 or any(c not in '0123456789abcdef' for c in nonce)
                or type(ledger) is not SameDataLedger or (ledger.single_arm and variant!='B')):
            raise ValueError('research rank configuration rejected')
        self.variant,self.steps,self.nonce,self.ledger=variant,steps,nonce,ledger
        self.root=Path(root).resolve(strict=True);self.completed=False;self.used=False

    def wrap_pretrain(self,original,*,training,dcp,callbacks_module):
        def pretrain(config,forward_step,*,callbacks):
            if self.used:raise RuntimeError('research rank pretrain cannot repeat')
            self.used=True
            runtime=config.data.dataset._runtime;settings=config.data.dataset.settings
            diagnostic=getattr(runtime,'_memory_diagnostic',None)
            if (type(callbacks) is not list or len(callbacks)!=1
                    or type(diagnostic) is not MemoryDiagnostic or not diagnostic.local_output
                    or diagnostic.stop_step!=self.steps):
                raise RuntimeError('research rank diagnostic rejected')
            source=source_settings_for_3k_variant(settings,self.variant)
            evidence=ThreeKRuntimeEvidence(runtime=runtime,train_settings=settings,source_settings=source,
                diagnostic=diagnostic,variant=self.variant,steps=self.steps,run_nonce=self.nonce,root=self.root,
                comparison_scope='single_arm' if self.ledger.single_arm else 'paired')
            adapter=ThreeKIntegration(config=config,callback=callbacks[0],variant=self.variant,ledger=self.ledger,
                steps=self.steps,manifest_factory=evidence.manifest_factory,
                verify_private_evidence=evidence.verify_private_evidence,diagnostic=diagnostic,
                training=training,dcp=dcp,callbacks_module=callbacks_module,on_progress=lambda *_:None)
            phase=os.environ.get('QWEN_THREE_K_PHASE_TRACE','0')
            if phase not in ('0','1'):raise RuntimeError('research phase mode rejected')
            reclaim=os.environ.get('QWEN_THREE_K_TOKEN_RECLAIM','0')
            if reclaim not in ('0','1') or (reclaim=='1' and self.variant!='B'):
                raise RuntimeError('token reclaim mode rejected')
            with ExitStack() as stack:
                if phase=='1':
                    import megatron.core.pipeline_parallel.schedules as schedules
                    import torch.distributed as dist
                    from qwen_sft.megatron.flash_next.phase_diagnostics import trace_session
                    if os.environ.get('QWEN_THREE_K_NCCL_TIMEOUT_SECONDS')!='900':
                        raise RuntimeError('research phase timeout rejected')
                    config.dist.distributed_timeout_minutes=15
                    config.dist.distributed_timeout_seconds_after_init=900
                    stack.enter_context(trace_session(diagnostic.output,int(os.environ['RANK']),schedules,dist))
                if reclaim=='1':
                    import torch
                    from tools.flash_next_stage4_token_reclaim import token_reclaim_scope
                    stack.enter_context(token_reclaim_scope(training,diagnostic=diagnostic,variant=self.variant,
                        steps=self.steps,torch_api=torch,rank=int(os.environ['RANK'])))
                stack.enter_context(adapter)
                result=original(config,forward_step,callbacks=callbacks)
            self.completed=True
            return result
        return pretrain


def main():
    import qwen_sft
    import qwen_sft.train as train
    import qwen_sft.megatron.fsdp as fsdp
    import qwen_sft.megatron.callbacks as callbacks_module
    import megatron.training.training as training
    root=Path(__file__).resolve().parents[1]
    if Path(qwen_sft.__file__).resolve().parent!=(root/'src/qwen_sft').resolve():
        raise ValueError('research source snapshot differs')
    variant=os.environ.get('QWEN_THREE_K_VARIANT')
    if variant not in ('A_prime','B'):raise ValueError('research variant rejected')
    steps=int(os.environ.get('QWEN_THREE_K_STEPS','0'))
    nonce=os.environ.get('QWEN_THREE_K_NONCE','')
    scope=os.environ.get('QWEN_THREE_K_COMPARISON')
    if scope not in ('paired','single_arm') or (scope=='single_arm' and variant!='B'):
        raise ValueError('research comparison scope rejected')
    fd=None if scope=='single_arm' else int(os.environ['QWEN_THREE_K_RECEIPT_FD'])
    ledger=(SameDataLedger(single_arm=True) if scope=='single_arm' else
            SameDataLedger() if variant=='A_prime' else SameDataLedger.read_reference(fd,timeout=30))
    if variant=='B' and fd is not None:os.close(fd)
    runner=RankRunner(variant=variant,steps=steps,nonce=nonce,ledger=ledger,root=root)
    original=fsdp.pretrain_fsdp
    with patch.object(fsdp,'pretrain_fsdp',runner.wrap_pretrain(original,training=training,dcp=fsdp.dcp,
                                                                callbacks_module=callbacks_module)):
        train.main()
    if not runner.completed:raise RuntimeError('research rank did not complete pretrain')
    if variant=='A_prime':ledger.write_reference(fd);os.close(fd)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        emit('rank',exc)
        raise SystemExit(1)
