"""The order recorder's metadata failure must reach every rank."""
import multiprocessing


def _gloo_audit_failure(rank, rendezvous, queue):
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next.fsdp_order_audit import synchronize_order_errors
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        try:
            synchronize_order_errors(OSError('simulated read-only disk') if rank else None)
        except RuntimeError as exc:
            queue.put((rank, 'simulated read-only disk' in str(exc)))
        else:
            queue.put((rank, False))
    finally:
        dist.destroy_process_group()


def test_disk_failure_is_reported_to_all_gloo_ranks(tmp_path):
    ctx = multiprocessing.get_context('spawn')
    queue = ctx.Queue()
    processes = [ctx.Process(target=_gloo_audit_failure, args=(i, str(tmp_path / 'rendezvous'), queue))
                 for i in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
    try:
        assert all(not process.is_alive() and process.exitcode == 0 for process in processes)
        assert sorted(queue.get(timeout=3) for _ in range(2)) == [(0, True), (1, True)]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=3)
