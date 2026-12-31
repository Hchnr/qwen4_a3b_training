"""Save intermediate dialogue epochs using Megatron's durable checkpoint path."""

from unittest.mock import patch


def epoch_boundary_checkpoints(intermediate_boundaries):
    from megatron.training import training

    native = training.checkpoint_and_decide_exit
    boundaries = frozenset(intermediate_boundaries)

    def checkpoint_and_decide_exit(
        model, optimizer, opt_param_scheduler, iteration, num_floating_point_operations_so_far,
        checkpointing_context, train_data_iterator, callback_manager=None,
    ):
        should_exit = native(
            model, optimizer, opt_param_scheduler, iteration, num_floating_point_operations_so_far,
            checkpointing_context, train_data_iterator, callback_manager=callback_manager,
        )
        if not should_exit and iteration in boundaries:
            checkpoint = training.get_run_config().checkpoint
            if checkpoint.save and (not checkpoint.save_interval or iteration % checkpoint.save_interval):
                training.save_checkpoint_and_time(
                    iteration, model, optimizer, opt_param_scheduler, num_floating_point_operations_so_far,
                    checkpointing_context, train_data_iterator=train_data_iterator, callback_manager=callback_manager,
                )
        return should_exit

    return patch.object(training, "checkpoint_and_decide_exit", checkpoint_and_decide_exit)
