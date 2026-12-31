class ColocateAsyncHooks:
    """Run rollout and training in turns on the same GPUs."""

    def get_llm_client(self):
        """Return a client that can resume interrupted requests.

        Ask self.llm_server_manager.get_client for a FullyAsyncLLMServerClient
        from verl.workers.rollout.llm_server. This client uses PartialRollout
        to keep the tokens generated before each interruption.
        """
        raise NotImplementedError("get_llm_client")

    def on_init_end(self):
        self.checkpoint_manager.update_weights(self.global_steps)

    def on_train_begin(self):
        """Send extra prompts to vLLM before the first training step.

        Pass self.config.trainer.v1.colocate_async.num_warmup_batches to
        self._add_async_warmup_batches unchanged, including 0 or a fraction.
        For a batch of 8 prompts, a value of 1.5 requests 12 extra prompts.
        """
        raise NotImplementedError("on_train_begin")

    def on_sample_end(self):
        """Free GPU memory for training once the batch is ready.

        Use self.checkpoint_manager to interrupt unfinished requests before
        putting the vLLM replicas to sleep. This lets the client save partial
        responses. If self.curr_step_profile is set, call
        self._stop_rollout_profiling() last.
        """
        raise NotImplementedError("on_sample_end")

    def on_step_end(self):
        """Resume generation with the weights from the step that just finished.

        Inside the existing timer, use self.checkpoint_manager to send the
        weights to vLLM with self.global_steps as the version. Resume pending
        requests only after the replicas have received the new weights.
        """
        from verl.utils.debug import marked_timer

        with marked_timer("update_weights", self.timing_raw, color="red"):
            raise NotImplementedError("on_step_end")
