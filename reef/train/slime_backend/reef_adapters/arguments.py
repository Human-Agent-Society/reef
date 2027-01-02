"""Typed fields consumed from Slime's parsed argument namespace.

The pinned parser supplies native fields; Reef's parser hook supplies its
options. Derived hook fields start here before runtime configuration. Extra
native options remain on the namespace for Slime's own workers.
"""

from argparse import Namespace


class SlimeArguments(Namespace):
    """Slime's namespace with explicit Reef adapter inputs and derived hooks.

    use_dynamic_batch_size is a bool. A partial namespace defaults it to
    True. Fixed batching requires micro_batch_size to be a positive int.
    Dynamic batching does not use micro_batch_size for step admission.

    update_weight_mode is a str naming Slime's --update-weight-mode ("full" or
    "delta" in Slime's parser). A partial namespace defaults it to "full".

    update_weight_transport is a str naming Slime's --update-weight-transport
    carrier ("nccl" or "disk" in Slime's parser). A partial namespace defaults
    it to "nccl". In "full" mode, Reef's validate_slime_args and actor
    role_arguments accept only "nccl" because SlimeTrainGroup.update_weights
    does not run RayTrainGroup's engine reload after UpdateWeightFromDisk
    writes checkpoints. In "delta" mode, Slime uses UpdateWeightFromDiskDelta
    (which reloads engines itself) and requires "disk".
    """

    num_rollout: int
    global_batch_size: int
    micro_batch_size: int
    use_dynamic_batch_size: bool = True
    save_hf: str
    save: str
    compute_advantages_and_returns: bool
    debug_train_only: bool
    debug_rollout_only: bool
    colocate: bool
    offload_train: bool
    offload_rollout: bool
    # The GPUs of a job's rollout engines; 0 for a job that starts none.
    rollout_num_gpus: int
    rollout_num_gpus_per_engine: int = 1
    num_gpus_per_node: int = 8
    megatron_lora_rank: int
    megatron_lora_alpha: int | None
    megatron_lora_target_modules: list[str] | None
    use_critic: bool
    critic_save: str | None
    critic_init: str | None
    critic_save_interval: int
    critic_steps_per_actor: int | None
    num_critic_only_steps: int
    critic_lr: float | None
    lr: float
    # None for a deployment that names no model: each job's driver adds the model of its scenario.
    hf_checkpoint: str | None
    # The chat template arguments with which the component renders a recorded trajectory, as serving renders it.
    apply_chat_template_kwargs: dict[str, object] | None = None
    load: str | None
    ref_load: str | None
    # The job's load_optimizer_state, which the actor and the critic both follow (load_start_checkpoint).
    reef_load_optimizer_state: bool | None = None
    megatron_to_hf_mode: str
    use_wandb: bool
    wandb_key: str | None
    start_rollout_id: int | None
    custom_config_path: str | None = None
    custom_megatron_init_path: str | None = None
    custom_critic_args_hook_path: str | None = None
    no_save_optim: bool = False
    # Refused by validate_slime_args: the workers keep running through a job.
    release_train: bool
    # Slime's --update-weight-mode ("full" or "delta").
    update_weight_mode: str = "full"
    # Full mode allows only "nccl" (no engine reload after UpdateWeightFromDisk); delta mode requires "disk".
    update_weight_transport: str = "nccl"
    custom_model_provider_path: str | None
    custom_rollout_data_keys: tuple[str, ...] | list[str] | None = ()
    rollout_data_transport: str
    megatron_config_path: str | None = None
    disable_grad_buffers_cpu_backup: bool
    disable_param_buffers_cpu_backup: bool
    override_opt_param_scheduler: bool
    use_checkpoint_opt_param_scheduler: bool = False
    # Whether load_start_checkpoint deferred the automatic override_opt_param_scheduler default to role derivation.
    reef_auto_override_opt_param_scheduler: bool = False
    # Whether job options or role overrides explicitly set override_opt_param_scheduler to false.
    reef_override_opt_param_scheduler_disabled: bool = False
    no_load_optim: bool = False
    # Slime's --keep-old-actor: the workers keep a copy of the checkpoint that they loaded when they started.
    keep_old_actor: bool = False
    # Slime's --ref-update-interval: the workers replace the reference model with the trained weights at each interval.
    ref_update_interval: int | None = None
    no_load_rng: bool
    # Megatron's --finetune: the workers load the weights of a checkpoint without its optimizer state.
    finetune: bool = False
    # Megatron's --moe-router-enable-expert-bias: a training step can change the bias, also if it skips the optimizer.
    moe_router_enable_expert_bias: bool = False
    ckpt_step: int | None
    reef_startup_scheduler_samples: int | None = None
    reef_executor_backend: str
    reef_optional_host_cache: bool = False
    rollout_external: bool = False
    reef_train_executor_options: dict[str, object]
    # Slime's --train-env-vars: environment variables of the training workers, over the Ray cluster's.
    train_env_vars: dict[str, str]
    advantage_estimator: str
    # Slime's discount of the reward, which its reinforce_plus_plus returns read, unless a function of the job's own does.
    gamma: float = 1.0
    custom_advantage_function_path: str | None = None
    reef_harbor_task: bool = False
    # Slime's native options that a task job reads (reef.train.slime_backend.rollouts).
    rewards_normalization: bool
    n_samples_per_prompt: int
    rollout_batch_size: int
    over_sampling_batch_size: int | None
    group_rm: bool
    reward_key: str | None
    custom_generate_function_path: str | None
    data_source_path: str | None
    rollout_function_path: str
    partial_rollout: bool
    # Slime's --flush-cache-interval: 1 aborts the running model calls at each weight update, and another value pauses them.
    flush_cache_interval: int = 1
    # Slime's --fully-async-group-prefetch-factor: the batches of task groups that overlapping rollouts run ahead.
    fully_async_group_prefetch_factor: int = 1
    # Slime's --use-tis: the loss of each token is weighted by its probability now over the one that sampled it.
    use_tis: bool = False
    # Slime's --use-rollout-logprobs: the loss compares the weights with those that sampled the tokens.
    use_rollout_logprobs: bool = False
    pg_loss_type: str | None = None
    dynamic_sampling_filter_path: str | None
    use_rollout_routing_replay: bool
    log_passrate: bool
    use_score_centering: bool
    rollout_temperature: float
    rollout_top_p: float
    rollout_top_k: int
    rollout_max_response_len: int | None
    # The prompt and response tokens of one rollout call together, or None for the engines' own context.
    rollout_max_context_len: int | None
    # The engines' context length that the deployment sets, or None for the model's own.
    sglang_context_length: int | None
    # SGLang's KV cache in host memory, and the share of the node's free memory that each engine takes for it.
    sglang_enable_hierarchical_cache: bool = False
    # Slime's file of several models or engine groups, or None for engines of one size.
    sglang_config: str | None = None
    sglang_hicache_size: int = 0
    sglang_hicache_ratio: float | None = None
    sglang_hicache_host_memory_fraction: float | None = 0.8
    # Slime's engines that only read prompts, or None.
    prefill_num_servers: int | None = None
    sglang_router_ip: str
    sglang_router_port: int
    # How the router chooses the engine of a call (keep_trials_on_engines).
    router_policy: str = "cache_aware"
    router_assignment_mode: str = "random"
    reef_rollout_tensor_dtypes: dict[str, str]
    reef_external_batch_keys: tuple[str, ...]
    reef_rollout_log_skip_keys: tuple[str, ...]
    score_centering: bool
    score_centering_top_k: int
    score_centering_min_tail_mass: float
    reef_score_centering_base_loss_path: str | None = None
    loss_family: str | None = None
    loss_type: str
    custom_megatron_before_train_step_hook_path: str | None = None
    reef_chained_before_train_step_hook_path: str | None = None
    # Slime's other hooks that its training workers call at each rollout.
    custom_megatron_before_log_prob_hook_path: str | None = None
    rollout_data_postprocess_path: str | None = None
    reef_learning_rate_schedule_state: dict[str, object] | None = None
    decoupled_lr: float | None = None
    reef_chained_megatron_init_path: str | None = None
    reef_chained_critic_args_hook_path: str | None = None
    reef_chained_model_provider_path: str | None = None

    def __init__(self, **values: object) -> None:
        super().__init__(**values)
        if type(self.use_dynamic_batch_size) is not bool:
            raise ValueError("use_dynamic_batch_size must be a bool.")
        if not self.use_dynamic_batch_size:
            size = values.get("micro_batch_size")
            if type(size) is not int or size < 1:
                raise ValueError("Fixed batching needs a positive micro_batch_size.")
