"""argv: name data gpus max_tokens num_rollout"""
import os, sys
import slime.utils.external_utils.command_utils as U
name, data, gpus, cap, num = sys.argv[1:]
M = "/root/models/Qwen3-0.6B"
args = (f"--hf-checkpoint {M}/ --ref-load {M}/ --prompt-data /root/check/prompt.jsonl --input-key prompt --label-key label "
  f"--num-rollout {num} --rollout-batch-size 6 --n-samples-per-prompt 4 --global-batch-size 8 --rollout-max-response-len 640 --rollout-temperature 1.0 "
  f"--load-debug-rollout-data /root/check/data/{data}.pt --use-dynamic-batch-size --max-tokens-per-gpu {cap} "
  "--tensor-model-parallel-size 1 --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1 "
  "--expert-model-parallel-size 1 --expert-tensor-parallel-size 1 --advantage-estimator grpo --use-rollout-logprobs --eps-clip 0.2 "
  "--optimizer adam --lr 1e-12 --lr-decay-style constant --weight-decay 0.0 --adam-beta1 0.9 --adam-beta2 0.98 "
  "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash "
  f"--actor-num-nodes 1 --actor-num-gpus-per-node {gpus} --colocate --custom-megatron-init-path both.install ")
U.execute_train(train_args=args, num_gpus_per_node=2, megatron_model_type="qwen3-0.6B",
  extra_env_vars={"PYTHONPATH": "/root/check:/root/Megatron-LM/", "CHECK_OUT": f"/root/check/out/{name}"})
