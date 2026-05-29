#!/bin/bash
# GRPO on GSM8K with Qwen2.5-1.5B-Instruct — single GPU (RTX PRO 6000 96GB only)
#
# Key optimizations vs original:
#   - Single GPU 96GB: avoids dual-GPU memory imbalance (prevents OOM)
#   - ppo_micro_batch_size_per_gpu: 4 → 32 (8x fewer forward passes)
#   - ppo_mini_batch_size: 32 (full batch GRPO, 1 gradient step per step)
#   - max_num_batched_tokens: 2048 → 4096 (2x better vLLM throughput)
#
# Estimated per-step time: ~30s (vs ~120s before)
# Estimated total time: ~19.5 hours (vs ~80 hours before)

source /home/chengy/verl-agent-master/verl-agent-master/verl-agent-env/bin/activate
export VLLM_ATTENTION_BACKEND=TORCH_SDPA
#export HF_ENDPOINT=https://hf-mirror.com  # mirror timing out, resolution now in copy_to_local
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export RAY_object_store_memory=8589934592
export RAY_memory_monitor_refresh_ms=0
export MALLOC_TRIM_THRESHOLD_=100000
export MALLOC_MMAP_THRESHOLD_=100000
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
cd /home/chengy/verl-math

# ============================================================
# Step 1: Prepare GSM8K data
# ============================================================
if [ ! -f "$HOME/data/gsm8k/train.parquet" ]; then
    echo "Preparing GSM8K data..."
    python3 examples/data_preprocess/gsm8k.py --local_save_dir "$HOME/data/gsm8k"
else
    echo "GSM8K data already exists, skipping preparation."
fi

# ============================================================
# Step 2: Run GRPO training (optimized)
# ============================================================

# ---- Algorithm ----
adv_estimator=grpo
use_kl_loss=True
kl_loss_coef=0.001
kl_loss_type=low_var_kl
loss_agg_mode=token-mean
clip_ratio=0.2

# ---- Data ----
train_prompt_bsz=32         # prompts per iteration
n_resp_per_prompt=8         # group size for GRPO
max_prompt_length=1536
max_response_length=512
val_prompt_bsz=128

# ---- Training (OPTIMIZED) ----
lr=1e-6
ppo_mini_batch_size=32      # full batch: 32 prompts, fewer gradient steps
ppo_micro_batch_size_per_gpu=32  # was 4 — 8x fewer micro-steps, 96GB handles it
log_prob_micro_batch_size_per_gpu=32  # same for inference phases

# ---- vLLM inference (OPTIMIZED) ----
gpu_memory_util=0.30        # 96GB card — 29GB for vLLM, ~67GB for training
tensor_model_parallel_size=1
rollout_temperature=1.0
val_temperature=0.7
top_p=1.0
top_k=-1

# ---- Logging ----
project_name=grpo_gsm8k
experiment_name=qwen2.5_1.5b_grpo_gsm8k_fast
timestamp=$(date +%Y%m%d_%H%M%S)
log_file="training_log_grpo_gsm8k_${timestamp}.txt"

echo "===================================================================="
echo "GRPO on GSM8K with Qwen2.5-1.5B-Instruct (OPTIMIZED for speed)"
echo "GPU: RTX PRO 6000 Blackwell 96GB (single GPU)"
echo "Log file: ${log_file}"
echo ""
echo "Optimizations:"
echo "  - Single GPU (96GB): avoids dual-GPU OOM, max micro_batch"
echo "  - micro_batch_size_per_gpu: 4 → 32 (8x fewer micro-steps)"
echo "  - mini_batch_size: 32 (full batch)"
echo "  - max_num_batched_tokens: 2048 → 4096"
echo "  - entropy_from_logits_with_chunking: True"
echo "  - total_epochs: 10"
echo "  - est. per-step time: ~30s (was ~120s)"
echo "  - est. total time: ~19.5h (was ~80h)"
echo "===================================================================="

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.train_batch_size=${train_prompt_bsz} \
    data.val_batch_size=${val_prompt_bsz} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation=left \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.trust_remote_code=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.clip_ratio=${clip_ratio} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.kl_loss_type=${kl_loss_type} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.temperature=${rollout_temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${tensor_model_parallel_size} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_util} \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.max_num_seqs=128 \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu} \
    reward.reward_manager.name=naive \
    trainer.critic_warmup=0 \
    trainer.logger='[console,tensorboard]' \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=500 \
    trainer.test_freq=10 \
    trainer.total_epochs=10 \
    trainer.val_before_train=True \
    trainer.log_val_generations=5 \
    ray_kwargs.ray_init.num_cpus=8 \
    2>&1 | tee "${log_file}"
