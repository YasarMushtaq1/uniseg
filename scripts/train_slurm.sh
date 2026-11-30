#!/bin/bash
# Multi-node training on a SLURM cluster: one torchrun launcher per node.
#SBATCH --job-name=uniseg
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=200GB
#SBATCH --time=20-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-4}
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=${MASTER_PORT:-29500}

export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}  # set to 0 if the cluster has InfiniBand

echo "Job $SLURM_JOB_ID on $SLURM_NNODES nodes x $GPUS_PER_NODE GPUs, master $MASTER_ADDR:$MASTER_PORT"

srun torchrun \
    --nnodes "$SLURM_NNODES" \
    --nproc_per_node "$GPUS_PER_NODE" \
    --rdzv_id "$SLURM_JOB_ID" \
    --rdzv_backend c10d \
    --rdzv_endpoint "$MASTER_ADDR:$MASTER_PORT" \
    scripts/train.py \
        --task-name UniSeg-ViT-B-multinode \
        --batch-size 8 \
        --num-workers 8 \
        --step-checkpoint-every 100 \
        "$@"
