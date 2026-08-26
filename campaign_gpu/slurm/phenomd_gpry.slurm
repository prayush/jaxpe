#!/bin/bash
#SBATCH --job-name=pe_phenomd_gpry
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=48:00:00
#SBATCH --array=0-99%4
#SBATCH --output=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_gpry/logs/pe_%a.out
#SBATCH --error=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_gpry/logs/pe_%a.err

set -eo pipefail

INJ_ID=${SLURM_ARRAY_TASK_ID}
INJ="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/injections/inj_${INJ_ID}.json"
OUTDIR="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_gpry/${INJ_ID}"

echo "Running SLURM Task ID ${INJ_ID} on host $(hostname) with GPU"
/mnt/pfs/prayush/src/jaxpe/bin/slurm/run_pe_gpu_job.sh "$INJ" "$OUTDIR" --config /mnt/pfs/prayush/src/jaxpe/examples/configs/campaign_10to80_aligned_02.json --sampler gpry --domain fd --likelihood marginalized_intrinsic --gpry-noise-level 1.0 --gpry-svm-threshold 20s --gpry-trust-region-threshold 20s --gpry-max-restarts 5 --gpry-seed-salt ${SLURM_ARRAY_TASK_ID}
