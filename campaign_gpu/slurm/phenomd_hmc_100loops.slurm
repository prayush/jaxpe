#!/bin/bash
#SBATCH --job-name=pe_phenomd_hmc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=48:00:00
#SBATCH --array=0-99%4
#SBATCH --output=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_hmc/logs/pe_%a.out
#SBATCH --error=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_hmc/logs/pe_%a.err

set -eo pipefail

mkdir -p /mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_hmc/logs

INJ_ID=${SLURM_ARRAY_TASK_ID}
INJ="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/injections/inj_${INJ_ID}.json"
OUTDIR="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_hmc/${INJ_ID}"

echo "Running 100-loop SLURM Task ID ${INJ_ID} on host $(hostname) with GPU"
/mnt/pfs/prayush/src/jaxpe/bin/slurm/run_pe_gpu_job.sh "$INJ" "$OUTDIR" --config /mnt/pfs/prayush/src/jaxpe/examples/configs/campaign_10to80_aligned_02_100loops.json --sampler hmc --domain fd --likelihood full
