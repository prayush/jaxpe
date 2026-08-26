#!/bin/bash
#SBATCH --job-name=pe_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/slurm/logs/smoke_%a.out
#SBATCH --error=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/slurm/logs/smoke_%a.err

set -eo pipefail

INJ="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/injections/inj_0.json"

case $SLURM_ARRAY_TASK_ID in
  0)
    OUTDIR="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_hmc/0"
    FLAGS="--sampler hmc --domain fd --likelihood full"
    ;;
  1)
    OUTDIR="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/phenomd_gpry/0"
    FLAGS="--sampler gpry --domain fd --likelihood marginalized_phase_distance --gpry-noise-level 1.0 --gpry-svm-threshold 20s --gpry-trust-region-threshold 20s --gpry-max-restarts 5 --gpry-seed-salt ${SLURM_ARRAY_TASK_ID}"
    ;;
  2)
    OUTDIR="/mnt/pfs/prayush/src/jaxpe/campaign_gpu/results/esigma_gpry/0"
    FLAGS="--sampler gpry --waveform esigma --likelihood marginalized_intrinsic --gpry-max-restarts 5 --gpry-seed-salt ${SLURM_ARRAY_TASK_ID}"
    ;;
esac

echo "Running smoke test task $SLURM_ARRAY_TASK_ID on $(hostname)"
/mnt/pfs/prayush/src/jaxpe/bin/slurm/run_pe_gpu_job.sh "$INJ" "$OUTDIR" --config /mnt/pfs/prayush/src/jaxpe/examples/configs/campaign_10to80_aligned_02.json $FLAGS
