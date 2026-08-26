#!/bin/bash
#SBATCH --job-name=postprocess_phenomd_gpry
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/slurm/logs/postprocess.out
#SBATCH --error=/mnt/pfs/prayush/src/jaxpe/campaign_gpu/slurm/logs/postprocess.err

set -eo pipefail

/mnt/pfs/prayush/src/jaxpe/bin/slurm/postprocess_job.sh --results-dir /mnt/pfs/prayush/src/jaxpe/campaign_gpu/results --outdir /mnt/pfs/prayush/src/jaxpe/campaign_gpu/report --variants phenomd_gpry
