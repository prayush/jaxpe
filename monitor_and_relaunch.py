import os
import glob
import subprocess
import json
import time

os.environ["JAX_PLATFORMS"] = "cpu"

base_config = "examples/configs/campaign_10to80_aligned_02_100loops.json"

with open(base_config, "r") as f:
    cfg = json.load(f)

while True:
    print("Starting a sweep of all completed jobs...")
    for run_dir in glob.glob("campaign_gpu/results/phenomd_hmc/*"):
        if not os.path.isdir(run_dir):
            continue
        if "logs" in run_dir:
            continue
            
        job_id = os.path.basename(run_dir)
        raw_samples = os.path.join(run_dir, "raw_samples.npz")
        converged_file = os.path.join(run_dir, ".converged")
        
        if os.path.exists(converged_file):
            continue
            
        if not os.path.exists(raw_samples):
            continue
            
        print(f"Checking convergence for job {job_id}...")
        
        result = subprocess.run(
            ["jaxpe", "process-samples", raw_samples], 
            capture_output=True, text=True
        )
        
        output = result.stdout + result.stderr
        print(output)
        
        if "WARNING: Chains may not be fully converged" in output:
            print(f"Job {job_id} FAILED convergence at 100 loops. Preparing relaunch...")
            
            new_cfg = json.loads(json.dumps(cfg))
            new_cfg["sampler"]["n_production_loops"] = 150
            
            new_config_path = os.path.join(run_dir, "config_extended_150.json")
            with open(new_config_path, "w") as f:
                json.dump(new_cfg, f, indent=2)
                
            slurm_script = os.path.join(run_dir, "relaunch.slurm")
            with open(slurm_script, "w") as f:
                f.write(f"""#!/bin/bash
#SBATCH --job-name=relaunch_hmc_{job_id}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=48:00:00
#SBATCH --output={os.path.abspath(run_dir)}/pe.out
#SBATCH --error={os.path.abspath(run_dir)}/pe.err

set -eo pipefail

INJ="{os.path.abspath('campaign_gpu/injections')}/inj_{job_id}.json"
OUTDIR="{os.path.abspath(run_dir)}"

echo "Relaunching SLURM Task ID {job_id} on host $(hostname) with 150-loop config"
/mnt/pfs/prayush/src/jaxpe/bin/slurm/run_pe_gpu_job.sh "$INJ" "$OUTDIR" --config {os.path.abspath(new_config_path)} --sampler hmc --domain fd --likelihood full
""")
            
            os.remove(raw_samples)
            if os.path.exists(os.path.join(run_dir, "posterior_samples.npy")):
                os.remove(os.path.join(run_dir, "posterior_samples.npy"))
                
            subprocess.run(["sbatch", slurm_script])
            print(f"Job {job_id} resubmitted.")
        else:
            print(f"Job {job_id} CONVERGED successfully.")
            with open(converged_file, "w") as f:
                f.write("OK\\n")
                
    print("Sweep complete. Sleeping for 1 hour...")
    time.sleep(3600)
