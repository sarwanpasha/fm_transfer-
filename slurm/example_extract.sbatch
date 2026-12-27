#!/bin/bash
# Generic SLURM template for a GPU extraction job.
# Fill in the placeholders for your own cluster. This repository ships no
# account names, partition names, QOS values, host names, or module paths.
#SBATCH --job-name=fm_extract
#SBATCH --account=<your_account>
#SBATCH --partition=<your_gpu_partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=96g
#SBATCH --time=03:00:00
#SBATCH --output=fm_extract_%j.out
# Optional, cluster-specific:
# #SBATCH --qos=<your_qos>
# #SBATCH --reservation=<your_reservation>

set -uo pipefail
export FMTRANSFER_ROOT="${FMTRANSFER_ROOT:?set FMTRANSFER_ROOT to your data dir}"
export PYTHONNOUSERSITE=1

# Load the modules your cluster requires, for example:
#   module load <your_cuda_module>
# Then activate the environment for the model you are extracting:
#   source env_scgpt/bin/activate
#   python scripts/extract_scgpt.py norman
#   python scripts/extract_scgpt.py wessels

echo "done: $(date)"
