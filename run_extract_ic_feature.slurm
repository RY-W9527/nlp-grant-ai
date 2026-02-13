#!/bin/bash
#SBATCH --job-name=extract_ic_features   # Job name
#SBATCH --output=output_%j.log           # Standard output and error log (%j expands to jobID)
#SBATCH --partition=gpu                  # Partition name (Check your school docs: e.g., 'gpu', 'compute', 'short')
#SBATCH --nodes=1                        # Run on a single node
#SBATCH --ntasks=1                       # Run a single task
#SBATCH --cpus-per-task=4                # Number of CPU cores per task (Adjust based on data loading needs)
#SBATCH --mem=32G                        # Memory limit (Adjust if your dataset is large)
#SBATCH --gres=gpu:1                     # Request 1 GPU (Remove this line if running on CPU only)
#SBATCH --time=04:00:00                  # Time limit hrs:min:sec (Adjust based on expected runtime)

# --- Environment Setup ---

# 1. Load system modules (Modify based on what your server requires)
# module purge
# module load python/3.10
# module load cuda/12.1

# 2. Activate your virtual environment (Conda or venv)
# Replace 'my_env' with your actual environment name
source ~/.bashrc
conda activate my_env

# --- Execution ---

echo "Job started on $(hostname) at $(date)"
echo "Current directory: $(pwd)"

# Run the Python script
# Using 'srun' helps Slurm manage the process, but 'python' works too
python extract_ic_features_to_csv.py

echo "Job finished at $(date)"