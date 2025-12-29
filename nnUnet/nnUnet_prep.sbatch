#!/bin/bash
#SBATCH --job-name=nnunet_preprocess
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:0
#SBATCH --qos=hiprio
#SBATCH --time=48:00:00
#SBATCH --output=/home/htc/snankani/benchmarking/nnUnet/logs/nn-prep-output-%j.out
#SBATCH --error=/home/htc/snankani/benchmarking/nnUnet/logs/nn-prep-error-%j.err

#source ~/.bashrc

source /opt/conda/etc/profile.d/conda.sh
conda activate thesis_venv

export nnUNet_raw=/home/htc/snankani/benchmarking/nnUnet/nnUNet_raw
export nnUNet_preprocessed=/home/htc/snankani/benchmarking/nnUnet/nnUNet_preprocessed
export nnUNet_results=/home/htc/snankani/benchmarking/nnUnet/nnUNet_results

nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity