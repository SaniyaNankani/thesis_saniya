#!/bin/bash

#SBATCH --job-name=nnunet_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --qos=hiprio
#SBATCH --partition=gpu
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/htc/snankani/benchmarking/nnUnet/logs/nn-output-%j.out
#SBATCH --error=/home/htc/snankani/benchmarking/nnUnet/logs/nn-error-%j.err

# Load bash profile and activate your conda environment
#source ~/.bashrc

source /opt/conda/etc/profile.d/conda.sh
conda activate thesis_venv

# Set nnU-Net environment variables
export nnUNet_raw=/home/htc/snankani/benchmarking/nnUnet/nnUNet_raw
export nnUNet_preprocessed=/home/htc/snankani/benchmarking/nnUnet/nnUNet_preprocessed
export nnUNet_results=/home/htc/snankani/benchmarking/nnUnet/nnUNet_results

# Train 2D model on fold 0
nnUNetv2_train Dataset001_ISIC2018 2d 0 --npz