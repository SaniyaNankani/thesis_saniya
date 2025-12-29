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
#SBATCH --output=/home/htc/snankani/benchmarking/nnUnet/logs/nn-pred-output-%j.out
#SBATCH --error=/home/htc/snankani/benchmarking/nnUnet/logs/nn-pred-error-%j.err

# Load bash profile and activate your conda environment
#source ~/.bashrc

source /opt/conda/etc/profile.d/conda.sh
conda activate thesis_venv

# Set nnU-Net environment variables
export nnUNet_raw=/home/htc/snankani/benchmarking/nnUnet/nnUNet_raw
export nnUNet_preprocessed=/home/htc/snankani/benchmarking/nnUnet/nnUNet_preprocessed
export nnUNet_results=/home/htc/snankani/benchmarking/nnUnet/nnUNet_results

# Predict image masks 2D model on fold 0
nnUNetv2_predict \
  -i $nnUNet_raw/Dataset001_ISIC2018/imagesTr \
  -o $nnUNet_results/Dataset001_ISIC2018/nnUNetTrainer__nnUNetPlans__2d/fold_0/inference \
  -d Dataset001_ISIC2018 \
  -c 2d \
  -tr nnUNetTrainer \
  -f 0
