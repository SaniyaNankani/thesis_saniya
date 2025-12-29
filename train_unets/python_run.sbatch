#!/bin/bash                                                                                                                                                                                   


#SBATCH --job-name=python_run                                                                                                                                                           
#SBATCH --nodes=1                                                                                                                                                                             
#SBATCH --ntasks=1                                                                                                                                                                            
#SBATCH --cpus-per-task=4                                                                                                                                                                  
#SBATCH --mem=16G                                                                                                                                                                             
#SBATCH --gres=gpu:1                                                                                                                                                                          
#SBATCH --qos=hiprio                                                                                                                                                                          
#SBATCH --partition=gpu                                                                                                                                                                       
#SBATCH --time=48:00:00                                                                                                                                                                        
#SBATCH --output=/home/htc/snankani/benchmarking/logs/sunet-output-%j.out
#SBATCH --error=/home/htc/snankani/benchmarking/logs/sunet-error-%j.out

python sunet_script.py


