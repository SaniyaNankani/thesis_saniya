import os
import sys
import json
from datetime import datetime
import torch
from typing import List
import numpy as np
from torch.utils.data import  DataLoader
from prettytable import PrettyTable


# dataloaders
from dataloaders.stanford.loader_stanford import StanfordDataset
from dataloaders.braintumour.bt_loader import BrainTumourDataset
from dataloaders.CsawS.loader import CsawSDataset
from dataloaders.vocalfolds.loader import VocalFoldsDataset 
from dataloaders.cellSeg.cell_loader import CellSegDataset
from dataloaders.cityshapes.city_loader import CityShapesDataset
from dataloaders.toydata.toy_loader import ToyDataset
from dataloaders.knees.knee_loader import KneeDataset
from dataloaders.gapfilling.gap_loader import GapFillingDataset


def print_model_parameters(model):
    table = PrettyTable(["Modules", "Parameters Shape (OxIxDims)", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: continue
        param = parameter.numel()
        param_shape = parameter.shape
        table.add_row([name, param_shape, param])
        total_params+=param
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params
    

def create_dir_structure(run_dir):
    if not os.path.exists(run_dir):
        os.mkdir(run_dir)
        print('... created run directory')
    # create dir in results for plots
    if not os.path.exists(run_dir):
        os.mkdir(run_dir)
    if not os.path.exists(run_dir + "/plots"):
        os.mkdir(run_dir + "/plots")
    # create dir in results for model state dicts
    if not os.path.exists(run_dir + "/models"):
        os.mkdir(run_dir + "/models")
    # create dir in results for model state dicts
    if not os.path.exists(run_dir + "/samples"):
        os.mkdir(run_dir + "/samples")
    # create dir in results for data splits
    if not os.path.exists(run_dir + "/data"):
        os.mkdir(run_dir + "/data")
        
def open_config(path:str):
    print(path)
    try:
        with open(path, "r") as json_file:
            config = json.load(json_file)
        return config
    except FileNotFoundError:
        sys.exit("Error: Could not read ", path, "!")     
        
def load_config(args):
    """load config from terminal input

    Args:
        args ([type]): [description]

    Returns:
        [type]: [description]
    """
    if len(sys.argv) < 2:
        print("Warning: config filename not given as command line argument")
        sys.exit("Provide path to config with model parameters")
    else:
        config_filename = sys.argv[1]

    config = open_config(config_filename)
        
    print('#####################')
    print(json.dumps(config,sort_keys=True, indent=4))
    print('#####################')
    return config
        
def create_result_directory()-> dict:
    """[reads and returns config, creates experiment directory in results dir]

    Returns:
        [dict]: [config containing all information needed for training]
    """
        
    # read config
    config = load_config(sys.argv)
    
    # define device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Train on Torch device: {device}")

    # experiment directory name
    path_to_results, res_dir =  make_exp_name(config)
    # ../***RunName***
    if not os.path.exists(path_to_results):
        os.mkdir(path_to_results)
        print('... created /experiments directory')

    
    # set path to results for training and test outputs
    config['Dataset']['results_dir'] = res_dir
    # set device
    config['Training']['device'] = device
    
    create_dir_structure(run_dir=res_dir)
    
    # save config in experiment dir
    with open(res_dir + '/train.json', 'w') as fp:
        json.dump(config, fp,  ensure_ascii=False, indent=4)
        print('... saved config.json in run directory')
        
    return config

def get_dataset(config):
    
    
    DATASET = globals().get(config['Dataset']['name'])
    
    config['Dataset']['subset'] = 'train'
    train = DATASET(config)
    train_loader = DataLoader(train, batch_size=config['Training']['batch_size'], shuffle=True)
    config['Dataset']['subset'] = 'validation'
    val = DATASET(config)
    val_loader = DataLoader(val, batch_size=config['Training']['batch_size'], shuffle=True)
    config['Dataset']['subset'] = 'test'
    test = DATASET(config)
    test_loader = DataLoader(test, batch_size=1)
    return train_loader, val_loader, test_loader


def load_results(path:str, labels:List[str] = ['standard','invertible', 'chimeric']):
    results:dict = {label:torch.load(f'{path}/unet-results-{label}.torch',map_location=torch.device('cpu')) for label in labels}
    return results    
    
    
def sorted_paths(path_list:list):
        return np.array(sorted(path_list, key=lambda x:int(os.path.splitext(os.path.basename(x))[0])))
    
    
def make_exp_name(config: str):
    datetime_string = datetime.now().strftime('%Y-%m-%d-%H-%M')
    path_to_results = "/scratch/htc/kschulz/Benchmarking_Unets" + f"/results/{config['Dataset']['name_short']}"
    if not os.path.exists(path_to_results):
        os.mkdir(path_to_results)
        print('... created /experiments directory')
    if len(config['Training']['output_dir_prefix']) > 0:
        if config['Training']['output_dir_prefix'][-1] != '_':
            config['Training']['output_dir_prefix'] += '_'
        
    tag= f"{config['Training']['output_dir_prefix']}Ep-{config['Training']['epochs']}_Arch-{config['Network']['architecture'].replace(',','')}_K-{config['Network']['k_size']}_Ds-{config['Dataset']['name_short']}_Loss-{config['Network']['loss']}"
    RunName = f"/{tag}_{datetime_string}"
    
    # crate results directory
    res_dir = path_to_results + RunName
    
    return path_to_results, res_dir
    
    
