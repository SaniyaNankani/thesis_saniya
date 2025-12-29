#!/usr/bin/env python3

"""
Example demonstrating the unet package
"""

import numpy as np
from numpy.lib.arraysetops import isin
import torch

from unet import make_unet, UNetConfig
from training import training_loop, test_unet
from utils import create_result_directory, get_dataset,print_model_parameters
from evaluation.evaluate import evaluate, class_distribution, get_posW, count_model_parameters
from visualization.visualize_results import semantic_overlay, output_to_heatmap, stack_results



def train_unet(
    architecture,
    label,
    patience,
    train_loader,
    val_loader,
    test_loader,
    in_channel,
    device,
    dwt,
    reorder,
    loss,
    boost,
    exclude_void,
    k_size,
    out_classes,
    pos_weight=None,
    epochs=None,
    path_out="",
    rand_idx_to_save=None,
    n_checkpoints:int= None,
    learning_rate=1e-3,
    relu_skips:bool=False ,    
):
    """ Train U-Net with specified parameters """
    unet, criterion, optim = make_unet(
        architecture,
        pos_weight=pos_weight,
        device=device,
        out_classes=out_classes,
        in_channels=in_channel,
        lr=learning_rate,
        label=label,
        loss=loss,
        k_size=k_size,
        dwt=dwt,
        boost=boost,
        exclude_void=exclude_void,
        reorder=reorder,
        relu_skips=relu_skips 
    )
    t = torch.cuda.get_device_properties(0).total_memory
    
    a = torch.cuda.memory_allocated(0)
    
    print(f"# of traninable params for {label} unet: {count_model_parameters(unet)}")
    print_model_parameters(unet)
    print('start training')
    print("MEMORY")
    print(f"{a} used of {t}")
    
    
    

    
    reduction = 'mean' if loss == "sIoU" else 'sum'
    train_results = training_loop(
        patience=patience,
        epochs=epochs,
        model=unet,
        criterion=criterion,
        optim=optim,
        train_loader=train_loader,
        val_loader=val_loader,
        verbose=True,
        label=label,
        test_loader=test_loader,
        rand_idx_to_save=rand_idx_to_save,
        device=device,
        n_checkpoints=n_checkpoints,
        path_out=path_out,
        n_classes=out_classes,
        reduction=reduction
        
    )
    test_results = test_unet(unet, criterion, test_loader, path_out, device, label, out_classes, rand_idx_to_save, exclude_void)

    results = {
        "label": label,
        "architecture": architecture,
        "unet": unet.state_dict(),
        "train": train_results,
        "test": test_results,
    }
    
    torch.save(results, f"{path_out}/models/unet-results-{label}.torch")
    

def main():
    """ Main """
    
    config = create_result_directory()
    
    architecture = [int(depth) for depth in config['Network']['architecture'].split(",")]

    train_loader, val_loader, test_loader = get_dataset(config)

    print("...Dataset loaded")
    print(architecture)
    config_models = {
        "chimMax":UNetConfig.chimMax(architecture), 
        #"chimMax":UNetConfig.chimMax(architecture), 
        "standard": UNetConfig.non_invertible(architecture),
        "invertible": UNetConfig.invertible([element * 2 for element in architecture]),
        #"chimMax":UNetConfig.chimMax(architecture),        
    }

    model_names = list(config_models.keys())
    pos_weight = get_posW(config)
    
    
        
    # get idxs ofsaved in test routine
    n_samples_to_save = 25
    # take first ... samples to save from test set
    rand_idx_to_save = np.arange(n_samples_to_save)
    # take random ... samples to save fromt test set
    #np.random.choice(range(len(test_loader.dataset)), n_samples_to_save)

        
    for label, arch in config_models.items():
        print(label)
        train_unet(
            architecture=arch,
            label=label,
            patience=config['Network']['patience'],
            epochs=config['Training']['epochs'],
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            pos_weight=pos_weight,
            device=config['Training']['device'],
            path_out=config['Dataset']['results_dir'],
            out_classes=config['Dataset']['out_classes'],
            in_channel=config['Dataset']['in_channel'],
            rand_idx_to_save= rand_idx_to_save,
            n_checkpoints=config['Training']['n_checkpoints'],
            learning_rate=config['Training']['learning_rate'],
            loss=config['Network']['loss'],
            k_size=config['Network']['k_size'],
            dwt=config['Network']['dwt'],
            boost = config['Network']['boost'],
            exclude_void=config["Dataset"]["exclude_void"],
            reorder = config['Network']['reorder_dwt'],
            relu_skips = config['Network']['relu_skips']
        )
        torch.cuda.empty_cache()
        
    # plot train jacc and train pixel acc  and save test metrics
    evaluate(config['Dataset']['results_dir'],
             model_names)
    
    
    #save evaluation imgs
    semantic_overlay(config['Dataset']['results_dir'],
                     config['Dataset']['class_colors'],
                     config['Dataset']['class_names'], 
                     model_names)
    # 
    output_to_heatmap(config['Dataset']['results_dir'],
                      colors=config['Dataset']['class_colors'], 
                      mode='entropy',
                      architectures=model_names)
    
    stack_results(config['Dataset']['results_dir'])
    




if __name__ == "__main__":
    main()
