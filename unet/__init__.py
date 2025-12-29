""" Implements U-Net with pluggable layers and separate encoder/decoder """

import torch
import numpy as np
from .unet import UNetConfig, UNet
from losses.loss import softIoULoss
from .standardUnet import StandardUNet


def make_unet(
    architecture: UNetConfig,
    out_classes,
    in_channels,
    label,
    k_size,
    reorder,
    dwt,
    train=True,
    lr=1e-3,
    weight_decay=1e-4,
    pos_weight=None,
    device="cuda",
    loss='CE',
    exclude_void=False,
    boost=None,
    relu_skips:bool=False 
    
    
):
    """ Builds and returns U-Net and criterion and Adam optimizer """
    if label == "boobobo":
        if dwt and not boost:boost = in_channels*4
        unet = StandardUNet(in_channels, out_classes, architecture.architecture,
                                base_filters=boost, k_size=k_size).to(device)
    # for chimeric and invertible
    else:
        unet = UNet(architecture,out_classes,in_channels, 
                    k_size, dwt, boost,
                    reorder_dwt=reorder, relu_skips=relu_skips).to(device)
    

    if not train:
        return unet#

    if pos_weight is not None:
        pos_weight = torch.ones(len(pos_weight))/torch.Tensor([pos_weight])  
        print('POSW:', pos_weight)
    else:
        pos_weight =  torch.ones(out_classes)
    
    if loss =="BCE":
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(device)
          
    if loss == 'sIoU':
        criterion = softIoULoss(n_classes=out_classes, device=device, weight=pos_weight, exclude_void=exclude_void).to(device)
    if loss == 'CE':
        criterion = torch.nn.CrossEntropyLoss(reduction="sum", weight=pos_weight).to(device)

    
    optim = torch.optim.Adam(unet.parameters(), lr=lr, weight_decay=weight_decay)
    return unet, criterion, optim
