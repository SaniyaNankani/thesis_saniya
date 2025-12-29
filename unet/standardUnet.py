
from pandas.core import base
import torch
from torch import nn
from .layers import StandardUnetBlock
# from https://github.com/cetmann/iunets/blob/master/iunets/layers.py
class StandardUNet(nn.Module):
    def __init__(self,
                input_shape_or_channels,
                out_channel,
                architecture,
                base_filters=None,
                skip_connection=False,
                block_type=StandardUnetBlock,
                dim=2,
                zero_layer=[],
                k_size=3,
                zero_init=False,
                *args,
                **kwargs):
        super(StandardUNet, self).__init__()
        self.input_channels = input_shape_or_channels
        self.out_channels = out_channel
        if  base_filters is not None:
            self.base_filters = base_filters
        else:
            self.base_filters = out_channel
        
        self.architecture = architecture
        self.n_levels = len(self.architecture)
        self.dim = dim
        self.skip_connection = skip_connection
        self.block_type = block_type
        
        pool_ops = [nn.MaxPool1d, 
                    nn.MaxPool2d, 
                    nn.MaxPool3d]
        pool_op = pool_ops[dim-1]
        

        upsampling_ops = [nn.ConvTranspose1d,
                          nn.ConvTranspose2d,
                          nn.ConvTranspose3d]
        upsampling_op = upsampling_ops[dim-1]


        
        self.module_L = nn.ModuleList()
        self.module_R = nn.ModuleList()
        self.downsampling_layers = nn.ModuleList()
        self.upsampling_layers = nn.ModuleList()
        
        
        # Left side of the U-Net
        for i in range(self.n_levels):
            self.module_L.append(nn.ModuleList())
            self.downsampling_layers.append(
                pool_op(kernel_size=2)
            )
            
            depth = architecture[i]    
                
            for j in range(depth):
                # first layer and first conv
                if i == 0 and j == 0:
                    in_channels = self.input_channels
                else:
                    in_channels = self.base_filters * (2**i)
                    
                # last one of each layer increase channels by factor of 2
                if j == depth-1:
                    out_channels = self.base_filters * (2**(i+1))
                else:
                    out_channels = self.base_filters * (2**i)

                    
                self.module_L[i].append(
                    self.block_type(self.dim, in_channels, out_channels, depth=1, k_size=k_size)
                )
                
        
        # Right side of the U-Net
        for i in range(self.n_levels-1):
            self.module_R.append(nn.ModuleList())
            depth = architecture[i]    
            for j in range(depth):
                if j == 0:
                    in_channels = 2*self.base_filters * (2**(i+1))
                else:
                    in_channels = self.base_filters * (2**(i+1))
                out_channels = self.base_filters * (2**(i+1))
                self.module_R[i].append(
                    self.block_type(self.dim, in_channels, out_channels, depth=1, k_size=k_size)
                )
            

            self.upsampling_layers.append(
                upsampling_op(self.base_filters * (2**(i+2)),
                              self.base_filters * (2**(i+1)),
                              kernel_size=2,
                              stride=2)
            )
        
        
        conv_ops = [nn.Conv1d,
                        nn.Conv2d,
                        nn.Conv3d]
        conv_op = conv_ops[self.dim-1]   
        self.output_layer = conv_op(self.base_filters * 2,
                                   self.out_channels,
                                   k_size,
                                   padding=1)


    def forward(self, input, *args, **kwargs):

        # FORWARD
        skip_inputs = []
        x = input
        
        # Left side
        for i in range(self.n_levels):
            #print(i)
            depth = self.architecture[i]
            #  Left side
            #print("len of modL", len(self.module_L[i]))
            for j in range(depth):
                #print(x.shape)
                x = self.module_L[i][j](x)
                #print(x.shape)
            # Downsampling L
            if i < self.n_levels - 1:
                skip_inputs.append(x)
                x = self.downsampling_layers[i](x)
            

        # Right side
        for i in range(self.n_levels - 2, -1, -1):
            depth = self.architecture[i]

            # Upsampling R
            x = self.upsampling_layers[i](x)
            y = skip_inputs.pop()
            x = torch.cat((x,y),dim=1)
            
            
            for j in range(depth):
                x = self.module_R[i][j](x)

        if self.skip_connection:
            x = self.output_layer(x) + input
            
        x = self.output_layer(x)

        return x


    def iter_skip_fw(self, x):
                # Left side
        print(x.shape)
        for i in range(self.n_levels):
            depth = self.architecture[i]
            #  Left side
            for j in range(depth):
                x = self.module_L[i][j](x)
                print(x.shape, "in rloop")

            # Downsampling L
            if i < self.n_levels - 1:
                yield x
                x = self.downsampling_layers[i](x)
