""" U-Net with adaptable convolutional-/up-/down-sampling operations """

from torch import nn
import numpy as  np

from unet.non_invertible import MaxPool2d
from .util import stacked_block
from .iunet.layers import SplitChannels, ConcatenateChannels
from itertools import zip_longest
import torch
from .invertible import (
    InvBlock,
    InvertibleDownsampling2D,
    InvertibleUpsampling2D,
    ZeroConcat,
)

class DownLayer(nn.Module):
    """
    Layer in the encoding path

        convolutions -> split off skipped channels -> downsample
    """

    def __init__(self, in_channels, block_op, down_op, bidx):
        """
        Build encoding/downsampling layer
        :param block_op: Callable that takes channels and returns pytorch module
                         implementing a convolutional block
        :param down_op: Callable returning downsample operation
        """
        super(DownLayer, self).__init__()

        assert in_channels % 2 == 0, "in_channels must be multiple of 2"
        self.send_all = False
        self.in_channels: int = in_channels
        self.skip_channels: int = in_channels // 2
        
        if down_op == MaxPool2d and bidx == 0:
            self.out_channels = in_channels // 2
        else: 
            self.out_channels: int = in_channels * 2
            
        if down_op == MaxPool2d and bidx > 0:
             self.skip_channels: int = in_channels * 2
             
        else:
            self.skip_channels: int = in_channels // 2
            

        self.block = block_op(in_channels)
        self.split = SplitChannels(self.skip_channels)
        self.down = down_op(self.skip_channels)

    def forward(self, x):
        x = self.block(x)
        x_split, z = self.split(x)
        if not self.send_all:
            x = x_split
        x = self.down(x)
        return x, z

    def inverse(self, x, z):
        x = self.down.inverse(x)
        x = self.split.inverse(x, z)
        x = self.block.inverse(x)
        return x

    def iter_activations(self, x):
        for F in self.block:
            x = F(x)
            yield x

        x, z = self.split(x)
        x = self.down(x)
        yield x

        return x, z

class UpLayerWoConcat(nn.Module):
    def __init__(self, in_channels, block_op, up_op, k_size=None):
        """
        Build decoding/upsampling layer BUT without concatneating skip connection
        :param in_channels: must be multiple of 4
        :param block_op: Callable that takes channels and returns pytorch module
                         implementing a convolutional block
        :param up_op: Callable returning upsample operation
        """
        super(UpLayerWoConcat, self).__init__()

        assert in_channels % 4 == 0, "in_channels must be multiple of 4"

        self.in_channels = in_channels
        self.out_channels = in_channels // 4

        self.up = up_op(in_channels)
        #self.block = block_op(self.out_channels)
        if k_size is not None:
            self.block = block_op(self.out_channels, k_size)
        else:
            self.block = block_op(self.out_channels)
        
    def forward(self, x):
        x = self.up(x)
        x = self.block(x)
        return x

    def inverse(self, x):
        x = self.block.inverse(x)
        x = self.up.inverse(x)
        return x

    def iter_activations(self, x, z):
        x = self.up(x)
        yield x

        for F in self.block:
            x = F(x)
            yield x

        return x
    
    def iter_inv_activations(self, x):
        for F in self.block[::-1]:
            x = F.inverse(x)

        
        x = self.up.inverse(x)

        return x
    

class UpLayer(nn.Module):
    """
    Layer in the decoding path.

        upsample -> concat skipped channels -> convolutions
    """

    def __init__(self, in_channels, block_op, up_op, k_size=None):
        """
        Build decoding/upsampling layer
        :param in_channels: must be multiple of 4
        :param block_op: Callable that takes channels and returns pytorch module
                         implementing a convolutional block
        :param up_op: Callable returning upsample operation
        """
        super(UpLayer, self).__init__()

        assert in_channels % 4 == 0, "in_channels must be multiple of 4"

        self.in_channels = in_channels
        self.skip_channels = in_channels // 4
        self.out_channels = in_channels // 2

        self.up = up_op(in_channels)
        self.concat = ConcatenateChannels(self.skip_channels)
        #self.block = block_op(self.out_channels)
        # Pass k_size if block_op needs it
        if k_size is not None:
            self.block = block_op(self.out_channels, k_size)
        else:
            self.block = block_op(self.out_channels)

    def forward(self, x, z):
        x = self.up(x)
        x = self.concat(x, z)
        x = self.block(x)
        return x

    def inverse(self, x):
        x = self.block.inverse(x)
        x, z = self.concat.inverse(x)
        x = self.up.inverse(x)
        return x, z

    def iter_activations(self, x, z):
        x = self.up(x)
        yield x

        x = self.concat(x, z)
        for F in self.block:
            x = F(x)
            yield x

        return x
    
    def iter_inv_activations(self, x):
        for F in self.block[::-1]:
            x = F.inverse(x)

        x, z = self.concat.inverse(x)
        x = self.up.inverse(x)

        return x, z

class Encoder(nn.Module):
    """
    Encoder part of an U-Net.
    Produces list of Tensors in format always compatible to the Decoder
    using the same architecture.
    """

    def __init__(self, channels, architecture, block_op, down_op, k_size, boost):
        """
        Build U-Net encoder

        :param architecture: Conv. depths of each layer, passed as list of ints
                             E.g. [2, 2, 2] will have 3 layers with 2 convolutions each.
                             Must be same as corresponding Decoder.
        :param block_op: Callable that takes channels and returns pytorch module
                         implementing a convolutional block
        :param down_op: Callable returning downsample operation
        """
        super(Encoder, self).__init__()

        self.architecture = architecture
        self.depth = len(architecture) - 1

        # number of channels
        self.channels = channels
        # store out channels
        self.out_channels = []
        # store down channels
        self.down_channels = [channels]

        self.layers = nn.ModuleList()
        # for all but last
        for aidx,n_blocks in enumerate(architecture[:-1]):
            # for all but first layer
            if aidx > 0 and down_op == MaxPool2d:
                layer = DownLayer(
                    self.down_channels[-1],
                    block_op=stacked_block(block_op, n_blocks, k_size, increase_channels=True),
                    down_op=down_op,
                )
                
            else:
                layer = DownLayer(
                    self.down_channels[-1],
                    block_op=stacked_block(block_op, n_blocks, k_size),
                    down_op=down_op,
                )

            self.down_channels.append(layer.out_channels)
            self.out_channels.append(layer.skip_channels)
            self.layers.append(layer)
            

        self.last = stacked_block(block_op, architecture[-1],k_size,increase_channels=True)(self.down_channels[-1])
        # add new
        self.out_channels.append(self.down_channels[-1])

    def forward(self, x):
        codes = []

        for layer in self.layers:
            x, z = layer(x)
            # convolve here z
            codes.append(z)

        x = self.last(x)
        codes.append(x)
        return codes

    def inverse(self, codes):
        x, *codes = codes[::-1]
        x = self.last.inverse(x)

        for layer, z in zip(self.layers[::-1], codes):
            x = layer.inverse(x, z)

        return x
    
        

    def iter_activations(self, x):
        codes = []

        for layer in self.layers:
            x, z = yield from layer.iter_activations(x)
            codes.append(z)

        x = self.last(x)
        codes.append(x)
        yield x

        return codes

class EncoderV2(nn.Module):
    """
    Encoder part of an U-Net.
    Produces list of Tensors in format always compatible to the Decoder
    using the same architecture.
    """

    def __init__(self, channels:int , architecture, block_op, down_op, k_size: int, boost:int=None,
                 zero_out:list=[], act_swap_mode:str=None, value:int = 0, relu_skips:bool=False):
        """
        Build U-Net encoder

        :param architecture: Conv. depths of each layer, passed as list of ints
                             E.g. [2, 2, 2] will have 3 layers with 2 convolutions each.
                             Must be same as corresponding Decoder.
        :param block_op: Callable that takes channels and returns pytorch module
                         implementing a convolutional block
        :param down_op: Callable returning downsample operation
        """
        super().__init__()

        self.relu_skips:bool = relu_skips

        self.architecture = architecture
        self.depth = len(architecture) - 1
        
        # if boost is set boost channels and change channels to boosted size

        # number of channels
        self.channels = channels
        self.down_channels = [channels]
        
        
        # store out channels
        self.out_channels = []
        self.skip_channels = []
        self.boost = boost
        # has to be list for zip longest
        self.zero_out = zero_out if zero_out else [] 
        self.act_swap_mode = act_swap_mode
        self.value=value 
        # store down channels
        if type(boost) == int:
            print("boost = ", boost)
            assert boost > channels, "Channel boost has to be greater than in channels, out classes or 4*outclasses if dwt is set to true"
            assert boost % 2 == 0, "Boost Channels must be mutiple of 2"
            
            self.boost_channels =  nn.Conv2d(channels, boost, kernel_size=1)
            self.skip_channels = [channels//2]
            self.down_channels = [boost]
        
        # for colvolving out channels --> skip size == channels // 2 --> true channels* i // 2
        self.skip_layers = nn.ModuleList()

        self.layers = nn.ModuleList()
        # for all but last
        for bidx, n_blocks in enumerate(architecture[:-1]):
            if bidx > 0 and down_op == MaxPool2d:
                layer = DownLayer(
                    self.down_channels[-1],
                    block_op=stacked_block(block_op, n_blocks, k_size, increase_channels=True),
                    down_op=down_op,
                    bidx=bidx
                )
                
            else:
                layer = DownLayer(
                    self.down_channels[-1],
                    block_op=stacked_block(block_op, n_blocks, k_size),
                    down_op=down_op,
                    bidx=bidx
                )

            self.down_channels.append(layer.out_channels)
            self.out_channels.append(layer.skip_channels)
            
            if boost:
                self.skip_layers.append(nn.Conv2d(layer.skip_channels, self.skip_channels[-1], kernel_size=1))
                self.skip_channels.append(self.skip_channels[-1]*2)
            self.layers.append(layer)

        incr_ch = True if down_op==MaxPool2d else False
            
        self.last = stacked_block(block_op, architecture[-1],k_size, increase_channels=incr_ch)(self.down_channels[-1])
        
        if type(boost) == int:
            self.skip_channels.append(self.skip_channels[-1]*2)
            # add new
            self.revert_boost = nn.Conv2d(self.down_channels[-1], self.skip_channels[-1], kernel_size=1)

    def forward(self, x):
        codes = []
        #print(x.size())
        if type(self.boost) == int:
            x = self.boost_channels(x)
        #print(x.size())
        for layer, skip_layer, zero_layer in zip_longest(self.layers, self.skip_layers, self.zero_out):

            x, z = layer(x)
  

            # convolve here z if boosted
            if skip_layer is not None:
                z = skip_layer(z)
            
            if self.relu_skips:
                z[z<0] = 0
                
            # ANALYSERS
            # ... to set selected activations to 0
            if zero_layer is not None:
                #print(zero_layer)
                if zero_layer[0] == "all":
                    
                    print(f"set all to {self.value}")
                    z[:,:,...] = self.value
                elif self.act_swap_mode == "swap":
                    # BxCxHxW
                    n_acts = z.shape[1]
                    if len(zero_layer) == n_acts:
                        new_idx = zero_layer.copy()
                        np.random.shuffle(new_idx)
                        print(f"Shuffled layers {zero_layer} to {new_idx}")
                    else:
                        diff_acts = list(set(range(n_acts)) - set(zero_layer))
                        replace = True if len(zero_layer) > n_acts-len(zero_layer) else False
            
                            
                        new_idx = np.random.choice(diff_acts, len(zero_layer), replace=replace)
                        print(f"Swap layers {zero_layer} with {new_idx}")
                    z[:, zero_layer] = z[:, new_idx]
                    
                elif self.act_swap_mode == "threshold":
                    # clip layers
                    print("zero lyer", zero_layer)
                    print(f"clipped layers greater than {self.value} to 0")
                    print(f"{torch.sum(z)} before thresholding with max val {torch.max(z)}")
                    #z[torch.where(z[:,zero_layer] >= float(self.value))] = 0.0
          
                    z[:,zero_layer] *= (z < self.value)[:, zero_layer]


                    print(f"{torch.sum(z)} after thresholding with max val {torch.max(z)}")
                    
                                    
                elif self.act_swap_mode == "thresh_neg":
                    # clip layers
                    print("zero lyer", zero_layer)
                    print(f"clipped layers smaller than {self.value} to 0")
                    print(f"{torch.sum(z)} before thresholding with max val {torch.max(z)}")
                    #z[torch.where(z[:,zero_layer] >= float(self.value))] = 0.0
          
                    z[:,zero_layer] *= (z > self.value)[:, zero_layer]


                    print(f"{torch.sum(z)} after thresholding with max val {torch.max(z)}")

                elif self.act_swap_mode == "2side_clip":
                    print("zero lyer", zero_layer)
                    print(f"clipped layers greater than {self.value} or smaller than -{self.value} to 0")
                    print(f"{torch.sum(z)} before thresholding with max val {torch.max(z)}")
                    #z[torch.where(z[:,zero_layer] >= float(self.value))] = 0.0
          
                    z[:,zero_layer] *= (z < self.value)[:, zero_layer]
                    z[:,zero_layer] *= (z > -self.value)[:, zero_layer]
                    
                    print(f"{torch.sum(z)} after thresholding with max val {torch.max(z)}")


                    
                    
                elif self.act_swap_mode == "replace":
                    print(f"replaced   by {self.value}", zero_layer)
                    z[:, zero_layer] = self.value
                           
            codes.append(z)
            
        x = self.last(x)
        # if channels were boosted revert boost 
        if self.boost:
            x = self.revert_boost(x)
     

        codes.append(x)
        
        return codes

    def inverse(self, codes):
        x, *codes = codes[::-1]
        x = self.last.inverse(x)

        for layer, z in zip(self.layers[::-1], codes):
            x = layer.inverse(x, z)

        return x
    
        

    def iter_skip_fw(self, x):
        if self.boost:
            x = self.boost_channels(x)
        for layer, skip_layer, zero_layer in zip_longest(self.layers, self.skip_layers, self.zero_out):
            x, z = layer(x)
            # convolve here z if boosted
            if self.boost:
                z = skip_layer(z)
            # set selected activations to 0
            if self.zero_out:
  
                with torch.no_grad():
                    z[:,zero_layer] = 0

            yield z
            
        
    def iter_activations(self, x):
        codes = []

        for layer in self.layers:
            x, z = yield from layer.iter_activations(x)
            codes.append(z)

        x = self.last(x)
        codes.append(x)
        yield x

        return codes

class Decoder(nn.Module):
    """
    Decoder part of a U-Net.
    Accepts codes from the Encoder and transforms back to image.
    """

    def __init__(self, channels, architecture, block_op, up_op, k_size, out_classes):
        super(Decoder, self).__init__()

        self.architecture = architecture
        self.depth = len(architecture) - 1
        self._reverse_arch = architecture[-2::-1]  # reverse architecture and remove bottom layer

        self.channels = channels
        in_channels = channels * 2 ** self.depth
        self._rev_in_channels = [in_channels]
        self.up_channels = [in_channels]

        self.layers = nn.ModuleList()

        for n_blocks in self._reverse_arch:
            # Wrap block_op with k_size using partial only if needed
            if up_op == InvertibleUpsampling2D:
                # For invertible blocks, use stacked_block without passing k_size again
                stacked = stacked_block(block_op, n_blocks, k_size=k_size)
                layer = UpLayer(
                    self.up_channels[-1],
                    block_op=stacked,
                    up_op=up_op                )
                self._rev_in_channels.append(0)
            else:
                # For standard blocks
                stacked = stacked_block(block_op, n_blocks, k_size=k_size)
                layer = UpLayer(
                    self.up_channels[-1],
                    block_op=stacked,
                    up_op=up_op                )
                self._rev_in_channels.append(layer.skip_channels)

            self.up_channels.append(layer.out_channels)
            self.layers.append(layer)

        # Final 1x1 conv to expand to output channels
        self.final = nn.Conv2d(self.up_channels[-1], 4 * out_classes, kernel_size=1)

        # Reverse in_channels for consistency with encoder
        self.in_channels = self._rev_in_channels[::-1]

    def forward(self, codes):
        x, *codes = codes[::-1]

        for layer, z in zip(self.layers, codes):
            x = layer(x, z)

        return x

    def inverse(self, x):
        codes = []

        for layer in self.layers[::-1]:
            x, z = layer.inverse(x)
            codes.append(z)

        codes.append(x)
        return codes

    def iter_activations(self, codes):
        x, *codes = codes[::-1]

        for layer, z in zip(self.layers, codes):
            x = layer.iter_activations(x, z)

        return x

    def iter_inv_activations(self, x):
        codes = []

        for layer in self.layers[::-1]:
            x, z = layer.iter_inv_activations(x)
            codes.append(z)

        return codes

    
class StandardUnetBlock(nn.Module):
    def __init__(self,
                 dim,
                 num_in_channels,
                 num_out_channels,
                 depth=1,
                 k_size=3,
                 zero_init=False,
                 normalization="group",
                 **kwargs):
        super(StandardUnetBlock, self).__init__()

        conv_op = [nn.Conv1d, nn.Conv2d, nn.Conv3d][dim - 1]

        self.seq = nn.ModuleList()
        self.num_in_channels = num_in_channels
        self.num_out_channels = num_out_channels

        for i in range(depth):

            current_in_channels = max(num_in_channels, num_out_channels)
            current_out_channels = max(num_in_channels, num_out_channels)
            if i == 0:
                current_in_channels = num_in_channels
            if i == depth-1:
                current_out_channels = num_out_channels

            self.seq.append(
                conv_op(
                    current_in_channels,
                    current_out_channels,
                    kernel_size=k_size,
                    padding=k_size//2,
                    bias=True))
            
            if normalization == "instance":
                norm_op = [nn.InstanceNorm1d,
                           nn.InstanceNorm2d,
                           nn.InstanceNorm3d][dim - 1]
                self.seq.append(norm_op(current_out_channels, affine=True))

            elif normalization == "group":
                norm_val = current_out_channels // 2 if current_out_channels%2 == 0 else 1
                self.seq.append(
                    nn.GroupNorm(max(1, (norm_val)), current_out_channels, eps=1e-3)
                )

            elif normalization == "batch":
                norm_op = [nn.BatchNorm1d,
                           nn.BatchNorm2d,
                           nn.BatchNorm3d][dim - 1]
                self.seq.append(norm_op(current_out_channels, eps=1e-3))

            else:
                print("No normalization specified.")

            self.seq.append(nn.LeakyReLU(inplace=True))


        # Initialize the block as the zero transform, such that the coupling
        # becomes the coupling becomes an identity transform (up to permutation
        # of channels)
        if zero_init:
            nn.init.zeros_(self.seq[-1].weight)
            nn.init.zeros_(self.seq[-1].bias)

        self.F = nn.Sequential(*self.seq)
        del self.seq

    def forward(self, x):
        x = self.F(x)
        return x
