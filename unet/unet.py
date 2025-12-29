"""
U-Net build from separate encoder and decoder, enabling us to
combine invertible and non-invertible layers
"""

from dataclasses import dataclass
from typing import List, Type
from torch import nn
import torch
from torch.nn.modules.linear import Identity
from .invertible import (
    InvBlock,
    InvertibleDownsampling2D,
    InvertibleUpsampling2D,
    ZeroConcat,
)
from .non_invertible import NonInvBlock, NonInvDown, NonInvUp, MaxPool2d
from .layers import UpLayerWoConcat, UpLayer, Decoder, EncoderV2
from .util import DWTMultiDownsample, DWTMultiUpsample, stacked_block
from functools import partial
import pdb


@dataclass(frozen=True)
class UNetConfig:
    """
    Configuration for UNet, also provides typical architectures
    """

    architecture: List[int]
    name: str

    encoder_block: Type
    decoder_block: Type

    down_sample: Type
    up_sample: Type

    conv_expand: Type

    @classmethod
    def non_invertible(cls, architecture: List[int]):
        """Returns config for non-invertible U-Net"""
        return cls(
            name="standard",
            architecture=architecture,
            encoder_block=NonInvBlock,
            decoder_block=NonInvBlock,
            down_sample=MaxPool2d,
            up_sample=NonInvUp,
            conv_expand=nn.Conv2d,
        )

    @classmethod
    def chimeric(cls, architecture: List[int]):
        """Returns config for U-Net with non-invertible encoder and invertible decoder"""
        return cls(
            name="chimeric",
            architecture=architecture,
            encoder_block=NonInvBlock,
            decoder_block=InvBlock,
            down_sample=NonInvDown,
            up_sample=InvertibleUpsampling2D,
            conv_expand=nn.Conv2d,
        )


class UNet(nn.Module):
    """
    U-Net with adaptable architecture.
    """

    def __init__(
        self,
        architecture: UNetConfig,
        out_classes: int,
        in_channels: int,
        k_size: int = 3,
        dwt: bool = True,
        boost: int = None,
        reorder_dwt: bool = True,
        use_classic_forward: bool = False,
        zero_out: list = None,
        act_swap_mode: str = None,
        value: int = None,
        relu_skips: bool = False,
    ):
        super(UNet, self).__init__()

        self.architecture = architecture.architecture
        self.use_classic_forward = use_classic_forward
        self.label = architecture.name
        self.dwt = dwt
        
        if dwt:
            
            if architecture.name == "standard":
                print(architecture.name)
                self.up_expand = nn.Conv2d(
                     out_classes, 4 * out_classes, k_size, padding=k_size // 2
                )
                self.down_contract = nn.Conv2d(
                     4 * out_classes, out_classes, k_size, padding=k_size // 2
                )

                
            if architecture.name == "chimeric":
                print(architecture.name)
                self.up_expand = nn.Conv2d(
                     out_classes, 4 * out_classes, k_size, padding=k_size // 2, stride = 2
                )
                #self.down_contract = nn.Conv2d(4 * out_classes, out_classes, k_size, padding=k_size // 2)
                self.down_contract = DWTMultiDownsample(reorder = True)
                
            start_channels: int = 4 * out_classes
            
        else:
            self.up_expand = nn.Identity()
            self.down_contract = nn.Identity()
            start_channels: int = out_classes

        # inchannels must match outchannels for architectures with inv components
        if in_channels != out_classes:
            self.conv_expand = architecture.conv_expand(
                in_channels, out_classes, k_size, padding=k_size // 2
            )
        else:
            self.conv_expand = nn.Identity()

        self.encoder = EncoderV2(
            channels=start_channels,
            architecture=self.architecture,
            block_op=architecture.encoder_block,
            down_op=architecture.down_sample,
            k_size=k_size,
            boost=boost,
            zero_out=zero_out,
            act_swap_mode=act_swap_mode,
            value=value,
            relu_skips=relu_skips,
        )

        self.decoder = Decoder(
            start_channels,
            self.architecture,
            block_op=architecture.decoder_block,
            up_op=architecture.up_sample,
            k_size=k_size,
            out_classes=out_classes,
        )

        if not hasattr(self.decoder, "final"):
            self.outc = nn.Conv2d(
                in_channels=start_channels,
                out_channels=out_classes,
                kernel_size=1,
            )
        else:
            self.outc = None 

    def forward(self, x):
        x = self.conv_expand(x)
        #print("after conv expand:",x.shape)
        x = self.up_expand(x)
        #print("after up expand:", x.shape)

        if self.use_classic_forward and self.label == "standard":
            skip_connections = []

            #Encoder pass with skip collection
            for layer in self.encoder.layers:
                x_out = layer(x)
                if isinstance(x_out, tuple):  # (output, skip) convention
                    x, skip = x_out
                    skip_connections.append(skip)
                else:
                    skip_connections.append(x_out)  # fallback if not tuple
            #print("encoder finished")
            # Decoder pass using skips in reverse order
            for i, layer in enumerate(self.decoder.layers):
                if len(skip_connections) > i:
                    skip = skip_connections[-(i + 1)]  # reverse order
                    x = layer(x, skip)
                else:
                    x = layer(x, None)

            
        elif self.use_classic_forward and self.label == "chimeric":
            skip_connections = []
            #Encoder pass with skip collection
            for layer in self.encoder.layers:
                    x_out = layer(x)
                    if isinstance(x_out, tuple):  # (output, skip)
                        x, skip = x_out
                        skip_connections.append(skip)
                        #print("skip", skip.shape)
                    else:
                        skip_connections.append(x_out)
                        x = x_out
            
            # Decoder pass using skips in reverse order
            for i, layer in enumerate(self.decoder.layers):
                    if len(skip_connections) > i:
                        skip = skip_connections[-(i + 1)]  # reverse order
                        x = layer(x, skip)
                        #print("skip decoder", skip.shape)

                    else:
                        x = layer(x, None)  # fallback if no skip
            
            #print("x shape", x.shape)
            x = self.down_contract(x)
            #print("x shape", x.shape)

        else:
            print("not using skip connection")
            x = self.encoder(x)
            print("after encoder:", x[0].shape)
            x = self.decoder(x)
            print("after decoder:", x[0].shape)
            x = self.down_contract(x)
            print("after down contract:", x[0].shape)
        return x 


    def iter_layer_inputs(self, x):
        yield x

        x = self.up_expand(x)
        yield x

        x = yield from self.encoder.iter_activations(x)
        x = yield from self.decoder.iter_activations(x)

        x = self.down(x)
        yield x

    def iter_skip_fw(self, x):
        x = self.conv_expand(x)
        x = self.up_expand(x)
        x = yield from self.encoder.iter_skip_fw(x)
        return x

    def inverse(self, x):
        x = self.down_contract.inverse(x)
        x = self.decoder.inverse(x)

        x = self.encoder.inverse(x)
        x = self.up_expand.inverse(x)
        return x

    def inverse_output(self, x):
        if not isinstance(self.down_contract, nn.Identity):
            x = self.down_contract.inverse(x)
        return self.decoder.iter_inv_activations(x)

    def pullback(self, x):
        if not isinstance(self.down_contract, nn.Identity):
            x = self.down_contract.inverse(x)
        return self.decoder.iter_inv_activations(x)