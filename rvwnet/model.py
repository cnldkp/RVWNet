import math

import torch
from torch import nn
from torch.nn import functional as F


class CircularConv2d(nn.Module):
    """2D convolution with wraparound padding across the azimuth axis."""

    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, bias=False):
        super().__init__()
        if isinstance(kernel_size, tuple):
            if kernel_size[0] != kernel_size[1]:
                raise ValueError("kernel_size must be an integer or a square tuple")
            kernel_size = kernel_size[0]
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.padding = dilation * (kernel_size // 2)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0,
            bias=bias,
        )

    def forward(self, inputs):
        if self.padding:
            if inputs.shape[-1] == 0:
                raise ValueError("range image width must be positive")
            columns = torch.arange(
                -self.padding,
                inputs.shape[-1] + self.padding,
                device=inputs.device,
            ).remainder(inputs.shape[-1])
            inputs = inputs.index_select(-1, columns)
            inputs = F.pad(inputs, (0, 0, self.padding, self.padding), mode="constant", value=0)
        return self.conv(inputs)


class _ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        groups = math.gcd(channels, 8)
        self.conv1 = CircularConv2d(channels, channels, dilation=dilation)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = CircularConv2d(channels, channels, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.activation = nn.GELU()

    def forward(self, inputs):
        residual = self.activation(self.norm1(self.conv1(inputs)))
        residual = self.norm2(self.conv2(residual))
        return self.activation(inputs + residual)


class RVWNet(nn.Module):
    """Range-view segmenter using geometric input channels and circular azimuth context.

    Inputs are [batch, channels, height, width] range-image tensors. The channel
    count depends on the selected observations (see :func:`build_range_features`).
    """

    def __init__(self, in_channels, num_classes, width=32, dilations=(1, 2, 4, 1)):
        super().__init__()
        if in_channels <= 0 or num_classes <= 0 or width <= 0:
            raise ValueError("in_channels, num_classes, and width must be positive")
        self.stem = nn.Sequential(
            CircularConv2d(in_channels, width),
            nn.GroupNorm(math.gcd(width, 8), width),
            nn.GELU(),
        )
        self.context = nn.Sequential(*(_ResidualBlock(width, dilation) for dilation in dilations))
        self.classifier = nn.Conv2d(width, num_classes, kernel_size=1)

    def forward(self, range_image):
        if range_image.ndim != 4:
            raise ValueError("range_image must have shape [batch, channels, height, width]")
        return self.classifier(self.context(self.stem(range_image)))
