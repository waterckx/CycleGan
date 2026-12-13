import torch
import torch.nn as nn


def init_weights(net):
    """Adapted from pytorch-CycleGAN-and-pix2pix (normal init, std=0.02)."""
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (
            classname.find("Conv") != -1 or classname.find("Linear") != -1
        ):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find("BatchNorm2d") != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)


class ResnetBlock(nn.Module):
    """Single 256-channel residual block (no ReLU after second norm or skip add)."""

    def __init__(self):
        super().__init__()
        # Input: (256, 32, 32)
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),       # -> (256, 34, 34)
            nn.Conv2d(256, 256, 3),      # -> (256, 32, 32)
            nn.InstanceNorm2d(256),      # -> (256, 32, 32)
            nn.ReLU(True),               # -> (256, 32, 32)
            nn.ReflectionPad2d(1),       # -> (256, 34, 34)
            nn.Conv2d(256, 256, 3),      # -> (256, 32, 32)
            nn.InstanceNorm2d(256),      # -> (256, 32, 32)
        )

    def forward(self, x):
        return x + self.block(x)         # -> (256, 32, 32)


class Generator(nn.Module):
    """6-block ResNet Generator for 128x128 RGB images."""

    def __init__(self):
        super().__init__()
        # Input: (3, 128, 128)
        self.model = nn.Sequential(
            nn.ReflectionPad2d(3),                                                  # -> (3, 134, 134)
            nn.Conv2d(3, 64, 7, 1),                                                 # -> (64, 128, 128)
            nn.InstanceNorm2d(64),                                                  # -> (64, 128, 128)
            nn.ReLU(True),                                                          # -> (64, 128, 128)
            nn.Conv2d(64, 128, 3, 2, 1),                                            # -> (128, 64, 64)
            nn.InstanceNorm2d(128),                                                 # -> (128, 64, 64)
            nn.ReLU(True),                                                          # -> (128, 64, 64)
            nn.Conv2d(128, 256, 3, 2, 1),                                           # -> (256, 32, 32)
            nn.InstanceNorm2d(256),                                                 # -> (256, 32, 32)
            nn.ReLU(True),                                                          # -> (256, 32, 32)
            ResnetBlock(),                                                          # -> (256, 32, 32)
            ResnetBlock(),                                                          # -> (256, 32, 32)
            ResnetBlock(),                                                          # -> (256, 32, 32)
            ResnetBlock(),                                                          # -> (256, 32, 32)
            ResnetBlock(),                                                          # -> (256, 32, 32)
            ResnetBlock(),                                                          # -> (256, 32, 32)
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), # -> (128, 64, 64)
            nn.InstanceNorm2d(128),                                                 # -> (128, 64, 64)
            nn.ReLU(True),                                                          # -> (128, 64, 64)
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),  # -> (64, 128, 128)
            nn.InstanceNorm2d(64),                                                  # -> (64, 128, 128)
            nn.ReLU(True),                                                          # -> (64, 128, 128)
            nn.ReflectionPad2d(3),                                                  # -> (64, 134, 134)
            nn.Conv2d(64, 3, 7),                                                    # -> (3, 128, 128)
            nn.Tanh(),                                                              # -> (3, 128, 128)
        )

    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    """70x70 PatchGAN Discriminator: (B, 3, 128, 128) -> (B, 1, 14, 14)."""

    def __init__(self):
        super().__init__()
        # Input: (3, 128, 128)
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),      # -> (64, 64, 64)
            nn.LeakyReLU(0.2, True),                       # -> (64, 64, 64)
            nn.Conv2d(64, 128, 4, stride=2, padding=1),    # -> (128, 32, 32)
            nn.InstanceNorm2d(128),                        # -> (128, 32, 32)
            nn.LeakyReLU(0.2, True),                       # -> (128, 32, 32)
            nn.Conv2d(128, 256, 4, stride=2, padding=1),   # -> (256, 16, 16)
            nn.InstanceNorm2d(256),                        # -> (256, 16, 16)
            nn.LeakyReLU(0.2, True),                       # -> (256, 16, 16)
            nn.Conv2d(256, 512, 4, stride=1, padding=1),   # -> (512, 15, 15)
            nn.InstanceNorm2d(512),                        # -> (512, 15, 15)
            nn.LeakyReLU(0.2, True),                       # -> (512, 15, 15)
            nn.Conv2d(512, 1, 4, stride=1, padding=1),     # -> (1, 14, 14)
        )

    def forward(self, x):
        return self.model(x)
        


