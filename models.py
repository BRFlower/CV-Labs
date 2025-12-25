import torch
import torch.nn as nn
import torch.nn.functional as F

class VGG(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # 1. define multiple convolution and downsampling layers
        # 2. define full-connected layer to classify

        def conv_bn(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),   # ⭐ 添加 BN
                nn.ReLU(inplace=True)
            )

        self.features = nn.Sequential(
            # Block 1
            conv_bn(3, 64),
            conv_bn(64, 64),
            nn.MaxPool2d(2, 2),  # 32 → 16

            # Block 2
            conv_bn(64, 128),
            conv_bn(128, 128),
            nn.MaxPool2d(2, 2),  # 16 → 8

            # Block 3
            conv_bn(128, 256),
            conv_bn(256, 256),
            conv_bn(256, 256),
            nn.MaxPool2d(2, 2),  # 8 → 4

            # Block 4
            conv_bn(256, 512),
            conv_bn(512, 512),
            conv_bn(512, 512),
            nn.MaxPool2d(2, 2),  # 4 → 2

            # Block 5
            conv_bn(512, 512),
            conv_bn(512, 512),
            conv_bn(512, 512),
            nn.MaxPool2d(2, 2),  # 2 → 1
        )

        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(0.5),

            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(0.5),

            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        # x: input image, shape: [B * C * H* W]
        # extract features
        # classification
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

class ResBlock(nn.Module):
    ''' residual block'''
    def __init__(self, in_channel, out_channel, stride):
        super().__init__()
        '''
        in_channel: number of channels in the input image.
        out_channel: number of channels produced by the convolution.
        stride: stride of the convolution.
        '''
        # 1. define double convolution
             # convolution
             # batch normalization
             # activate function
             # ......
        self.block = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
        )
        self.ReLU = nn.ReLU(inplace = True)
        # 2. if in_channel != out_channel or stride != 1, deifine 1x1 convolution layer to change the channel or size.
        if in_channel != out_channel or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channel)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)
        # Note: we are going to implement 'Basic residual block' by above steps, you can also implement 'Bottleneck Residual block'

    def forward(self, x: torch.Tensor):
        x1 = self.block(x)
        out = self.relu(x1 + self.shortcut(x))
        # x: input image, shape: [B * C * H* W]
        # 1. convolve the input
        # 2. if in_channel != out_channel or stride != 1, change the channel or size of 'x' using 1x1 convolution.
        # 3. Add the output of the convolution and the original data (or from 2.)
        # 4. relu
        return out


class ResNet(nn.Module):
    '''residual network'''
    def __init__(self, block=ResBlock, num_blocks=[2,2,2,2], num_classes=10):
        super().__init__()
        # 1. define convolution layer to process raw RGB image
        # 2. define multiple residual blocks
        # 3. define full-connected layer to classify
        self.conv0 = nn.Conv2d(3, 64, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn0 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Stages
        self.layer1 = self._make_layer(block, 64, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 64, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 128, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 256, 512, num_blocks[3], stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, in_channel, out_channel, num_blocks, stride):
        layers = []
        layers.append(block(in_channel, out_channel, stride))
        self.in_channel = out_channel
        for _ in range(1, num_blocks):
            layers.append(block(out_channel, out_channel, stride=1))
        return nn.Sequential(*layers)
    def forward(self, x: torch.Tensor):
        # x: input image, shape: [B * C * H* W]
        # extract features
        # classification
        x = self.conv0(x)
        x = self.relu(self.bn0(x))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x)
        out = self.fc(x.view(x.size(0), -1))
        return out
    

class ResNextBlock(nn.Module):
    '''ResNext block'''
    def __init__(self, in_channel, out_channel, bottle_neck, group, stride):
        super().__init__()
        # in_channel: number of channels in the input image
        # out_channel: number of channels produced by the convolution
        # bottle_neck: int, bottleneck= out_channel / hidden_channel 
        # group: number of blocked connections from input channels to output channels
        # stride: stride of the convolution.

        # 1. define convolution
             # 1x1 convolution
             # batch normalization
             # activate function
             # 3x3 convolution
             # ......
             # 1x1 convolution
             # ......
        # 1x1 卷积，降低维度，确保输入通道数合适
        self.conv1 = nn.Conv2d(in_channel, bottle_neck * group, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottle_neck * group)
        self.relu = nn.ReLU(inplace=True)

        # 3x3 分组卷积
        self.conv2 = nn.Conv2d(bottle_neck * group, bottle_neck * group, kernel_size=3, stride=stride, padding=1,
                               groups=group, bias=False)  # groups=cardinality
        self.bn2 = nn.BatchNorm2d(bottle_neck * group)

        # 1x1 卷积，恢复通道数
        self.conv3 = nn.Conv2d(bottle_neck * group, out_channel, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channel)
        
        # 2. if in_channel != out_channel or stride != 1, deifine 1x1 convolution layer to change the channel or size.
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channel != out_channel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channel)
            )
    def forward(self, x: torch.Tensor):
        # x: input image, shape: [B * C * H* W]
        # 1. convolve the input
        # 2. if in_channel != out_channel or stride != 1, change the channel or size of 'x' using 1x1 convolution.
        # 3. Add the output of the convolution and the original data (or from 2.)
        # 4. relu
        residual = self.shortcut(x)  # shortcut 路径

        out = self.relu(self.bn1(self.conv1(x)))  # 1x1 卷积
        out = self.relu(self.bn2(self.conv2(out)))  # 3x3 分组卷积
        out = self.bn3(self.conv3(out))  # 1x1 卷积

        out += residual  # 添加残差
        out = self.relu(out)
        return out

class ResNext(nn.Module):
    def __init__(self, block=ResNextBlock, num_blocks=[2,2,2,2], num_classes=10, bottle_neck=8, group=32):
        super().__init__()
        # 1. define convolution layer to process raw RGB image
        # 2. define multiple residual blocks
        # 3. define full-connected layer to classify
        self.conv0 = nn.Conv2d(3, 64, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn0 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Stages
        self.layer1 = self._make_layer(block, 64, 64, bottle_neck, group, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 64, 128, bottle_neck, group, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 128, 256, bottle_neck, group, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 256, 512, bottle_neck, group, num_blocks[3], stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)
    def _make_layer(self, block, in_channel, out_channel, bottle_neck, group, num_blocks, stride):
        layers = []
        # Add the first block with stride
        layers.append(block(in_channel, out_channel, bottle_neck, group, stride))
        self.in_channel = out_channel
        # Add the remaining blocks with stride = 1
        for _ in range(1, num_blocks):
            layers.append(block(out_channel, out_channel, bottle_neck, group, stride=1))
        return nn.Sequential(*layers)
    def forward(self, x: torch.Tensor):
        # x: input image, shape: [B * C * H* W]
        # extract features
        # classification

        x = self.conv0(x)
        x = self.relu(self.bn0(x))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.pool(x)
        out = self.fc(x.view(x.size(0), -1))
        return out