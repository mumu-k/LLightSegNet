import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

from Net.UFEN import SpatialAttentionModul, ChannelAttentionModul,AttentionPoolUpsample
from Net.Fourier_transform import Fourier_enhancement
import math
from datetime import datetime


class CSDN_Tem(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(CSDN_Tem, self).__init__()
        self.depth_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=in_ch
        )
        self.point_conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1
        )
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, input):
        out = self.depth_conv(input)
        out = self.bn(self.point_conv(out))
        return out


class enhance_net_nopool(nn.Module):

    def __init__(self,inchannel, scale_factor):
        super(enhance_net_nopool, self).__init__()

        self.relu = nn.ReLU(inplace=True)

        self.scale_factor = scale_factor
        self.downsample = nn.AdaptiveMaxPool2d((scale_factor,scale_factor))
        number_f = 32
        # self.sa = SpatialAttentionModul()
        self.ca = ChannelAttentionModul(2*number_f)
        # self.apu = AttentionPoolUpsample(number_f,1)
        # self.eca = eca_layer(number_f)

        self.e_conv1 = CSDN_Tem(inchannel, number_f)
        self.e_conv2 = CSDN_Tem(number_f, number_f)
        self.e_conv3 = CSDN_Tem(number_f, number_f)
        self.e_conv4 = CSDN_Tem(number_f, number_f)
        self.e_conv5 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv6 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv7 = CSDN_Tem(number_f * 2, 3)

        # self.cov1x1 = nn.Conv2d(in_channels=number_f,out_channels=128,kernel_size=1,stride=1)

        # self.softmax = nn.Softmax(dim=1)


    def enhance(self, x, x_r):

        enhance_image = x + x_r*torch.sin(x)

        return enhance_image

    def forward(self, x):
        if self.scale_factor == 1:
            x_down = x
        else:
            # x_down = F.interpolate(x, scale_factor=1 / self.scale_factor, mode='bilinear')
            x_down = F.interpolate(x, scale_factor=1 / self.scale_factor, mode='bilinear')

        x1 = self.relu(self.e_conv1(x_down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x7 = self.relu(self.e_conv7(self.ca(torch.cat([x1, x6], 1))))
        # x7 = self.e_conv7(self.ca(torch.cat([x1, x6], 1)))
        x_r = F.sigmoid(x7)

        enhance_image = self.enhance(x_down, x_r)

        # enhance_image =x*(1+x_r)
        # print(datetime.now()-star)

        return enhance_image


class eca_layer(nn.Module):
    """Constructs a ECA module.
    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """

    def __init__(self, channel, gamma=2, b=1):
        super(eca_layer, self).__init__()
        t = int(abs((math.log(channel, 2) + b) / gamma))
        # t = int(abs(channel/4+b)/gamma)
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)





if __name__ == '__main__':
    a = torch.rand((2, 3, 512, 512))
    # b,c = torch.split(a,3,dim=1)
    # print(b.shape,c.shape)

    model = enhance_net_nopool(3,1)
    c = model(a)
    print(c.shape)
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameters: %.6fM" % (total / 1e6))

    # a = torch.range(1,4,1).reshape([2,2])
    # b = torch.ones([2,2])*2
    # print(torch.pow(b,a))
    # print(a)