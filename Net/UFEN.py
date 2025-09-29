import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
# from Net.resnet18 import RestNet18

class ChannelAttentionModul(nn.Module):  # 通道注意力模块
    def __init__(self, in_channel, r=0.5):  # channel为输入的维度, r为全连接层缩放比例->控制中间层个数
        super(ChannelAttentionModul, self).__init__()
        # 全局最大池化
        self.MaxPool = nn.AdaptiveMaxPool2d(1)

        self.fc_MaxPool = nn.Sequential(
            nn.Linear(in_channel, int(in_channel * r)),  # int(channel * r)取整数, 中间层神经元数至少为1, 如有必要可设为向上取整
            nn.ReLU(),
            nn.Linear(int(in_channel * r), in_channel),
            nn.Sigmoid(),
        )

        # 全局均值池化
        self.AvgPool = nn.AdaptiveAvgPool2d(1)

        self.fc_AvgPool = nn.Sequential(
            nn.Linear(in_channel, int(in_channel * r)),  # int(channel * r)取整数, 中间层神经元数至少为1, 如有必要可设为向上取整
            nn.ReLU(),
            nn.Linear(int(in_channel * r), in_channel),
            nn.Sigmoid(),
        )

        # 激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 1.最大池化分支
        max_branch = self.MaxPool(x)
        # 送入MLP全连接神经网络, 得到权重
        max_in = max_branch.view(max_branch.size(0), -1)
        max_weight = self.fc_MaxPool(max_in)

        # 2.全局池化分支
        avg_branch = self.AvgPool(x)
        # 送入MLP全连接神经网络, 得到权重
        avg_in = avg_branch.view(avg_branch.size(0), -1)
        avg_weight = self.fc_AvgPool(avg_in)

        # MaxPool + AvgPool 激活后得到权重weight
        weight = max_weight + avg_weight
        weight = self.sigmoid(weight)

        # 将维度为b, c的weight, reshape成b, c, 1, 1 与 输入x 相乘
        h, w = weight.shape
        # 通道注意力Mc
        Mc = torch.reshape(weight, (h, w, 1, 1))

        # 乘积获得结果
        x = Mc * x

        return x


class SpatialAttentionModul(nn.Module):  # 空间注意力模块
    def __init__(self):
        super(SpatialAttentionModul, self).__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x维度为 [N, C, H, W] 沿着维度C进行操作, 所以dim=1, 结果为[N, H, W]
        MaxPool = torch.max(x, dim=1).values  # torch.max 返回的是索引和value， 要用.values去访问值才行！
        AvgPool = torch.mean(x, dim=1)

        # 增加维度, 变成 [N, 1, H, W]
        MaxPool = torch.unsqueeze(MaxPool, dim=1)
        AvgPool = torch.unsqueeze(AvgPool, dim=1)

        # 维度拼接 [N, 2, H, W]
        x_cat = torch.cat((MaxPool, AvgPool), dim=1)  # 获得特征图

        # 卷积操作得到空间注意力结果
        x_out = self.conv(x_cat)
        Ms = self.sigmoid(x_out)

        # 与原图通道进行乘积
        # x = Ms * x

        return Ms


class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        # self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, C, width, height = x.size()
        # Generate query, key and value
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)
        proj_value = self.value_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)

        # Compute attention map
        energy = torch.matmul(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        # print(attention.shape)

        # Compute weighted value
        out = torch.matmul( attention,proj_value).permute(0, 2, 1)
        out = out.view(batch_size, C, width, height)

        # Compute the final output

        return out


class AttentionPoolUpsample(nn.Module):
    def __init__(self, in_channels, pool_size=32):
        super(AttentionPoolUpsample, self).__init__()
        self.pool_size = pool_size
        self.self_attention = SelfAttention(in_channels)
        self.upsample = nn.Upsample(scale_factor=pool_size, mode='bilinear',
                                    align_corners=True)  # Upsampling back to original resolution
        self.cov1x1 = nn.Conv2d(in_channels=in_channels,out_channels=1,kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch_size, C, H, W = x.size()
        # Calculate adaptive pooling size
        pool_h, pool_w = H // self.pool_size, W // self.pool_size
        if pool_h < 1 or pool_w < 1:
            raise ValueError("Input size is too small for the specified pool size")

        # Pooling
        pooled = F.adaptive_avg_pool2d(x, (pool_h, pool_w))
        # Apply self-attention
        attention_out = self.self_attention(pooled)
        # Upsample to original resolution
        upsampled = self.sigmoid(self.cov1x1(F.interpolate(attention_out, size=(H, W), mode='bilinear', align_corners=True)))
        # Compute the weight map

        return upsampled

if __name__ == '__main__':
    a = torch.rand((2,32,512,512))
    model = AttentionPoolUpsample(32)
    b = model(a)
    total = sum([param.nelement() for param in model.parameters()])
    print(b.shape)
    print("Number of parameters: %.6fM" % (total / 1e6))