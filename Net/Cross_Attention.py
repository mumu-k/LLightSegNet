import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from Net.Hilbert import hilbert_reduce,hilbert_to_image


class Cro_Attention5(nn.Module):
    def __init__(self,l_channel,h_channel):
        super(Cro_Attention5, self).__init__()

        self.y_k = nn.Conv2d(in_channels=h_channel,out_channels=l_channel*4,kernel_size=1)
        self.x_q = nn.Conv2d(in_channels=l_channel,out_channels=l_channel,kernel_size=1)
        self.y_v = nn.Conv2d(in_channels=h_channel,out_channels=l_channel*4,kernel_size=1)
        self.softmax = nn.Softmax(-1)
        self.sigmiod = nn.Sigmoid()

        self.cov1x1 = nn.Conv2d(in_channels=l_channel*4,out_channels=h_channel,kernel_size=1)

    def forward(self, x,y):
        x_b,x_c,x_h,x_w = x.shape
        y_b,y_c,y_h,y_w = y.shape

        order_x = int(np.log2(x_h * x_w) // 2)
        order_y = int(np.log2(y_h * y_w) // 2)


        y_k = self.y_k(y)    #B,x_c*4,y_h,y_w
        x_q = self.x_q(x)    #B,x_c,x_h,x_w
        y_v = self.y_v(y)    #B,x_c,x_h,x_w

        y_k,k_l = hilbert_reduce(y_k,order_y)  #B,x_c*4,y_h*y_w
        x_q,_ = hilbert_reduce(x_q,order_x)   #B,x_c,x_h*x_w
        y_v,_ = hilbert_reduce(y_v,order_y)   #B,x_c*4,y_h*y_w

        x_q = x_q.view(x_b,x_c*4,-1).permute(0,2,1).contiguous()  #B,(x_h*x_w)/4,x_c*4
        y_v = y_v.permute(0,2,1).contiguous()                 #B,y_h*y_w,x_c*4


        w = self.softmax(torch.matmul(x_q,y_k))          #B,(x_h*x_w)/4,y_h*y_w

        wight_out = torch.matmul(w,y_v).permute(0,2,1).contiguous()   #B,(x_c*4),(y_h*y_w)

        ##############################进行权重分配##############

        out = self.cov1x1(hilbert_to_image(wight_out, k_l, y_h, y_w))

        out = F.sigmoid(out)*y

        ###########################直接导出低分辨率######################

        return out


if __name__ == '__main__':
    # Example usage:

    x = torch.randn(2,128,64,64)
    y = torch.randn(2,640,16,16)
    cross_attention = Cro_Attention5(128,640)
    out = cross_attention(x,y)

    print(out.shape)  # Expected shape: (B, 1, H)

    # print(out)
