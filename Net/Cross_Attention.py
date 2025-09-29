import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from Net.Hilbert import hilbert_reduce,hilbert_to_image

class Cro_Attention(nn.Module):
    def __init__(self,):
        super(Cro_Attention, self).__init__()
        # self.embed_dim = embed_dim
        # self.max_poolx4 = nn.
        self.y_q = nn.Conv1d(in_channels=1,out_channels=1,kernel_size=1)
        self.x_k = nn.Conv1d(in_channels=4,out_channels=1,kernel_size=1)
        self.x_v = nn.Conv1d(in_channels=4,out_channels=1,kernel_size=1)
        self.softmax = nn.Softmax(-1)




    def forward(self, x,y):
        x_b,x_c,x_h,x_w = x.shape
        y_b,y_c,y_h,y_w = y.shape
        x = torch.max(x, dim=1).values   #B,1,64,64
        x_max = x.view(x_b,4,-1)  #B,16,256
        y_mean = torch.mean(y,dim=1).view(y_b,1,-1).contiguous()  #B,256,1
        # print(y.shape)
        y_q = self.y_q(y_mean).permute(0,2,1).contiguous()  #B,256,1
        # print(y_q.shape)
        x_k = self.x_k(x_max)                               #B,1,256
        # print(x_k.shape)
        x_v = self.x_v(x_max).permute(0,2,1).contiguous()   #B,256,1
        # print(x_v.shape)
        w = self.softmax(torch.matmul(y_q,x_k))          #B,256,256
        wight_out = torch.matmul(w,x_v).permute(0,2,1).contiguous()   #B,1,256
        wight_out = F.sigmoid(wight_out.view(y_b,y_h,y_w).unsqueeze(dim=1).contiguous())
        # print(wight_out.shape)
        # print(y.shape)
        out = y*wight_out
        return out

class Cro_Attention1(nn.Module):
    def __init__(self,l_channel,h_channel):
        super(Cro_Attention1, self).__init__()
        # self.embed_dim = embed_dim
        self.max_poolx2 = nn.MaxPool2d(kernel_size=2,stride=2)
        self.y_q = nn.Conv2d(in_channels=h_channel,out_channels=h_channel,kernel_size=1)
        self.x_k = nn.Conv2d(in_channels=l_channel,out_channels=h_channel,kernel_size=1)
        self.x_v = nn.Conv2d(in_channels=l_channel,out_channels=h_channel,kernel_size=1)
        self.softmax = nn.Softmax(-1)
        self.sigmiod = nn.Sigmoid()




    def forward(self, x,y):
        x_b,x_c,x_h,x_w = x.shape
        y_b,y_c,y_h,y_w = y.shape
        x = self.max_poolx2(x)  #B,256,16,16
        x_v = self.x_v(x).view(x_b,x_c*2,-1).permute(0,2,1).contiguous() #B,256,512
        x_k = self.x_k(x).view(x_b,x_c*2,-1)                             #B,512,256

        y_q = self.y_q(y).view(y_b,y_c,-1).permute(0,2,1).contiguous()  #B,256,512

        w = self.softmax(torch.matmul(y_q,x_k))          #B,256,256
        # print(w.shape)
        wight_out = torch.matmul(w,x_v).permute(0,2,1).contiguous()   #B,256,256
        # print(wight_out.shape)
        wight_out = self.sigmiod(wight_out.view(y_b,y_c,y_h,-1).contiguous())
        # print(wight_out.shape)
        # print(y.shape)
        out = y*wight_out
        return out


class Cro_Attention2(nn.Module):
    def __init__(self,l_channel,h_channel):
        super(Cro_Attention2, self).__init__()
        # self.embed_dim = embed_dim
        self.max_poolx4 = nn.MaxPool2d(kernel_size=4,stride=4)
        self.y_q = nn.Conv2d(in_channels=h_channel,out_channels=h_channel,kernel_size=1)
        self.x_k = nn.Conv2d(in_channels=l_channel,out_channels=h_channel,kernel_size=1)
        self.x_v = nn.Conv2d(in_channels=l_channel,out_channels=h_channel,kernel_size=1)
        # self.y_v = nn.Conv2d(in_channels=h_channel,out_channels=h_channel,kernel_size=1)
        self.softmax = nn.Softmax(-1)
        self.sigmiod = nn.Sigmoid()




    def forward(self, x,y):
        x_b,x_c,x_h,x_w = x.shape
        y_b,y_c,y_h,y_w = y.shape
        x = self.max_poolx4(x)  #B,128,16,16
        x_v = self.x_v(x).view(x_b,x_c*4,-1).permute(0,2,1).contiguous() #B,256,512
        # y_v = self.y_v(y).view(y_b,y_c,-1).permute(0,2,1).contiguous() #B,256,512
        x_k = self.x_k(x).view(x_b,x_c*4,-1)                             #B,512,256
        # print(x_k.shape)
        y_q = self.y_q(y).view(y_b,y_c,-1).permute(0,2,1).contiguous()  #B,256,512

        # print(y_q.shape)
        w = self.softmax(torch.matmul(y_q,x_k))          #B,256,256
        # print(w.shape)
        # wight_out = torch.matmul(w,x_v).permute(0,2,1).contiguous()   #B,256,256
        wight_out = torch.matmul(w,x_v).permute(0,2,1).contiguous()   #B,256,256
        # print(wight_out.shape)
        wight_out = self.sigmiod(wight_out.view(y_b,y_c,y_h,-1).contiguous())
        # print(wight_out.shape)
        # print(y.shape)
        out = y*wight_out
        return out




class Cro_Attention3(nn.Module):
    def __init__(self,l_channel,h_channel):
        super(Cro_Attention3, self).__init__()
        # self.embed_dim = embed_dim
        # self.max_poolx2 = nn.MaxPool2d(kernel_size=2,stride=2)
        self.y_q = nn.Conv2d(in_channels=h_channel,out_channels=h_channel,kernel_size=1)
        self.x_k = nn.Conv2d(in_channels=l_channel,out_channels=h_channel,kernel_size=1)
        self.x_v = nn.Conv2d(in_channels=l_channel,out_channels=h_channel,kernel_size=1)
        self.softmax = nn.Softmax(-1)
        self.sigmiod = nn.Sigmoid()

    def forward(self, x,y):
        x_b,x_c,x_h,x_w = x.shape
        y_b,y_c,y_h,y_w = y.shape
        # x = self.max_poolx2(x)  #B,256,16,16
        x_v = self.x_v(x).view(x_b,x_c*2,-1).permute(0,2,1).contiguous() #B,1024,512
        # x_v = self.x_v(x).view(x_b,x_c,-1).permute(0,2,1).contiguous() #B,1024,512
        # print(x_v.shape)
        x_k = self.x_k(x).view(x_b,x_c*2,-1)                             #B,512,1024
        # x_k = self.x_k(x).view(x_b,x_c,-1)                             #B,512,1024
        # print(x_k.shape)
        y_q = self.y_q(y).view(y_b,y_c,-1).permute(0,2,1).contiguous()  #B,256,512
        # print(y_q.shape)

        w = self.softmax(torch.matmul(y_q,x_k))          #B,256,1024
        # print(w.shape)
        wight_out = torch.matmul(w,x_v).permute(0,2,1).contiguous()   #B,512,256
        # print(wight_out.shape)
        wight_out = self.sigmiod(wight_out).view(y_b,y_c,y_h,-1).contiguous()
        # print(wight_out.shape)
        # print(y.shape)
        out = y*wight_out
        return out



class Cro_Attention4(nn.Module):
    def __init__(self,l_channel,h_channel):
        super(Cro_Attention4, self).__init__()
        # self.embed_dim = embed_dim
        # self.max_poolx2 = nn.MaxPool2xd(kernel_size=2,stride=2)
        self.y_q = nn.Conv2d(in_channels=l_channel,out_channels=l_channel*4,kernel_size=1)
        self.x_k = nn.Conv2d(in_channels=l_channel,out_channels=l_channel,kernel_size=1)
        self.x_v = nn.Conv2d(in_channels=l_channel,out_channels=l_channel,kernel_size=1)
        self.softmax = nn.Softmax(-1)
        self.sigmiod = nn.Sigmoid()

        self.cov1x1 = nn.Conv2d(in_channels=l_channel*4,out_channels=h_channel,kernel_size=1)

    def forward(self, x,y):
        x_b,x_c,x_h,x_w = x.shape
        y_b,y_c,y_h,y_w = y.shape

        order_x = int(np.log2(x_h * x_w) // 2)
        order_y = int(np.log2(y_h * y_w) // 2)


        x_v = self.x_v(x)    #B,x_c,x_h,x_w
        x_k = self.x_k(x)    #B,x_c,x_h,x_w
        y_q = self.y_q(x)  # B,x_c*4,y_h,y_w

        x_v,_ = hilbert_reduce(x_v,order_x)   #B,x_c,x_h*x_w
        x_k,_ = hilbert_reduce(x_k,order_x)   #B,x_c,x_h*x_w
        y_q,q_l = hilbert_reduce(y_q,order_y)   #B,x_c*4,y_h*y_w

        y_q = y_q.permute(0,2,1).contiguous()                  #B,y_h*y_w,x_c*4
        x_k = x_k.view(x_b,x_c*4,-1).contiguous()               #B,x_c*4,(x_h*x_w)/4
        x_v = x_v.view(x_b,x_c*4,-1).permute(0,2,1).contiguous() #B,(x_h*x_w)/4,x_c*4


        w = self.softmax(torch.matmul(y_q,x_k))          #B,y_h*y_w,(x_h*x_w)/4
        # print(w.shape)
        wight_out = torch.matmul(w,x_v).permute(0,2,1).contiguous()   #B,(x_c*4),(y_h*y_w)

        ##############################进行权重分配##############
        # wight_out = self.sigmiod(wight_out).view(y_b,y_c,y_h,-1).contiguous()
        out = self.cov1x1(hilbert_to_image(wight_out, q_l, y_h, y_w))
        # print(out.shape)
        out = F.sigmoid(out)*y

        ###########################直接导出低分辨率######################
        # out = hilbert_to_image(wight_out,q_l,y_h,y_w)


        # out = y*wight_out
        return out

class Cro_Attention5(nn.Module):
    def __init__(self,l_channel,h_channel):
        super(Cro_Attention5, self).__init__()
        # self.embed_dim = embed_dim
        # self.max_poolx2 = nn.MaxPool2xd(kernel_size=2,stride=2)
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

        # y_k = y_k.permute(0,2,1).contiguous()                   #B,y_h*y_w,x_c*4
        x_q = x_q.view(x_b,x_c*4,-1).permute(0,2,1).contiguous()  #B,(x_h*x_w)/4,x_c*4
        y_v = y_v.permute(0,2,1).contiguous()                 #B,y_h*y_w,x_c*4


        w = self.softmax(torch.matmul(x_q,y_k))          #B,(x_h*x_w)/4,y_h*y_w
        # print(w.shape)
        wight_out = torch.matmul(w,y_v).permute(0,2,1).contiguous()   #B,(x_c*4),(y_h*y_w)

        ##############################进行权重分配##############
        # wight_out = self.sigmiod(wight_out).view(y_b,y_c,y_h,-1).contiguous()
        out = self.cov1x1(hilbert_to_image(wight_out, k_l, y_h, y_w))
        # print(out.shape)
        out = F.sigmoid(out)*y

        ###########################直接导出低分辨率######################
        # out = hilbert_to_image(wight_out,q_l,y_h,y_w)


        # out = y*wight_out
        return out


if __name__ == '__main__':
    # Example usage:

    x = torch.randn(2,128,64,64)
    y = torch.randn(2,640,16,16)
    cross_attention = Cro_Attention5(128,640)
    out = cross_attention(x,y)

    print(out.shape)  # Expected shape: (B, 1, H)
    # print(out)