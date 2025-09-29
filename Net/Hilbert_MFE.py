from Net.Hilbert import hilbert_reduce,hilbert_to_image
from Net.MHSA import SelfAttention,MultiHeadAttention
import torch.nn as nn
import torch
import numpy as np

class Hilbert_MultiHead_FE(nn.Module):
    def __init__(self):
        super(Hilbert_MultiHead_FE, self).__init__()
        self.MultiHeadSA = MultiHeadAttention(512,8)

    def forward(self,input):
        b,c,h,w = input.shape
        order = int(np.log2(h * 2) // 2)
        # input_max = torch.max(input, dim=1).values  # torch.max 返回的是索引和value， 要用.values去访问值才行！
        # input_avg = torch.mean(input, dim=1)

        # input_max = torch.unsqueeze(input_max,1)
        # input_avg = torch.unsqueeze(input_avg,1)

        # input_MSA = torch.cat([input_max,input_avg],dim=1)

        hil_img,hil_indices = hilbert_reduce(input,order)  #B,C,N
        hil_img = hil_img.permute(0,2,1) #B,N,C
        # print(hil_img.shape)
        # hil_img = hil_img.permute(0,2,1)  #B,N,C
        img_wight,_ = self.MultiHeadSA(hil_img) #B,N,C
        # print(img_wight.shape)
        # print(hil_img.shape)
        # print(img_wight.shape)
        enhance_img = torch.mul(img_wight,hil_img).permute(0,2,1) #B,C,N
        output = hilbert_to_image(enhance_img,hil_indices,h,w)#B,1,H,W



        return output


if __name__ == '__main__':
    a = torch.rand(2,512,16,16)
    model = Hilbert_MultiHead_FE()
    b = model(a)
    print(b.shape)