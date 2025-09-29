import torch
import torch.nn as nn
import torchvision
from Net.mobileViT.MobileViT import mobile_vit_small
import torch.nn.functional as F
from Net.Enhance import enhance_net_nopool,eca_layer
from Net.Fourier_transform import Fourier_enhancement
from Net.UFEN import SpatialAttentionModul,ChannelAttentionModul
from Net.Hilbert_MFE import Hilbert_MultiHead_FE
from Net.Cross_Attention import Cro_Attention5
# from Net.DceNet import enhance_net_nopool
from thop import profile


class MoViT(nn.Module):
    def __init__(self,num_class,pretrained = False):
        super(MoViT, self).__init__()
        model = mobile_vit_small(1000,pretrained=pretrained)

        self.Con_1 = model.conv_1
        self.layer1 = model.layer_1
        self.layer2 = model.layer_2
        self.layer3 = model.layer_3
        self.layer4 = model.layer_4
        self.layer5 = model.layer_5
        self.exp = model.conv_1x1_exp

        self.cro = Cro_Attention5(128,640)
        self.enhance = enhance_net_nopool(3,1)
        self.Conv3x3 = nn.Sequential(
            # nn.Conv2d(in_channels=1152, out_channels=640, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(in_channels=1280, out_channels=640, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(640),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )

        # self.enhance = enhance_net_nopool(1)

        self.initialize_weights(self.enhance,self.cro,self.Conv3x3)

        self.num = nn.Conv2d(in_channels=640, out_channels=num_class, kernel_size=1)




    def forward(self,input):
        _,_,h,w = input.shape
        input = self.enhance(input)
        # print(input.shape)

        x = self.Con_1(input)
        x1 = self.layer1(x)  #32,256,256
        x2 = self.layer2(x1)  #64, 128, 128
        x3 = self.layer3(x2)  #96, 64, 64]
        x4 = self.layer4(x3)  #128, 32, 32
        x5 = self.layer5(x4)  #160, 16, 16
        x_exp = self.exp(x5) #640, 16, 16


        x_aux = self.cro(x4,x_exp)  #512+640,16,16
        # print(x_aux.shape)
        x_exp = self.Conv3x3(torch.cat([x_exp,x_aux],dim=1))

        # x_exp = self.cro(x4,self.exp(x5)) #640, 16, 16


        # x4_1 = F.interpolate(self.con4_1(x4),(128,128),mode='bilinear',align_corners=True)
        # x3_1 = F.interpolate(self.con3_1(x3),(128,128),mode='bilinear',align_corners=True)
        # x2_1 = F.interpolate(self.con2_1(x2),(128,128),mode='bilinear',align_corners=True)
        # x1_1 = F.interpolate(self.con1_1(x1),(128,128),mode='bilinear',align_corners=True)
        #
        # x_out = self.con2(torch.cat([x4_1,x3_1,x2_1,x1_1],dim=1))
        # print(x1.shape)
        # print(x2.shape)
        # print(x3.shape)
        # print(x4.shape)
        # print(x5.shape)
        out = self.num(x_exp)
        out =  F.interpolate(out,size=(h,w),mode='bilinear',align_corners=True)

        return out

    def initialize_weights(self,*models):
        for model in models:
            for m in model.modules():
                if isinstance(m,nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight.data,nonlinearity='relu')
                elif isinstance(m,nn.BatchNorm2d):
                    m.weight.data.fill_(1.)
                    m.bias.data.fill_(1e-4)
                elif isinstance(m,nn.Linear):
                    m.weight.data.normal_(0.0,0.0001)
                    m.bias.data.zero_()

if __name__ == '__main__':
    # device = torch.device('cuda:0')
    model = MoViT(13,False)
    # model = Hilbert_Sa(4,1)
    a = torch.rand((1,3,512,512))
    b = model(a)
    print(b.shape)
    # total = sum([param.nelement() for param in model.parameters()])
    # print("Number of parameters: %.6fM" % (total / 1e6))
    flops,params = profile(model,(a,))
    print('flops: %.2f M, params: %.2f M' % (flops / 1e6, params / 1e6))
