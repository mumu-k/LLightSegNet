import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):
    def __init__(self,  num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        # self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.quary = nn.Linear(in_features=512,out_features=512,bias=False)
        self.key = nn.Linear(in_features=512,out_features=512,bias=False)
        self.value = nn.Linear(in_features=512,out_features=512,bias=False)

        self.softmax = nn.Softmax(dim=3)
        self.sigmoid = nn.Sigmoid()

        self.head_dedim = nn.Conv2d(in_channels=num_heads,out_channels=1,kernel_size=1)

    def forward(self, x):
        B, C, N = x.shape
        x = x.permute(0,2,1)   #B,N,C

        q = self.quary(x).permute(0,1,3,2).contiguous()  #B,head,N,C
        k = self.key(x)    #B,head,C,N
        v = self.value(x).permute(0,1,3,2).contiguous()  #B,head,N,C

        score = self.softmax(torch.matmul(q,k))  #B,head,N,N
        attn_weights = torch.matmul(score,v).permute(0,1,3,2).contiguous()   #B,head,C,N

        attn_weights = self.head_dedim(attn_weights).squeeze(1)  #B,C,N

        # attn_output = self.sigmoid(torch.sum(attn_weights,dim=1,keepdim=True))



        return attn_weights

class SelfAttention(nn.Module):
    def __init__(self, emb_dim):
        super(SelfAttention, self).__init__()
        self.emb_dim = emb_dim

        self.Wq = nn.Linear(emb_dim, emb_dim, bias=False)
        self.Wk = nn.Linear(emb_dim, emb_dim, bias=False)
        self.Wv = nn.Linear(emb_dim, emb_dim, bias=False)

        self.fc = nn.Linear(emb_dim, emb_dim)

    def forward(self, x, pad_mask=None):
        # [batch_szie, seq_len, emb_dim] = [3, 5, 512]

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        att_weights = torch.bmm(Q, K.transpose(1, 2))   # [batch_szie, seq_len, seq_len] = [3, 5, 5]
        att_weights = att_weights / math.sqrt(self.emb_dim)

        if pad_mask is not None:
            att_weights = att_weights.masked_fill(pad_mask, -1e9)

        att_weights = F.softmax(att_weights, dim=-1)
        output = torch.bmm(att_weights, V)   # [batch_szie, seq_len, emb_dim] = [3, 5, 512]
        output = self.fc(output)

        return output, att_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, att_dropout=0.0):
        super(MultiHeadAttention, self).__init__()
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.att_dropout = att_dropout

        assert emb_dim % num_heads == 0, "emb_dim must be divisible by num_heads"
        self.depth = emb_dim // num_heads

        self.Wq = nn.Linear(emb_dim, emb_dim, bias=False)
        self.Wk = nn.Linear(emb_dim, emb_dim, bias=False)
        self.Wv = nn.Linear(emb_dim, emb_dim, bias=False)

        self.fc = nn.Linear(emb_dim, emb_dim)

    def forward(self, x, pad_mask=None):
        # [batch_szie, seq_len, emb_dim] = [3, 256, 512]
        batch_size = x.size(0)

        # [batch_szie, seq_len, emb_dim] = [3, 256, 512]
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        # 分头 [batch_szie, num_heads, seq_len, depth] = [3, 8, 256, 512/8=64]
        Q = Q.view(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)

        # [batch_szie, num_heads, seq_len, seq_len] = [3, 8, 5, 5]
        att_weights = torch.matmul(Q, K.transpose(-2, -1))
        att_weights = att_weights / math.sqrt(self.depth)

        if pad_mask is not None:
            # 因为是多头，所以mask矩阵维度要扩充到4维  [batch_size, seq_len, seq_len] -> [batch_size, nums_head, seq_len, seq_len]
            pad_mask = pad_mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
            att_weights = att_weights.masked_fill(pad_mask, -1e9)

        att_weights = F.softmax(att_weights, dim=-1)

        # 自己的多头注意力效果没有torch的好，我猜是因为它的dropout给了att权重，而不是fc
        if self.att_dropout > 0.0:
            att_weights = F.dropout(att_weights, p=self.att_dropout)

        # [batch_szie, num_heads, seq_len, depth] = [3, 8, 256, 64]
        output = torch.matmul(att_weights, V)

        # 不同头的结果拼接 [batch_szie, seq_len, emb_dim] = [3, 256, 512]
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.emb_dim)

        output = self.fc(output)

        return output



if __name__ == '__main__':

    # Example usage:
    B, C, H = 2, 256, 512  # Example dimensions

    num_heads = 8

    x = torch.randn(B, C, H)
    self_attention = SelfAttention(512)
    out,weights = self_attention(x)

    print(out.shape)  # Expected shape: (B, 1, H)
    print(out)
