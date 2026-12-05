# python3
# Create Date: 20241114
# reference: https://mp.weixin.qq.com/s/-Ik99LY4_svCSEMyHRUjVA
# Tip: 值得注意的是，在参数数量相同的情况下，KAN 目前的训练速度比 MLP 慢 10 倍。
# ============================================================================================

info_ = """ 
多层 KAN 包括 —
「输入层」
「边缘（」执行大部分计算的地方）
「节点」
与每条边都有关联的权重参数的 MLP 不同，在 KAN 中，这些权重完全被可学习的单变量函数取代。

这些单变量函数使用B-Spline进行参数化。

KAN 中的节点只是对传入信号进行求和，而不是应用激活函数。

由于 KAN 中发生的所有操作都是可微分的，因此可以使用反向传播和传统损失函数来训练它们。

"""

import torch 
from torch import nn 
from torch import functional as F


class NaiveFouriesKANLayer(nn.Module):
    """ 
    使用傅里叶特征（正弦和余弦变换，是本模型中的“激活函数”）来转换输入数据，从而增强模型捕获复杂时间模式的能力
    """
    def __init__(self, input_dim, out_dim, grid_size=50, bias=True):
        super(NaiveFouriesKANLayer, self).__init__()
        self.grid_size = grid_size
        self.bias = bias
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.fouriercoeffs = nn.Parameter(
            torch.randn(2 * grid_size, input_dim, out_dim)
        )
        if self.bias:
            self.bias_p = nn.Parameter(torch.zeros(outdim))

    def forward(self, x):
        # x shape: [b, wind_size, input_dim]
        b, ws, d = x.size()
        k = torch.arange(1, self.grid_size + 1, device=x.device).float()
        k = k.view(1, 1, 1, self.grid_size)
        x_exp = x.unsqueeze(-1) 
        angles = x_exp * k * np.pi # [b, wind_size, input_dim, grid_size]
        sin_f = torch.sin(angles)
        cos_f = torch.cos(angles)
        features = torch.cat([sin_f, cos_f], dim=-1).view(b * ws, d, -1) # Flatten
        coeffs = self.fouriercoeffs
        y = torch.einsum('bik,kio->bo', features, coeffs).view(b, ws, self.out_dim)
        if self.bias:
            y += self.bias_p 
        return y


class KNN(nn.Module):
    """ 
    「Input Layer（输入层」）：将输入映射到更高维度的隐藏空间。
    「KAN 图层」：堆叠多个实例以捕获复杂的图案。NaiveFourierKANLayer
    「Global Average Pooling」：聚合整个时间窗口内的信息。
    「Output Layer （输出层」）：生成最终异常分数
    """
    def __init__(self, in_feat, hidden_feat, grid_feat, num_layers, bias=True, dropout=0.3):
        super(KNN, self).__init__()
        self.num_layers = num_layers
        self.lin_in = nn.Linear(in_feat, hidden_feat, bias=bias)
        self.bn_in = nn.BatchNorm1d(hidden_feat)
        self.dropout = nn.Dropout(p=dropout)
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                NaiveFouriesKANLayer(
                    hidden_feat, hidden_feat, grid_feat, bias=bias 
                )
            )
            self.bns.append(nn.BatchNorm1d(hidden_feat))
        
        self.lin_out = nn.Linear(hidden_feat, out_feat, bias=bias)
    
    def forward(self, x):
        # [b, windsize, 1]
        b, ws, _ = x.size()
        x = self.lin_in(x) # [b, ws, hidden_feat]
        x = self.bn_in(x.view(-1, x.size(-1))).view(batch_size, window_size, -1)
        x = F.leaky_relu(x, negative_slope=0.1)
        for layer_i, b_i in zip(self.layers, self.bns):
            x = layer_i(x)
            x = b_i(x.view(-1, x.size(-1))).view(b, ws, -1)
            x = F.leaky_relu(x, negative_slope=0.1)
            x = self.dropout(x)
        
        # Global avg pooling over the window dimeansion
        x = x.mean(dim=1) # [b, hidden_feat]
        x = self.lin_out(x).squeeze() # [batch_size]
        return x

