"""
MLP 模型定义 —— 支持 2/3/4 层隐藏层
"""
import torch
import torch.nn as nn


class MLP(nn.Module):
    """可配置的多层感知机

    Args:
        input_dim: 输入特征维度 (285)
        hidden_dims: 每层隐藏层神经元数量列表，长度 = 隐藏层数
                     例如 [256, 128] 就是 2 层隐藏层
        activation: 激活函数名称, "relu" / "leaky_relu" / "gelu"
        dropout: dropout 比例, 0 表示不使用
        use_bn: 是否使用 BatchNorm
        use_bias: 线性层是否使用 bias
    """
    def __init__(self, input_dim=285, hidden_dims=None,
                 activation="relu", dropout=0.0, use_bn=True, use_bias=True):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        layers = []
        dims = [input_dim] + hidden_dims

        act_fn = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "gelu": nn.GELU,
        }[activation]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=use_bias))
            if use_bn:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(act_fn())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

        self.backbone = nn.Sequential(*layers)
        # 输出层：二分类用 Sigmoid
        self.head = nn.Linear(dims[-1], 1, bias=use_bias)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return self.sigmoid(x).squeeze(-1)


def create_mlp2(hidden_dims=None, activation="relu", dropout=0.0,
                use_bn=True, use_bias=True):
    """创建 2 层隐藏层 MLP"""
    if hidden_dims is None:
        hidden_dims = [256, 128]
    assert len(hidden_dims) == 2
    return MLP(input_dim=285, hidden_dims=hidden_dims, activation=activation,
               dropout=dropout, use_bn=use_bn, use_bias=use_bias)


def create_mlp3(hidden_dims=None, activation="relu", dropout=0.0,
                use_bn=True, use_bias=True):
    """创建 3 层隐藏层 MLP"""
    if hidden_dims is None:
        hidden_dims = [512, 256, 128]
    assert len(hidden_dims) == 3
    return MLP(input_dim=285, hidden_dims=hidden_dims, activation=activation,
               dropout=dropout, use_bn=use_bn, use_bias=use_bias)


def create_mlp4(hidden_dims=None, activation="relu", dropout=0.0,
                use_bn=True, use_bias=True):
    """创建 4 层隐藏层 MLP"""
    if hidden_dims is None:
        hidden_dims = [512, 256, 128, 64]
    assert len(hidden_dims) == 4
    return MLP(input_dim=285, hidden_dims=hidden_dims, activation=activation,
               dropout=dropout, use_bn=use_bn, use_bias=use_bias)
