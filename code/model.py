# model.py
import torch.nn as nn

class MLP(nn.Module):
    """Simple MLP: R^in_dim -> R^out_dim, with configurable depth/width/activation."""
    def __init__(self, in_dim, out_dim=2, width=128, depth=3, act="relu"):
        super().__init__()
        acts = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}
        A = acts.get(act, nn.ReLU)

        layers, d = [], in_dim
        for _ in range(depth-1):
            layers += [nn.Linear(d, width), A()]
            d = width
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)