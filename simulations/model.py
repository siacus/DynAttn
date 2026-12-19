"""Original gated DynAttn trunk/GRU, interchangeable statistical heads."""

import DynAttn as core
import torch

import distributions as laws


class Model(core.MultiNowcastZINB):
    def __init__(self, family, mode, n_features=1):
        super().__init__(n_features, family="gaussian", input_layer_norm=False)
        del self.mu_head
        del self.sigma_head
        self.mode = mode
        self.law = family
        if mode == "recursive":
            del self.gru
            del self.init_h
        self.head = laws.Head(core, family)

    def forward(self, x, H=1):
        B = x.shape[0]
        g = self.gates()
        z = self.posenc(self.proj(self.input_norm(x * g.view(1, 1, -1))))
        h = torch.cat([self.cls.expand(B, 1, -1), z], dim=1)
        for _ in range(self.shared_passes):
            h = self.shared_layer(h)
        pooled = h[:, 0, :]
        if self.mode == "direct":
            dec = pooled[:, None, :].repeat(1, H, 1) + core.horizon_posenc(H, 256, device=x.device)
            features, _ = self.gru(dec, torch.tanh(self.init_h(pooled)).unsqueeze(0))
        else:
            features = pooled[:, None, :]
        return self.head(features), g
