"""Fit the country-level DynAttn model with a Poisson or NB head."""

import torch
from torch.nn import functional as F

from common import fit_parser
from compact_aligned import MultiNowcastZINB, fit_all, elastic_net_penalty, horizon_posenc


def configure(family):
    class FamilyModel(MultiNowcastZINB):
        def __init__(self, feature_dim):
            super().__init__(feature_dim)
            # Preserve the trunk and mean head initialization across all three fits.
            del self.zi_head
            if family == "poisson":
                del self.nb_log_theta

        def forward(self, x, H):
            batch = x.shape[0]
            g = self.gates()
            z = self.posenc(self.proj(self.input_norm(x * g.view(1, 1, -1))))
            h = torch.cat([self.cls.expand(batch, 1, -1), z], dim=1)
            for _ in range(self.shared_passes):
                h = self.shared_layer(h)
            pooled = h[:, 0, :]
            dec = pooled[:, None, :].repeat(1, H, 1) + horizon_posenc(H, pooled.shape[-1], x.device)
            seq, _ = self.gru(dec, torch.tanh(self.init_h(pooled)).unsqueeze(0))
            mu = F.softplus(self.mu_head(seq).squeeze(-1))
            theta = (
                torch.ones_like(mu)
                if family == "poisson"
                else F.softplus(self.nb_log_theta).view(1, 1).expand(batch, H)
            )
            return dict(mu=mu, theta=theta, zi=torch.full_like(mu, -float("inf")), gates=g)

    def loss(out, y, lambda_en, alpha_en, lambda_mse, wmse_alpha, weights):
        mu = (out["mu"] + 1e-8).clamp_min(1e-6)
        if family == "poisson":
            elem = mu - y * torch.log(mu) + torch.lgamma(y + 1)
        else:
            th = (out["theta"] + 1e-8).clamp_min(1e-6)
            elem = -(
                torch.lgamma(y + th)
                - torch.lgamma(th)
                - torch.lgamma(y + 1)
                + th * (torch.log(th) - torch.log(th + mu))
                + y * (torch.log(mu) - torch.log(th + mu))
            )
        ll = elem.mean(0)
        wmse = (
            (1 + wmse_alpha * (y > 0).float())
            * (torch.log1p(out["mu"]) - torch.log1p(y.clamp_min(0))).square()
        ).mean(0)
        combined = ll + lambda_mse * wmse
        penalty = elastic_net_penalty(out["gates"], lambda_en, alpha_en)
        return (weights * combined).sum() + penalty, ll.detach(), wmse.detach(), combined.detach()

    return FamilyModel, loss


if __name__ == "__main__":
    parser = fit_parser(__doc__)
    parser.add_argument("--family", choices=("nb", "poisson"), required=True)
    args = parser.parse_args()
    fit_all(args, args.family, *configure(args.family))
