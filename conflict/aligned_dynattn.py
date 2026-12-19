"""Fit the direct, country-level DynAttn model with a ZINB head."""

from common import fit_parser
from compact_aligned import MultiNowcastZINB, fit_all, loss_nowcast_zinb_multi


if __name__ == "__main__":
    args = fit_parser(__doc__).parse_args()
    fit_all(args, "zinb", MultiNowcastZINB, loss_nowcast_zinb_multi)
