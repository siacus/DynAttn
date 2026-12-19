"""Count unique scalar parameters in the simulation models, excluding buffers."""

import argparse
import math

import torch
from dynattn_head_options import DynAttnHead

from benchmark import PromotionsHead
from foundations import REVISIONS, load_foundation
from paired_data import FAMILIES
from promotion_data import data
from study import Model, model


def count(name, network):
    n = sum(p.numel() for p in network.parameters())
    print(f"{name:44s} {n:12,d} {n / 1e3:10.2f}K {n / 1e6:7.2f}M")


def local():
    from promotion_native import build

    y, calendar = data()
    for family in FAMILIES:
        count(f"One-step DynAttn {family}", DynAttnHead(model(family, "cpu"), family))
    count("Direct DynAttn Gaussian + lag", DynAttnHead(Model("gaussian", "direct", 2), "gaussian"))
    for cov in (False, True):
        for family in FAMILIES[:4]:
            head = PromotionsHead(
                Model(family, "recursive", 1 + int(cov)),
                family,
                y[:2048].mean(),
                y[:2048].std(),
                "fixed",
                True,
                40 * math.pi,
                None,
            )
            count(f"Promotions DynAttn {family} calendar={cov}", head)
        for name in ("deepar", "tft"):
            _, net = build(y[:2048], calendar, name, cov, 100, 1)
            count(f"Promotions {name} calendar={cov}", net)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["local", *REVISIONS], nargs="?", default="local")
    name = parser.parse_args().model
    torch.set_num_threads(1)
    if name == "local":
        local()
    else:
        count(name, load_foundation(name, "cpu").model)
