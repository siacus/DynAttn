"""Paired CPU check of relabeling sensitivity, holding seed and device fixed."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run
from jackknife_dynattn import SEEDS, OUT, ORIGIN, paired_inputs

CHECK = OUT.parent / "channel_check"
RULES = ["pre_sales", "alphabetical"]


def designs():
    sales = run.load_data()
    raw = pd.read_stata(run.ROOT / "smoking.dta")
    raw.year = raw.year.astype(int)
    keys = {s: tuple(sales.loc[:ORIGIN, s]) for s in sales}
    assert len(set(keys.values())) == 39
    pairs = paired_inputs(sales, raw)
    pool = {}
    arrays = {}
    for name in RULES:
        pool[name] = {}
        arrays[name] = []
        for j, (states, fit_inputs) in pairs.items():
            ordered = sorted(states, key=keys.get) if name == "pre_sales" else states
            pool[name][j] = ordered
            idx = [states.index(s) for s in ordered] + [37, 38, 39, 40]
            arrays[name].append(
                [(np.ascontiguousarray(x[:, :, idx]), y) for x, y in fit_inputs]
            )
    return arrays, pool


def initialize():
    global INPUTS
    torch.set_num_threads(1)
    INPUTS, _ = designs()


def fit(task):
    seed, name = task
    dest = CHECK / name / f"seed_{seed}.npy"
    if dest.exists():
        assert np.load(dest).shape == (38, 2, 2, 26)
        return task
    result = np.empty((38, 2, 2, 26))
    for i, pair in enumerate(INPUTS[name]):
        for k, (x, y) in enumerate(pair):
            with redirect_stdout(io.StringIO()):
                model, tc, ts, _ = run.fit_windows(x[:14], y, ORIGIN, "cpu", seed)
            with torch.inference_mode():
                out, _ = model(torch.tensor(x, dtype=torch.float32))
                result[i, k, 0] = tc + ts * out["mu"].flatten().numpy().astype(float)
                result[i, k, 1] = ts * out["sigma"].flatten().numpy().astype(float)
    assert np.isfinite(result).all() and (result[:, :, 1] > 0).all()
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, result)
    tmp.replace(dest)
    return task


if __name__ == "__main__":
    _, pools = designs()
    config = json.loads((OUT / "design.json").read_text())
    assert config["donors"] == pools["alphabetical"]
    for name in RULES:
        path = CHECK / name
        path.mkdir(parents=True, exist_ok=True)
        specification = dict(
            config,
            donors=pools[name],
            device="cpu",
            rule=name,
            script=Path(__file__).name,
        )
        manifest = path / "design.json"
        if manifest.exists():
            assert json.loads(manifest.read_text()) == specification
        else:
            manifest.write_text(json.dumps(specification, indent=2))
    start = time.monotonic()
    tasks = [(seed, rule) for seed in SEEDS for rule in RULES]
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        for i, result in enumerate(pool.map(fit, tasks), 1):
            if i % 4 == 0:
                print(
                    f"Completed {i}/{len(tasks)} seed-order combinations in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
