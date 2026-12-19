"""Reissue all forecasts from the last 110 levels. Run one model per process."""

from pathlib import Path
import os, time, sys

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
import torch, numpy as np

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[1] / "simulations"))
from foundations import load_foundation, OPTIONS, REVISIONS
import argparse

parser = argparse.ArgumentParser(
    description="Frozen forecasts with 110 days of history."
)
parser.add_argument("method", choices=["timesfm", "timestral", "chronos"])
name = parser.parse_args().method
key = "chronos3" if name == "chronos" else name
m = load_foundation(key, "cpu", batch=1)
path = "@".join(REVISIONS[key])
lev = np.arange(1, 10) / 10
start = time.time()
if name == "chronos":
    cap = m.model_context_length

    def predict(x):
        q = (
            torch.cat(
                [
                    a
                    for j in range(0, len(x), 10)
                    for a in m.predict(
                        list(x[j : j + 10]),
                        batch_size=10,
                        **(OPTIONS | dict(prediction_length=30)),
                    )
                ],
                dim=0,
            )
            .transpose(1, 2)
            .numpy()
        )
        return q[:, :, [m.quantiles.index(float(v)) for v in lev]]
elif name in ("timesfm", "timestral"):
    if name == "timesfm":
        cap = m.global_context

        def predict(x):
            return np.array(
                [
                    np.asarray(r.quantiles).reshape(30, 9)
                    for r in m.predict_batch(
                        list(x),
                        horizon=30,
                        past_only_covariates=None,
                        return_quantiles=True,
                        make_positive=False,
                    )
                ]
            )
    elif name == "timestral":
        cap = m.max_context

        def predict(x):
            preds = []
            for ctx in x:
                o = m.forecast(
                    ctx[None, None, :],
                    prediction_length=30,
                    past_covariates=None,
                    clip_nonnegative=False,
                )
                preds.append(
                    [
                        np.interp(lev, o.quantile_levels, r)
                        for r in o.quantiles.cpu().numpy().reshape(30, -1)
                    ]
                )
            return np.array(preds)
else:
    raise ValueError(name)
print(name, "cap", cap, "path", path, flush=True)
assert cap >= 110
with torch.inference_mode():
    for j in (5, 7, 9):
        src = out.parent / "data" / f"h{j}"
        dest = out / f"h{j}"
        dest.mkdir(exist_ok=True)
        x = np.load(src / "prefix.npy").astype("float32")
        assert x.shape == (100, 110) and np.isfinite(x).all()
        q = np.asarray(predict(x.copy()), float)
        assert q.shape == (100, 30, 9) and np.isfinite(q).all()
        cache = dest / (name + ".npz")
        with cache.with_suffix(".tmp").open("wb") as f:
            np.savez(f, q=q, context=x, cap=cap, checkpoint=path)
        cache.with_suffix(".tmp").replace(cache)
        print(name, j, "ok", time.time() - start, flush=True)
