"""Fit unchanged local TFT and Gaussian DeepAR on every complete window."""

from pathlib import Path
import os, time, hashlib, traceback

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
import torch, numpy as np

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
out = Path(__file__).resolve().parent
import native30 as native

levels = np.arange(1, 10) / 10


def fit(job):
    t0 = time.monotonic()
    j, name, b, i, short = job
    train = np.load(out / "data" / f"h{j}" / "prefix.npy")
    assert train.shape == (100, 110)
    s = train[i]
    digest = hashlib.sha256(s.tobytes()).hexdigest()
    d = out / "local" / f"h{j}" / f"{name}{b}"
    d.mkdir(parents=True, exist_ok=True)
    file = d / f"{i + 1:03}.npz"
    if not short and file.is_file():
        with np.load(file) as r:
            assert r["sha256"] == digest and np.isfinite(r["q"]).all()
        return None
    torch.manual_seed(123)
    np.random.seed(123)
    ds, m = native.build(s, name, "gaussian", 30, "cpu")
    assert len(ds) == 51
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    loader = ds.to_dataloader(train=False, batch_size=b, num_workers=0, shuffle=False)
    m.train()
    # Deterministic windows, no shuffling. Create the DataLoader iterator
    # every epoch to retain its torch seed draw even when reusing batches.
    seen = 0
    for epoch in range(30):
        it = iter(loader)
        if epoch == 0:
            batches = list(it)
            assert sum(int(x["encoder_cont"].shape[0]) for x, y in batches) == len(ds)
            assert len(batches) == (len(ds) + b - 1) // b
            assert np.array_equal(
                batches[-1][1][0][-1].numpy(), s[-30:].astype("float32")
            )
        for xb, y in batches:
            loss = m.loss(m(xb)["prediction"], y)
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            seen += 1
    assert seen == 30 * ((len(ds) + b - 1) // b)
    m.eval()
    with torch.inference_mode():
        xb = native.batch(ds, s, 30, "cpu")
        assert np.array_equal(
            xb["encoder_target"][0].numpy(), s[-30:].astype("float32")
        )
        if name == "tft":
            q = m(xb)["prediction"][0].numpy()
            mu = np.full(30, np.nan)
        else:
            torch.manual_seed(9123 + i)
            a = m(xb, n_samples=4096)["prediction"][0].numpy()
            assert a.shape == (30, 4096)
            q = np.quantile(a, levels, axis=1).T
            mu = a.mean(1)
    assert q.shape == (30, 9) and np.isfinite(q).all()
    if not short:
        with file.with_suffix(".tmp").open("wb") as fh:
            np.savez(
                fh,
                sha256=digest,
                q=q,
                mu=mu,
                updates=seen,
                series=i + 1,
                H=j / 10,
                batch=b,
                training=len(s),
                windows=len(ds),
            )
        file.with_suffix(".tmp").replace(file)
    return (
        j,
        name,
        b,
        i + 1,
        "check" if short else "last110",
        seen,
        round(time.monotonic() - t0, 2),
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed

    def run(pool, jobs):
        failures = 0
        tasks = {pool.submit(fit, k): k for k in jobs}
        for f in as_completed(tasks):
            try:
                r = f.result()
                if r:
                    print(*r, flush=True)
            except Exception:
                failures += 1
                print("error", tasks[f], flush=True)
                traceback.print_exc()
        if failures:
            raise ValueError(failures)

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--smoke", action="store_true", help="Fit one path, without saving forecasts."
    )
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        if args.smoke:
            run(
                workers,
                [(5, name, b, 13, True) for b in (64, 8) for name in ("tft", "deepar")],
            )
        else:
            run(
                workers,
                [
                    (j, name, b, i, False)
                    for i in range(100)
                    for b in (64, 8)
                    for j in (5, 7, 9)
                    for name in ("tft", "deepar")
                ],
            )
