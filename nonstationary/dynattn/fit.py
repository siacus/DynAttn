"""Fixed-origin refits. Models receive only a copy of the training prefix."""

import argparse, hashlib, sys, time, math
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "simulations"))
import study as suite
from dynattn_head_options import DynAttnHead

EPOCHS, LAMBDA_MSE = 30, 1.0
STEPS, T, PATHS = 30, 110, 512
L, K = 30, 1


def prefix(name, rep):
    assert name == "gbm"
    return np.load(HERE.parent / "data" / f"h{J}" / "prefix.npy")[rep - 1].copy()


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def train_windows(train, h):
    assert train.shape == (T,) and h in (1, STEPS)
    start = np.arange(L + K, len(train) - h + 1)
    window = np.lib.stride_tricks.sliding_window_view
    raw = window(train, L)[start - L]
    labels = window(train, h)[start]
    assert (
        len(labels) == T - L - K - h + 1
        and start[0] - L - K == 0
        and start[-1] + h == T
    )
    assert np.array_equal(raw[0], train[start[0] - L : start[0]])
    assert np.array_equal(raw[-1], train[-h - L : -h]) and np.array_equal(
        labels[-1], train[-h:]
    )
    features = np.stack([window(train, L)[start - L - j] for j in range(K + 1)], axis=2)
    assert np.array_equal(
        features,
        train[
            start[:, None, None] - L + np.arange(L)[None, :, None] - np.arange(K + 1)
        ],
    )
    return features, labels


def fit(train, h, device, check=False):
    raw, labels = train_windows(train, h)
    center, sd = float(train.mean()), max(float(train.std()), 1e-6)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    x = tensor((raw - center) / sd)
    ref = tensor(raw[:, -3:, 0].mean(1))
    target = tensor(labels)
    weights = suite.core.make_horizon_weights(
        h, 0.94, labels.std(0), True, torch.device(device)
    )
    suite.core.set_global_seed(suite.SEED, device)
    model = DynAttnHead(
        suite.Model(
            "gaussian", "direct" if h > 1 else "recursive", n_features=K + 1
        ).to(device),
        "gaussian",
        mean_correction=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=suite.LR, weight_decay=0.01)
    batch = BATCH
    updates = 0
    for _ in range(1 if check else EPOCHS):
        model.train()
        for xb, rb, yb in zip(
            x.split(batch), ref.split(batch), target.split(batch), strict=True
        ):
            params, g = model(xb, H=h, reference_mean=rb)
            assert params["mu"].shape == params["sigma"].shape == yb.shape
            nll = -suite.log_prob(yb, params, "gaussian")
            mse = (suite.mean(params, "gaussian") - yb).square()
            penalty = suite.core.elastic_net_penalty(g, 0.001, 0.5)
            if h == 1:
                loss = nll.mean() + LAMBDA_MSE * mse.mean() + penalty
            else:
                loss = (
                    (nll.mean(0) * weights).sum()
                    + LAMBDA_MSE * (mse.mean(0) * weights).sum()
                    + penalty
                )
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            updates += 1
            if check:
                break
    assert check or updates == math.ceil(len(labels) / batch) * EPOCHS
    return model.eval(), center, sd, weights.cpu().numpy()


@torch.inference_mode()
def predict(model, train, h, center, sd, device, seed, paths=PATHS):
    def head(raw):
        features = torch.stack([raw[:, K - j : K - j + L] for j in range(K + 1)], dim=2)
        pieces = [
            model((part - center) / sd, H=h, reference_mean=part[:, -3:, 0].mean(1))[0]
            for part in features.split(256)
        ]
        p = {key: torch.cat([part[key] for part in pieces], 0) for key in pieces[0]}
        return p["mu"], p["sigma"]

    last = torch.tensor(train[-L - K :], dtype=torch.float32, device=device).reshape(
        1, L + K
    )
    if h == STEPS:
        m, s = head(last)
        return dict(
            mu=m[0].cpu().numpy().astype(float), sd=s[0].cpu().numpy().astype(float)
        )
    # Antithetic Gaussian draws in pairs. A separate path iterates the mean.
    assert paths % 2 == 0
    z = np.random.default_rng(seed).standard_normal((STEPS, paths // 2))
    z = torch.tensor(np.c_[z, -z, np.zeros(STEPS)], device=device, dtype=torch.float32)
    raw = last.expand(paths + 1, -1).contiguous()
    states = []
    for i in range(STEPS):
        m, s = head(raw)
        yy = m + s * z[i, :, None]
        states.append(torch.cat([m, s, yy], 1))
        raw = torch.cat([raw[:, 1:], yy], 1)
    a = torch.stack(states).cpu().numpy().astype(float)
    means, sds, draws = a[:, :-1, :].transpose(2, 0, 1)
    # Integrate the last innovation analytically, conditioning on simulated histories.
    return dict(
        mu=means.mean(1),
        sd=np.sqrt(means.var(1) + (sds**2).mean(1)),
        conditional_mu=means,
        conditional_sd=sds,
        draws=draws,
        plugin=a[:, -1, 0],
    )


def run(name, rep, mode, device, check=False):
    start = time.monotonic()
    train = prefix(name, rep)
    h = 1 if mode == "recursive" else STEPS
    n = T - L - K - h + 1
    dest = OUT / f"{name}_{rep:03d}_{mode}.npz"
    if dest.exists() and not check:
        with np.load(dest) as f:
            assert (
                f["sha256"] == digest(train)
                and f["batch"] == BATCH
                and f["n_windows"] == n
            )
        return
    model, center, sd, weights = fit(train, h, device, check)
    seed = [20261217, rep, 3, STEPS, 1]
    result = predict(model, train, h, center, sd, device, seed, 8 if check else PATHS)
    assert all(np.isfinite(v).all() for v in result.values())
    assert (
        result["mu"].shape == result["sd"].shape == (STEPS,)
        and (result["sd"] > 0).all()
    )
    if h == 1:
        assert (result["conditional_sd"] > 0).all()
    if not check:
        suite.npz(
            dest,
            **result,
            center=center,
            scale=sd,
            weights=weights,
            train_size=T,
            sha256=digest(train),
            n_windows=n,
            batch=BATCH,
            updates=math.ceil(n / BATCH) * EPOCHS,
            H=J / 10,
            extra_lags=K,
            epochs=EPOCHS,
            lambda_mse=LAMBDA_MSE,
            seed=seed,
            device=device,
        )
    print(
        time.strftime("%F %T"),
        f"H={J / 10} B={BATCH} K={K} {rep:03d} {mode} M={n} {time.monotonic() - start:.1f}s",
        flush=True,
    )


def main(batch=64):
    global J, OUT, BATCH
    BATCH = batch
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate", action="store_true", help="Check all windows without fitting."
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="mps" if torch.backends.mps.is_available() else "cpu",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One update per method on one series, no files written.",
    )
    args = parser.parse_args()
    for J in (9, 7, 5):
        original = np.load(HERE.parent / "data" / f"h{J}" / "prefix.npy")
        assert original.shape == (100, 110) and np.isfinite(original).all()
        for h in (1, 30):
            for row in original:
                x, y = train_windows(row, h)
                assert x[0, 0, -1] == row[0] and x[-1, -1, 0] == row[-1 - h]
                assert np.array_equal(y[:, 0], row[30 + K : T - h + 1])
                assert np.array_equal(y[:, -1], row[30 + K + h - 1 :])
    if args.validate:
        print("Verified 50 direct and 79 one-step windows on each of 300 paths.")
        return
    for rep in range(1, 101):
        for J in (9, 7, 5):
            OUT = HERE / f"h{J}" / f"b{BATCH}" / f"lag{K}" / "results"
            if not args.smoke:
                OUT.mkdir(exist_ok=True, parents=True)
            for mode in ("recursive", "direct"):
                run("gbm", rep, mode, args.device, check=args.smoke)
            if args.smoke:
                return


if __name__ == "__main__":
    main()
