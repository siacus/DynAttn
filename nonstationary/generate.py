"""Paired innovations on a 1/2520-year grid, with matched positive starts."""

from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent / "data"
N = 5330
rng = np.random.default_rng([20261218, 100, 1])
S0 = rng.normal(100, 1, 100)
while (S0 <= 0).any():
    bad = S0 <= 0
    S0[bad] = rng.normal(100, 1, bad.sum())
print(S0.min(), S0.max())
# 100 independent driving vectors, reused across H for matched comparisons.
Z = np.stack(
    [
        np.random.default_rng([20261218, i, 2520, 100]).standard_normal(2 * N)
        for i in range(1, 101)
    ]
)
for j in [5, 7, 9]:
    H = j / 10
    k = np.arange(N + 1, dtype=float)
    c = ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + abs(k - 1) ** (2 * H)) / 2
    lam = np.fft.rfft(np.r_[c, c[-2:0:-1]]).real
    assert min(lam) > 0
    np.testing.assert_allclose(np.fft.irfft(lam)[: N + 1], c, atol=1e-14)
    unit = np.fft.irfft(np.fft.rfft(Z) * np.sqrt(lam))[:, :N]
    if j == 5:
        np.testing.assert_allclose(unit, Z[:, :N], atol=1e-14)
    B = np.c_[np.zeros(100), unit.cumsum(axis=1) / 2520**H]
    time = np.arange(N + 1) / 2520
    path = P / f"h{j}"
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "fine.npz", S0=S0, B=B, H=H, time=time)
    print(
        "H",
        H,
        "increment correlation",
        np.corrcoef(unit[:, :-1].ravel(), unit[:, 1:].ravel())[0, 1],
    )
