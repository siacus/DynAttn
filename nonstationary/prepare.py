"""Apply the log drift 0.58 and unit volatility before subsampling."""

from pathlib import Path
import numpy as np

for j, num_falls in zip((5, 7, 9), (40, 37, 32)):
    path = Path(__file__).resolve().parent / "data" / f"h{j}"
    with np.load(path / "fine.npz") as gen:
        t = gen["time"]
        assert gen["H"] == j / 10 and gen["B"].shape == (100, 5331)
        np.testing.assert_array_equal(t, np.arange(5331) / 2520)
        levels = gen["S0"][:, None] * np.exp(0.58 * t + gen["B"])
    daily = levels[:, ::10]
    assert (
        daily.shape == (100, 534) and (levels > 0).all() and np.isfinite(levels).all()
    )
    assert sum(daily[:, -1] < daily[:, 503]) == num_falls
    np.save(path / "prefix.npy", daily[:, 394:504].copy())
    np.save(path / "test.npy", daily[:, 504:].copy())
    print("H", j / 10, "ending below forecast origin", num_falls)
