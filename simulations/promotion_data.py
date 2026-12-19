"""Single synthetic Promotions series from the specified TimesFM notebook."""

from io import StringIO

import numpy as np
import pandas as pd

SEEDS = (101, 123, 202, 303, 404, 456, 505, 606, 707, 789)


def data():
    t = np.arange(2560)
    calendar = np.zeros(len(t))
    for a, b in [(1130, 1180), (2250, 2290), (2320, 2355)]:
        calendar[a:b] = 1
    noise = np.random.RandomState(42).standard_normal(len(t))
    y = (1 + 4 * calendar) * (2 + np.sin(t / 20) + 0.15 * noise)
    # Replicate the CSV round trip used on the original synthetic series.
    frame = pd.DataFrame(dict(value=y, promotion=calendar))
    read = pd.read_csv(StringIO(frame.to_csv(index=False)))
    return read.value.to_numpy(), read.promotion.to_numpy()


def disk_gate(folder):
    import shutil

    if shutil.disk_usage(folder).free < 0.5 * 2**30:
        raise OSError("Less than 0.5 GiB free on the result filesystem")


def inputs(y, c, indices, center, scale):
    # Each token pairs Y[j-1] with the known promotion at j.
    # At target i, max Y index is i-1; max promotion index is i.
    return np.stack(
        [np.column_stack(((y[i - 10 : i] - center) / scale, c[i - 9 : i + 1])) for i in indices]
    )
