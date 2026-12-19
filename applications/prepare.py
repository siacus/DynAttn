"""Retrieve only the public source files needed for sections 5 and 6.1–6.2."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import io
import zipfile
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "usbirths": (
        "https://zenodo.org/records/4656049/files/us_births_dataset.zip",
        "cca9ebce263e6a8cd7c776c002e01ff1f904d8bce5dd2c8103cbed8bc6f8b391",
    ),
    "covid": (
        "https://huggingface.co/datasets/Salesforce/GiftEval/resolve/"
        "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0/covid_deaths/data-00000-of-00001.arrow",
        "867d9fda8f2bead714a4a4878d80c7383164243c5be5c93bb8061cd2e60cfbd1",
    ),
    "california": (
        "https://raw.githubusercontent.com/j-hai/synth-stata/main/s/smoking.dta",
        "3a9b6ead5803a86b0f22adc3fb71fac5ed2a8eba6620f745660a520acf3d68b5",
    ),
}


def prepare(dataset, source=None):
    url, digest = SOURCES[dataset]
    if source:
        payload = source.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(
            f"{dataset} file differs from the paper input. Check the source revision."
        )
    if dataset == "california":
        path = ROOT / "california" / "smoking.dta"
        path.write_bytes(payload)
    else:
        folder = ROOT / "data"
        folder.mkdir(exist_ok=True)
        path = folder / f"{dataset}.csv"
        if dataset == "usbirths":
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                text = archive.read("us_births_dataset.tsf").decode()
            numbers = text.split("@data")[1].strip().split(":", 2)[2]
            y = np.array([int(x) for x in numbers.split(",")])
            assert len(y) == 7305 and np.all(y > 0)
            frame = pd.DataFrame(
                {"value": y}, index=pd.date_range("1969-01-01", periods=7305)
            )
        else:
            import pyarrow as pa

            table = pa.ipc.open_stream(payload).read_all()
            series = {}
            for row in table.to_pylist():
                assert row["freq"] == "D" and str(row["start"])[:10] == "2020-01-22"
                series[row["item_id"]] = np.array(row["target"], dtype=float)
            assert list(series) == [f"T{i}" for i in range(1, 267)]
            frame = pd.DataFrame(series, index=pd.date_range("2020-01-22", periods=212))
            assert np.isfinite(frame.to_numpy()).all()
        frame.to_csv(path, index_label="date")
    print(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(SOURCES))
    parser.add_argument(
        "--source", type=Path, help="Local copy of the original source file"
    )
    args = parser.parse_args()
    prepare(args.dataset, args.source)
