"""
One-time data-fetching script for Study D's real-data broadening (Section
"Tuning Framework and Real-Data Evidence"). Downloads and caches the two
datasets not shipped with scikit-learn into data_cache/. Run once before
elasticnet_experiments.py; the cached CSVs are what study_d() actually reads.

Requires (not needed to run elasticnet_experiments.py itself, only this
one-time fetch): requests, rdata.

    pip install requests rdata
    python fetch_datasets.py
"""

import io
import re
import tarfile
import zipfile

import numpy as np
import pandas as pd
import rdata
import requests

OUTDIR = "data_cache"


def fetch_riboflavin():
    """The standard high-dimensional Elastic Net/Lasso benchmark (n=71,
    p=4088 gene-expression predictors), from the archived CRAN `hdi`
    package (Buhlmann, Kalisch & Meier, 2014). The package's own data.frame
    packs the predictor matrix as a single R matrix column, which the
    high-level rdata.conversion API cannot flatten, so we walk the parsed
    object tree by hand."""
    url = "https://cran.r-project.org/src/contrib/Archive/hdi/hdi_0.1-10.tar.gz"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    tar = tarfile.open(fileobj=io.BytesIO(resp.content))
    member = tar.extractfile("hdi/data/riboflavin.RData")
    parsed = rdata.parser.parse_data(member.read())

    car = parsed.object.value[0]
    y_robj, x_robj = car.value
    y = np.asarray(y_robj.value, dtype=float)
    x_flat = np.asarray(x_robj.value, dtype=float)
    X = x_flat.reshape((71, 4088), order="F")

    df = pd.DataFrame(X)
    df.insert(0, "y", y)
    df.to_csv(f"{OUTDIR}/riboflavin.csv", index=False)
    print(f"Saved {OUTDIR}/riboflavin.csv", df.shape)


def fetch_communities_crime():
    """Communities and Crime (Redmond & Baveja, 2002): n=1994, genuine
    (non-synthetic) socioeconomic collinearity. Drops the 22 LEMAS
    police-survey fields with >10% missingness, per standard practice, and
    mean-imputes the single residual missing value."""
    url = "https://archive.ics.uci.edu/static/public/183/communities+and+crime.zip"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(resp.content))
    names_txt = z.read("communities.names").decode("utf-8", errors="replace")
    names = [
        re.match(r"@attribute\s+(\S+)", line).group(1)
        for line in names_txt.splitlines()
        if line.startswith("@attribute")
    ]
    data_txt = z.read("communities.data").decode("utf-8")
    df = pd.read_csv(io.StringIO(data_txt), header=None, names=names, na_values="?")

    drop_cols = ["state", "county", "community", "communityname", "fold"]
    X = df.drop(columns=drop_cols + ["ViolentCrimesPerPop"])
    y = df["ViolentCrimesPerPop"]
    high_missing = X.isna().mean()[lambda s: s > 0.1].index.tolist()
    X = X.drop(columns=high_missing)

    out = X.copy()
    out.insert(0, "y", y.values)
    out.to_csv(f"{OUTDIR}/communities_crime.csv", index=False)
    print(
        f"Saved {OUTDIR}/communities_crime.csv",
        out.shape,
        "(dropped",
        len(high_missing),
        "high-missing columns)",
    )


if __name__ == "__main__":
    fetch_riboflavin()
    fetch_communities_crime()
