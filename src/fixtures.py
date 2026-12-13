"""In-memory software fixtures generated from a fixed pseudorandom seed."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .design import Design, ExpressionSource, frozen, sha


@lru_cache(maxsize=1)
def fixture_design():
    """Create a repeatable six-arm design using only synthetic group identifiers."""
    return Design(frozen.generate())


def fixture_source(seed=934, p=64):
    """Construct a small test matrix with missing values, ties and a constant column."""
    if p < 20:
        raise ValueError("Need at least twenty fixture columns")
    d = fixture_design()
    r = np.random.Generator(np.random.PCG64(seed))
    data = r.normal(size=(246, p))
    data[::31, 3] = np.nan
    data[:, 4] = np.round(data[:, 4], 0)
    data[:, -1] = 0
    # A numerical placeholder for exercising the predeclared single-column path.
    genes = ["1113"] + [f"fixture-gene-{i:03d}" for i in range(1, p)]
    frame = pd.DataFrame(data, index=frozen.synthetic_ids(), columns=genes)
    fp = sha(data.tobytes() + "|".join(genes).encode())
    source = ExpressionSource(d, frame, "synthetic", fp)
    source.seed, source.p = seed, p
    return source
