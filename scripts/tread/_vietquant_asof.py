"""Query the pinned fundamentals source in a Python process with site-packages disabled."""

import argparse
import io
import json
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned VietQuant Git checkout; tape, cutoffs and assets on stdin")
    source = parser.parse_args().source
    sys.path.insert(0, str(source))
    fundamentals = import_module("vietquant.data.fundamentals")
    for name in ("vietquant.data.fundamentals", "vietquant.core.identity"):
        if Path(sys.modules[name].__file__) != source / (name.replace(".", "/") + ".py"):
            raise SystemExit(f"{name} did not load from the pinned Git source")

    tape, cutoffs, assets = json.load(sys.stdin)
    store = fundamentals.load_fundamentals_csv(io.StringIO(tape))
    times = [datetime.fromisoformat(cutoff) for cutoff in cutoffs]
    columns = [
        [None if row is None else float(row.value) for row in store.asof_many(asset, "surprise", times)]
        for asset in assets
    ]
    print(json.dumps(list(zip(*columns, strict=True)), allow_nan=False))


if __name__ == "__main__":
    main()
