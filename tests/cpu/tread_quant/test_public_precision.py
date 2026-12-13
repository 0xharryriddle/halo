"""Public files carry fixed-point floats, so a one-ULP libm difference between CPUs cannot change an item's digest."""

import csv
import io
import re

import numpy as np
import pytest

from tread_quant.families import FAMILIES
from tread_quant.families.base import PUBLIC_DECIMALS
from tread_quant.items import CLEAN_TWIN, TRAP

FLOAT = re.compile(r"-?\d+\.(\d+)(?:e[-+]?\d+)?")


# The adjusted corporate-actions closes are a chain of IEEE additions, products and quotients over 6-decimal closes: exact
# on every CPU, and kept at full precision so both views settle to the same ledger.
FIXED = [
    (family, variant)
    for family in ("return-algebra", "no-edge", "corporate-actions", "survivorship")
    for variant in (TRAP, CLEAN_TWIN)
    if (family, variant) != ("corporate-actions", CLEAN_TWIN)
]


@pytest.mark.parametrize(("family", "variant"), FIXED)
def test_public_floats_have_at_most_ten_decimals(family, variant):
    item = FAMILIES[family].build(11, variant)
    for name, text in item.files.items():
        cells = (cell for row in csv.reader(io.StringIO(text)) for cell in row)
        for cell in cells:
            match = FLOAT.fullmatch(cell)
            assert match is None or len(match.group(1)) <= PUBLIC_DECIMALS, (name, cell)


@pytest.mark.parametrize("variant", [TRAP, CLEAN_TWIN])
def test_return_algebra_digest_survives_a_one_ulp_expm1(monkeypatch, variant):
    family = FAMILIES["return-algebra"]
    before = family.build(11, variant).public_digest()
    expm1 = np.expm1
    monkeypatch.setattr(np, "expm1", lambda x: np.nextafter(expm1(x), np.inf))
    assert family.build(11, variant).public_digest() == before


@pytest.mark.parametrize("variant", [TRAP, CLEAN_TWIN])
def test_survivorship_digest_survives_a_one_ulp_price_path(monkeypatch, variant):
    family = FAMILIES["survivorship"]
    before = family.build(11, variant).public_digest()
    cumprod = np.cumprod
    monkeypatch.setattr(np, "cumprod", lambda *a, **k: np.nextafter(cumprod(*a, **k), np.inf))
    assert family.build(11, variant).public_digest() == before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
