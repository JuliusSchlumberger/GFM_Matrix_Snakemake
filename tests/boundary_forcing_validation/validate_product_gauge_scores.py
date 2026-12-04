"""studies/boundary_forcing/product_gauge_scores.py on synthetic scores."""

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "studies" / "boundary_forcing"))
from product_gauge_scores import MEASURES, acceptance  # noqa: E402


def test_a_case_fails_when_one_measure_leaves_the_tolerance() -> None:
    gauge = {f"gauge_{m}": 10.0 for m in (*MEASURES, "ex090", "ex075")}
    good = {m: 11.0 for m in (*MEASURES, "ex090", "ex075")}
    rows = [{"file_name": f, "rp": rp, **good, **gauge} for f in ("a", "b") for rp in (2, 100)]
    scores = pd.DataFrame(rows)
    scores.loc[scores.rp == 100, "nb24"] = 12.0
    sites = pd.DataFrame({"gesla_harm__spring_range_m": [0.5, 0.8]}, index=["a", "b"])
    table = acceptance(scores, sites).set_index("rp")
    assert table.passed.to_dict() == {2: True, 100: False}
    assert table.n_sites.tolist() == [2, 2]
