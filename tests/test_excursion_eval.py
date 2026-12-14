"""Tests of the injected-excursion evaluation (week 6, day 18)."""

import numpy as np
import pandas as pd

from src.features import excursion as ex
from src.features import excursion_eval as ev


def clean_lot(name: str = "L", n: int = 25) -> pd.DataFrame:
    """A lot of n O.K. wafers, indices given in reverse to test sorting."""
    return pd.DataFrame(
        {
            "lot_name": [name] * n,
            "wafer_index": list(range(n, 0, -1)),
            "split": ["val"] * n,
            "label": [None] * n,
            "pred_name": ["none"] * n,
        }
    )


def test_inject_run_turns_m_consecutive_wafers():
    """A run injection changes exactly m wafers in a row; the input is untouched."""
    lot = clean_lot()
    out = ev.inject(
        lot, "Center", 5, "run", np.array(["Center"]), np.random.default_rng(0), "X"
    )
    hit = np.flatnonzero(out["pred_name"].to_numpy() == "Center")
    assert len(hit) == 5 and np.all(np.diff(hit) == 1)
    assert out["wafer_index"].is_monotonic_increasing and (out["lot_name"] == "X").all()
    assert (lot["pred_name"] == "none").all()


def test_inject_spread_uses_donor_predictions():
    """Spread injection changes m wafers to the donors' predicted classes (misses included)."""
    donors = np.array(["none", "Scratch"])
    out = ev.inject(
        clean_lot(), "Scratch", 8, "spread", donors, np.random.default_rng(1), "Y"
    )
    assert set(out["pred_name"]) <= {"none", "Scratch"}
    assert (out["pred_name"] == "Scratch").sum() <= 8


def test_quiet_lots_drop_small_and_alerted_lots():
    """Only lots with enough wafers and no low p-value are kept."""
    pred = pd.concat([clean_lot("A"), clean_lot("B"), clean_lot("C", 5)])
    det = pd.DataFrame(
        {"lot_name": ["B"], "type": ["Center"], "rate_p": [0.001], "run_p": [1.0]}
    )
    assert ev.quiet_lots(pred, det).tolist() == ["A"]


def test_operating_level_is_the_largest_within_budget():
    """Pick the loosest level whose 'either' alert share fits the budget."""
    shares = {
        "0.01": {"either": 0.07},
        "0.001": {"either": 0.018},
        "0.0001": {"either": 0.005},
    }
    assert ev.operating_level(shares) == 0.001


def test_a_long_injected_run_is_caught_by_the_run_test():
    """Six consecutive Center wafers in a clean lot of 25: the run test alerts."""
    lot = ev.inject(
        clean_lot(),
        "Center",
        6,
        "run",
        np.array(["Center"]),
        np.random.default_rng(2),
        "Z",
    )
    params = {t: (0.06, 1.7) for t in ex.DEFECTS}
    truth = pd.DataFrame(
        {"lot_name": ["Z"], "type": ["Center"], "kind": ["run"], "m": [6]}
    )
    hits = ev.caught(ex.detect(lot, params), truth, 1e-3)
    assert bool(hits["by_run"].iloc[0]) and bool(hits["by_either"].iloc[0])


def test_alert_on_another_type_is_not_a_catch():
    """An alert for Scratch does not count as catching an injected Center."""
    det = pd.DataFrame(
        {"lot_name": ["Z"], "type": ["Scratch"], "rate_p": [1e-9], "run_p": [1e-9]}
    )
    truth = pd.DataFrame(
        {"lot_name": ["Z"], "type": ["Center"], "kind": ["run"], "m": [6]}
    )
    assert not ev.caught(det, truth, 1e-3)["by_either"].iloc[0]


def test_tradeoff_gives_one_row_per_level_with_shares_and_catches():
    """Looser levels alert on more real lots and catch at least as many injections."""
    val_det = pd.DataFrame(
        {
            "lot_name": ["A", "B"],
            "type": ["Center"] * 2,
            "rate_p": [1e-2, 1e-5],
            "run_p": [1.0, 1.0],
        }
    )
    truth = pd.DataFrame(
        {"lot_name": ["Z"], "type": ["Center"], "kind": ["run"], "m": [6]}
    )
    inj_det = pd.DataFrame(
        {"lot_name": ["Z"], "type": ["Center"], "rate_p": [1.0], "run_p": [1e-4]}
    )
    rows = ev.tradeoff(val_det, 10, inj_det, truth)
    assert len(rows) == len(ev.LEVELS)
    shares = [r["alert_share"] for r in rows]
    assert shares == sorted(shares, reverse=True) and shares[0] == 0.2
    assert rows[0]["run_6"] == 1.0 and rows[-1]["run_6"] == 0.0
