"""Tests of the lot-neighbor view of the label check (day 9)."""

import pandas as pd

from src.active import lot_support as ls


def lot_meta() -> pd.DataFrame:
    """One lot of 8 wafers (indices 1-8) and one wafer of another lot."""
    return pd.DataFrame(
        {
            "lot_name": ["A"] * 8 + ["B"],
            "wafer_index": [1, 2, 3, 4, 5, 6, 7, 8, 4],
            "y": [2, 2, -1, 1, 2, 0, 0, 2, 2],
        },
        index=pd.Index(range(100, 109), name="wafer_id"),
    )


def test_window_excludes_self_far_wafers_and_other_lots():
    """Wafer index 4: neighbors 1-3 and 5-7, unlabeled index 3 not counted."""
    support = ls.lot_support(lot_meta(), 103, model_class=2, label_class=1)
    assert support == {
        "lot_labeled": 5,
        "lot_defects": 3,
        "lot_backs_model": 3,
        "lot_backs_label": 0,
    }


def test_first_wafer_of_a_lot_uses_only_later_wafers():
    """Index 1 has no earlier wafers: only indices 2-4 count."""
    support = ls.lot_support(lot_meta(), 100, model_class=2, label_class=1)
    assert support == {
        "lot_labeled": 2,
        "lot_defects": 2,
        "lot_backs_model": 1,
        "lot_backs_label": 1,
    }


def test_ok_neighbors_do_not_vote():
    """Model says O.K. (index 7): the O.K. neighbor at index 6 is not a vote."""
    support = ls.lot_support(lot_meta(), 106, model_class=0, label_class=2)
    assert support == {
        "lot_labeled": 4,
        "lot_defects": 3,
        "lot_backs_model": 0,
        "lot_backs_label": 2,
    }


def test_tiers():
    """Lot backs model -> strong; backs label -> lot_consistent; tie or few -> medium."""
    assert (
        ls.tier({"lot_labeled": 4, "lot_backs_model": 3, "lot_backs_label": 1})
        == "strong"
    )
    assert (
        ls.tier({"lot_labeled": 4, "lot_backs_model": 0, "lot_backs_label": 2})
        == "lot_consistent"
    )
    assert (
        ls.tier({"lot_labeled": 4, "lot_backs_model": 1, "lot_backs_label": 1})
        == "medium"
    )
    assert (
        ls.tier({"lot_labeled": 1, "lot_backs_model": 1, "lot_backs_label": 0})
        == "medium"
    )
