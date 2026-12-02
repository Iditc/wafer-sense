"""Tests of the day 9 label check."""

import numpy as np

from src.active import label_check as lc
from src.data.plot_utils import CLASSES


def test_suspect_needs_model_and_neighbors_to_agree():
    """Flag only when both reject the label for the same class, confidently."""
    y = np.array([1, 1, 1, 1, 1])
    pred = np.array([2, 2, 2, 1, 2])
    prob = np.array([0.95, 0.95, 0.80, 0.99, 0.99])
    vote = np.array([2, 3, 2, 2, 2])
    share = np.array([1.0, 1.0, 1.0, 1.0, 0.6])
    rows, _ = lc.find_suspects(y, pred, prob, vote, share)
    # row 1: neighbors pick another class; row 2: model unsure; row 3: model agrees
    # with the label; row 4: only 3 of 5 neighbors agree
    assert rows.tolist() == [0]


def test_suspects_ranked_by_score():
    """Higher probability x neighbor share comes first."""
    y = np.zeros(3, dtype=int)
    pred = np.ones(3, dtype=int)
    rows, score = lc.find_suspects(
        y, pred, np.array([0.91, 0.99, 0.95]), pred, np.array([1.0, 0.8, 1.0])
    )
    assert rows.tolist() == [2, 0, 1] and np.all(np.diff(score) <= 0)


def test_neighbor_vote_majority_and_share():
    """A query next to four class-3 wafers and one class-5 wafer votes 3 with 0.8."""
    gallery = np.array([[1.0, 0.0]] * 4 + [[0.9, 0.1], [0.0, 1.0]])
    labels = np.array([3, 3, 3, 3, 5, 0])
    vote, share = lc.neighbor_vote(np.array([[1.0, 0.0]]), gallery, labels, k=5)
    assert vote.tolist() == [3] and share.tolist() == [0.8]


def test_share_by_class_counts():
    """Every class is listed; counts match the suspects' labels."""
    y = np.array([0, 0, 0, 1, 1])
    table = lc.share_by_class(y, np.array([0, 3]))
    assert len(table) == len(CLASSES)
    assert table["O.K."] == {"wafers": 3, "suspects": 1, "share": 0.3333}
    assert table["Center"]["suspects"] == 1


def test_predict_returns_class_and_probability():
    """The head's largest logit wins; probabilities lie in (0, 1]."""
    head = (np.eye(len(CLASSES), 4), np.zeros(len(CLASSES)))
    pred, prob = lc.predict(np.array([[0.0, 5.0, 0.0, 0.0]]), head)
    assert pred.tolist() == [1] and 0 < prob[0] <= 1
