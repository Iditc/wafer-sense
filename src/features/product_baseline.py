"""Week 6, day 18 (per-product baseline): compare each lot with lots of ITS product.

Day 18 showed lot numbers are grouped by product (die size), and 32-58% of
the lot-to-lot spread of a defect type is between products. One baseline for
the whole fab treats a product that often shows Edge-Ring like any other, so
its normal lots look odd and real excursions elsewhere look normal.
Here the rate test gets a per-product mean rate:
  mu_p  = (wafers of the type in product p + PRIOR * mu) / (wafers of p + PRIOR)
          (shrunk toward the fab-wide mu, so small products stay near it)
  kappa = how much lots of one product still differ (one value per type,
          maximum likelihood on train lots given their product's mu_p)
  lot rate ~ Beta(mu_p * kappa, (1 - mu_p) * kappa); p = P(at least k of n).
Products not seen in train use the fab-wide mu.
Used by excursion.py; compared with the fab-wide baseline in product_compare.py.
"""

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.config import WAFERS_PARQUET
from src.data.plot_utils import DEFECTS

PRIOR = 200  # wafers of pseudo-data pulling a product's rate toward the fab-wide rate


def lot_products() -> pd.Series:
    """Product (die size) of each lot."""
    df = pd.read_parquet(WAFERS_PARQUET, columns=["lot_name", "die_size"])
    return df.groupby("lot_name")["die_size"].first()


def product_means(
    k: pd.Series, n: pd.Series, product: pd.Series
) -> tuple[pd.Series, float]:
    """Shrunk per-product mean rate and the fab-wide rate, from train lots."""
    mu = float(k.sum() / n.sum())
    grp = pd.DataFrame({"k": k, "n": n, "p": product}).groupby("p")[["k", "n"]].sum()
    return (grp["k"] + PRIOR * mu) / (grp["n"] + PRIOR), mu


def fit_kappa(k: np.ndarray, n: np.ndarray, mu: np.ndarray) -> float:
    """Maximum-likelihood concentration of lot rates around their product's mean."""
    mu = np.clip(mu, 1e-6, 1 - 1e-6)

    def nll(log_kappa: float) -> float:
        kappa = np.exp(log_kappa)
        return -float(stats.betabinom.logpmf(k, n, mu * kappa, (1 - mu) * kappa).sum())

    res = optimize.minimize_scalar(nll, bounds=(-6, 8), method="bounded")
    return float(np.exp(res.x))


def fit(counts: pd.DataFrame, product: pd.Series) -> dict[str, dict]:
    """Per type: fab-wide mu, per-product mu and kappa, fitted on train lots."""
    train = counts[counts["split"] == "train"]
    prod = product.reindex(train.index)
    out = {}
    for t in DEFECTS:
        mus, mu = product_means(train[t], train["n"], prod)
        mu_lot = prod.map(mus).fillna(mu).to_numpy()
        out[t] = {
            "mu": mu,
            "mu_product": mus,
            "kappa": fit_kappa(train[t].to_numpy(), train["n"].to_numpy(), mu_lot),
        }
    return out


def rate_pvalues(
    det: pd.DataFrame, base: dict[str, dict], product: pd.Series
) -> np.ndarray:
    """Per-product rate p-value for each (lot, type) row of a detection table."""
    base_lot = (
        det["lot_name"].str.split("|").str[0]
    )  # injected lots keep their source lot's product
    prod = base_lot.map(product)
    p = np.ones(len(det))
    for t, b in base.items():
        m = (det["type"] == t).to_numpy()
        mu = np.clip(
            prod[m].map(b["mu_product"]).fillna(b["mu"]).to_numpy(), 1e-6, 1 - 1e-6
        )
        k, n = det.loc[m, "k"].to_numpy(), det.loc[m, "n"].to_numpy()
        p[m] = stats.betabinom.sf(k - 1, n, mu * b["kappa"], (1 - mu) * b["kappa"])
    return p
