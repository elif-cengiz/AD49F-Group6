"""
Clustering: which stocks are playing the same bet? (Member B)
"""
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.config import K_OVERRIDE, K_RANGE, TICKERS


class UndefinedCorrelationError(ValueError):
    """Return observations do not define a complete Pearson distance matrix."""


def _return_values(window: pd.DataFrame, min_assets: int) -> np.ndarray:
    if not isinstance(window, pd.DataFrame):
        raise ValueError("Returns must be a pandas DataFrame")
    if window.shape[0] < 2 or window.shape[1] < min_assets:
        raise ValueError(f"Returns require at least two observations and {min_assets} asset(s)")
    if not window.columns.is_unique:
        raise ValueError("Return tickers must be unique")
    if not all(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype)
               for dtype in window.dtypes):
        raise ValueError("Returns must be real numeric observations")
    values = window.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise UndefinedCorrelationError("Returns contain missing or nonfinite observations")
    return values


def corr_distance(r: pd.DataFrame) -> np.ndarray:
    """Return the Pearson distance d = sqrt(0.5 * (1 - rho)) in ticker order.

    Requires at least two observations and two uniquely named, nonconstant assets
    with complete, finite real returns.
    """
    values = _return_values(r, min_assets=2)
    if np.any(np.all(values == values[0], axis=0)):
        raise UndefinedCorrelationError("Pearson correlation is undefined for constant-return assets")
    c = r.corr(method="pearson").to_numpy()
    if not np.isfinite(c).all():
        raise UndefinedCorrelationError("Pearson correlation matrix contains undefined values")
    if np.any(np.abs(c) > 1 + 1e-12):
        raise ValueError("Pearson correlations must lie in [-1, 1]")
    d = np.sqrt(0.5 * (1 - np.clip(c, -1, 1)))
    np.fill_diagonal(d, 0)
    return d


def _validate_k(k: int, n_assets: int) -> None:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or not 1 <= k <= n_assets:
        raise ValueError(f"k must be an integer between 1 and the number of assets ({n_assets})")


def _hierarchy(returns: pd.DataFrame, method: str):
    d = corr_distance(returns)
    return linkage(squareform(d, checks=True), method=method), d


def hier_labels(r: pd.DataFrame, k: int, method: str = "average"):
    """Return (labels, linkage, distances) in ticker order, with at most k groups.

    Requests from 1 through the number of assets are valid. Tied merge distances
    can produce fewer groups than requested.
    """
    Z, d = _hierarchy(r, method)
    _validate_k(k, len(d))
    return fcluster(Z, k, criterion="maxclust"), Z, d


def silhouette_scores(train: pd.DataFrame, method: str = "average") -> dict:
    """Score configured training cuts by requested k when the realized count is valid."""
    Z, d = _hierarchy(train, method)
    n_assets = len(d)
    out = {}
    for k in K_RANGE:
        if k > n_assets:
            continue
        lab = fcluster(Z, k, criterion="maxclust")
        if 2 <= np.unique(lab).size < n_assets:
            out[k] = float(silhouette_score(d, lab, metric="precomputed"))
    return out


def choose_k(train: pd.DataFrame) -> int:
    """Choose k using training silhouettes or the predeclared K_OVERRIDE."""
    if K_OVERRIDE is not None:
        _validate_k(K_OVERRIDE, len(corr_distance(train)))
        return int(K_OVERRIDE)
    sc = silhouette_scores(train)
    if not sc:
        raise ValueError("No valid training silhouette: need at least two realized clusters and fewer than assets")
    return max(sc, key=sc.get)


def cluster_weights_from_labels(window: pd.DataFrame, labels) -> pd.Series:
    """Return finite, nonnegative weights summing to one in window column order.

    Supply at least two complete, finite real return observations per unique
    ticker, with strictly positive finite sample volatility (ddof=1). Provide a
    Series indexed by exactly those tickers, or one positional label per column
    from hier_labels. Cluster IDs must be nonempty strings or finite real numbers.
    Each realized cluster receives equal capital, split by inverse volatility.
    """
    values = _return_values(window, min_assets=1)
    if isinstance(labels, pd.Series):
        if (not labels.index.is_unique or len(labels) != window.shape[1]
                or not window.columns.isin(labels.index).all()):
            raise ValueError("Label tickers must uniquely match return tickers")
        labels = labels.reindex(window.columns).to_numpy()
    else:
        labels = np.asarray(labels, dtype=object)
        if labels.ndim != 1 or len(labels) != window.shape[1]:
            raise ValueError("Provide one cluster label per ticker")

    for label in labels:
        if isinstance(label, str) and label.strip():
            continue
        if isinstance(label, Integral) or (isinstance(label, (float, np.floating)) and np.isfinite(label)):
            continue
        raise ValueError("Cluster labels must be nonempty strings or finite real numbers")

    with np.errstate(over="ignore", invalid="ignore"):
        sample_vol = values.std(axis=0, ddof=1)
    if (np.any(np.all(values == values[0], axis=0))
            or not np.isfinite(sample_vol).all() or not (sample_vol > 0).all()):
        raise ValueError("Sample volatility must be finite and strictly positive for every asset")
    vol = pd.Series(sample_vol, index=window.columns)

    codes, clusters = pd.factorize(labels)
    # Scaling by the cluster minimum preserves inverse-volatility ratios without taking 1 / vol.
    relative_inverse_vol = vol.groupby(codes).transform("min") / vol
    weights = relative_inverse_vol / relative_inverse_vol.groupby(codes).transform("sum") / len(clusters)
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12)):
        raise ValueError("Cluster weights must be finite, nonnegative, and sum to one")
    return weights


def cluster_risk_weights(window: pd.DataFrame, k: int, method: str = "average") -> pd.Series:
    """Fit clusters and weights using only the supplied historical estimation window.

    Uses the inputs of hier_labels and the volatility contract of
    cluster_weights_from_labels. Equal capital is based on the realized group count.
    """
    labels, _, _ = hier_labels(window, k, method=method)
    return cluster_weights_from_labels(window, labels)


def stability(train: pd.DataFrame, test: pd.DataFrame, k: int) -> float:
    """How similar are the clusters when the same method is run on the train and test periods separately? (ARI)"""
    return float(adjusted_rand_score(hier_labels(train, k)[0], hier_labels(test, k)[0]))


def sector_agreement(train: pd.DataFrame, k: int) -> float:
    sectors = pd.factorize(pd.Series([TICKERS.get(t, t) for t in train.columns]))[0]
    return float(adjusted_rand_score(hier_labels(train, k)[0], sectors))


def act2(rets, vecs=None):
    import matplotlib.pyplot as plt
    from src.data import split
    from src.plotting import savefig

    print("\n=== ACT 2 — Which bets? Clustering ===")
    train, test = split(rets)
    sc = silhouette_scores(train)
    print("  Silhouette (training):", {k: round(v, 3) for k, v in sc.items()})
    best = sorted(sc.items(), key=lambda kv: -kv[1])[:2]
    if len(best) == 2 and best[0][1] - best[1][1] < 0.01:
        print(f"  Warning: k={best[0][0]} and k={best[1][0]} scored almost the same; justify the choice economically.")
    k = choose_k(train)
    labels, Z, _ = hier_labels(train, k)
    groups = pd.Series(labels, index=train.columns)
    realized = groups.nunique()
    print(f"  Chosen k = {k}{' (K_OVERRIDE)' if K_OVERRIDE else ''}")
    if realized < k:
        print(f"  Tied merge distances yielded {realized} clusters.")
    print(f"  Stability (train–test ARI): {stability(train, test, k):.2f}   (1 = identical, 0 = random)")
    print(f"  Agreement with sector labels (ARI): {sector_agreement(train, k):.2f}")
    for c in sorted(groups.unique()):
        m = groups[groups == c].index
        print(f"   Cluster {c}: " + ", ".join(f"{t.replace('.IS', '')} ({TICKERS.get(t, '?')})" for t in m))
    singles = [t.replace(".IS", "") for c in groups.unique() if (groups == c).sum() == 1 for t in groups[groups == c].index]
    if singles:
        print(f"  Warning: single-stock clusters {singles}. Each gets a large weight in the cluster-balanced portfolio.")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    threshold = Z[-(realized - 1), 2] if realized > 1 else np.nextafter(Z[-1, 2], np.inf)
    dendrogram(Z, labels=[t.replace(".IS", "") for t in train.columns], ax=ax,
               color_threshold=threshold, leaf_rotation=90)
    ax.set_ylabel("Correlation distance")
    ax.set_title(f"The stocks split into {realized} risk groups (training period)")
    savefig("2a_dendrogram.png")

    if vecs is not None:
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for t in train.columns:
            x, y = vecs.loc[t, "PC1"], vecs.loc[t, "PC2"]
            ax.scatter(x, y, color=cmap((groups[t] - 1) % 10), s=60)
            ax.annotate(t.replace(".IS", ""), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xlabel("PC1 weight (market)"); ax.set_ylabel("PC2 weight")
        ax.set_title("Stock map: colour = cluster, position = PCA")
        savefig("2b_pca_map.png")
    return k, groups
