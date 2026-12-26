"""
sar.py - structure-activity analysis for a congeneric series: Hansch and
Free-Wilson models, substituent constants, matched molecular pairs, activity
cliffs, and the resistance-index arithmetic specific to antimalarial
4-aminoquinolines.

The 4-aminoquinolines are the worked case because the series has a property
that makes it instructive: chloroquine resistance is mediated by PfCRT, an
efflux transporter, so the relationship between structure and activity is
different in a resistant strain than in a sensitive one. A compound can be
optimised to look excellent against 3D7 and gain nothing against Dd2. The
resistance index is therefore the response to model, not potency alone.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------
# Substituent constants
# ----------------------------------------------------------------------------

# Hansch pi (lipophilicity), Hammett sigma-para and sigma-meta (electronic),
# molar refractivity MR (bulk/polarisability), Taft Es (steric).
SUBSTITUENTS: dict[str, dict[str, float]] = {
    "H":      {"pi": 0.00, "sigma_p": 0.00, "sigma_m": 0.00, "MR": 1.03, "Es": 0.00},
    "F":      {"pi": 0.14, "sigma_p": 0.06, "sigma_m": 0.34, "MR": 0.92, "Es": -0.46},
    "Cl":     {"pi": 0.71, "sigma_p": 0.23, "sigma_m": 0.37, "MR": 6.03, "Es": -0.97},
    "Br":     {"pi": 0.86, "sigma_p": 0.23, "sigma_m": 0.39, "MR": 8.88, "Es": -1.16},
    "I":      {"pi": 1.12, "sigma_p": 0.18, "sigma_m": 0.35, "MR": 13.94, "Es": -1.40},
    "CH3":    {"pi": 0.56, "sigma_p": -0.17, "sigma_m": -0.07, "MR": 5.65, "Es": -1.24},
    "C2H5":   {"pi": 1.02, "sigma_p": -0.15, "sigma_m": -0.07, "MR": 10.30, "Es": -1.31},
    "CF3":    {"pi": 0.88, "sigma_p": 0.54, "sigma_m": 0.43, "MR": 5.02, "Es": -2.40},
    "OCH3":   {"pi": -0.02, "sigma_p": -0.27, "sigma_m": 0.12, "MR": 7.87, "Es": -0.55},
    "OH":     {"pi": -0.67, "sigma_p": -0.37, "sigma_m": 0.12, "MR": 2.85, "Es": -0.55},
    "NH2":    {"pi": -1.23, "sigma_p": -0.66, "sigma_m": -0.16, "MR": 5.42, "Es": -0.61},
    "NO2":    {"pi": -0.28, "sigma_p": 0.78, "sigma_m": 0.71, "MR": 7.36, "Es": -2.52},
    "CN":     {"pi": -0.57, "sigma_p": 0.66, "sigma_m": 0.56, "MR": 6.33, "Es": -0.51},
    "COCH3":  {"pi": -0.55, "sigma_p": 0.50, "sigma_m": 0.38, "MR": 11.18, "Es": -1.21},
    "SO2CH3": {"pi": -1.63, "sigma_p": 0.72, "sigma_m": 0.60, "MR": 13.49, "Es": -2.00},
    "N(CH3)2": {"pi": 0.18, "sigma_p": -0.83, "sigma_m": -0.16, "MR": 15.55, "Es": -1.50},
    "C6H5":   {"pi": 1.96, "sigma_p": -0.01, "sigma_m": 0.06, "MR": 25.36, "Es": -3.82},
}

CONSTANT_NAMES = ["pi", "sigma_p", "sigma_m", "MR", "Es"]


def constants(substituent: str) -> dict[str, float]:
    if substituent not in SUBSTITUENTS:
        raise KeyError(f"no constants tabulated for {substituent!r}; "
                       f"available: {', '.join(sorted(SUBSTITUENTS))}")
    return dict(SUBSTITUENTS[substituent])


def constant_matrix(substituents: list[str],
                    use: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    names = use or CONSTANT_NAMES
    X = np.array([[SUBSTITUENTS[s][n] for n in names] for s in substituents],
                 float)
    return X, list(names)


# ----------------------------------------------------------------------------
# Hansch analysis
# ----------------------------------------------------------------------------

@dataclass
class HanschModel:
    """A linear or parabolic Hansch equation with its statistics."""

    terms: list[str]
    coef: np.ndarray
    intercept: float
    se: np.ndarray
    r2: float
    r2_adj: float
    s: float                     # residual standard error
    f: float
    p: float
    n: int
    parabolic: bool = False
    pi_optimum: float | None = None

    def equation(self) -> str:
        parts = [f"log(1/C) = {self.intercept:.3f}"]
        for t, c, e in zip(self.terms, self.coef, self.se):
            parts.append(f" {c:+.3f}({e:.3f}){t}")
        tail = (f"\n  n = {self.n}, r2 = {self.r2:.3f}, "
                f"adj r2 = {self.r2_adj:.3f}, s = {self.s:.3f}, "
                f"F = {self.f:.1f}, p = {self.p:.2g}")
        if self.pi_optimum is not None:
            tail += f"\n  pi optimum = {self.pi_optimum:.2f}"
        return "".join(parts) + tail

    def __str__(self) -> str:
        return self.equation()


def hansch(X: np.ndarray, y, terms: list[str],
           parabolic_in: str | None = None) -> HanschModel:
    """Fit a Hansch equation by ordinary least squares.

    `parabolic_in` adds the square of one term. The parabolic form matters:
    activity usually rises with lipophilicity and then falls, because a
    compound too lipophilic to leave the membrane never reaches the target.
    The optimum is where the derivative vanishes, -b/2a.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    terms = list(terms)

    sq_index = None
    if parabolic_in is not None:
        sq_index = terms.index(parabolic_in)
        X = np.column_stack([X, X[:, sq_index] ** 2])
        terms = terms + [f"{parabolic_in}^2"]

    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fitted = A @ coef
    resid = y - fitted

    n, p = len(y), A.shape[1]
    dof = n - p
    ss_res = float(resid @ resid)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    r2_adj = 1.0 - (1.0 - r2) * (n - 1) / dof if dof > 0 else float("nan")
    s = float(np.sqrt(ss_res / dof)) if dof > 0 else float("nan")

    cov = s ** 2 * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.diag(cov))

    f = ((ss_tot - ss_res) / (p - 1)) / (ss_res / dof) if dof > 0 else float("inf")
    pval = float(stats.f.sf(f, p - 1, dof)) if dof > 0 else 0.0

    optimum = None
    if sq_index is not None:
        b = coef[1 + sq_index]
        a = coef[-1]
        if a < 0:
            optimum = float(-b / (2.0 * a))

    return HanschModel(terms=terms, coef=coef[1:], intercept=float(coef[0]),
                       se=se[1:], r2=r2, r2_adj=r2_adj, s=s, f=float(f),
                       p=pval, n=n, parabolic=sq_index is not None,
                       pi_optimum=optimum)


# ----------------------------------------------------------------------------
# Free-Wilson analysis
# ----------------------------------------------------------------------------

@dataclass
class FreeWilsonModel:
    """Additive substituent contributions at each position."""

    mu: float
    contributions: dict[str, dict[str, float]]
    r2: float
    s: float
    n: int

    def predict(self, substituents: dict[str, str]) -> float:
        total = self.mu
        for position, sub in substituents.items():
            total += self.contributions.get(position, {}).get(sub, 0.0)
        return total

    def report(self) -> str:
        lines = [f"mu (reference activity) = {self.mu:.3f}",
                 f"n = {self.n}, r2 = {self.r2:.3f}, s = {self.s:.3f}", ""]
        for position, subs in self.contributions.items():
            lines.append(f"  position {position}")
            for sub, val in sorted(subs.items(), key=lambda kv: -kv[1]):
                lines.append(f"    {sub:<10s} {val:+7.3f}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()


def free_wilson(rows: list[dict[str, str]], y,
                reference: dict[str, str] | None = None) -> FreeWilsonModel:
    """Fit additive per-position substituent contributions.

    Free-Wilson assumes strict additivity and so says nothing about a
    substituent it has never seen. Its value is the opposite of Hansch's: it
    needs no physicochemical constants, and a poor fit is itself the finding,
    because it means the positions interact.
    """
    y = np.asarray(y, float)
    positions = sorted({p for r in rows for p in r})
    ref = reference or {p: rows[0][p] for p in positions}

    columns: list[tuple[str, str]] = []
    for p in positions:
        for sub in sorted({r[p] for r in rows}):
            if sub != ref[p]:
                columns.append((p, sub))

    X = np.zeros((len(rows), len(columns)))
    for i, row in enumerate(rows):
        for j, (p, sub) in enumerate(columns):
            if row[p] == sub:
                X[i, j] = 1.0

    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    dof = max(1, len(y) - A.shape[1])

    contributions: dict[str, dict[str, float]] = {p: {ref[p]: 0.0}
                                                  for p in positions}
    for (p, sub), c in zip(columns, coef[1:]):
        contributions[p][sub] = float(c)

    return FreeWilsonModel(mu=float(coef[0]), contributions=contributions,
                           r2=1.0 - ss_res / ss_tot if ss_tot else 0.0,
                           s=float(np.sqrt(ss_res / dof)), n=len(y))


# ----------------------------------------------------------------------------
# Matched molecular pairs and activity cliffs
# ----------------------------------------------------------------------------

@dataclass
class MatchedPair:
    """Two compounds differing at exactly one position."""

    a: str
    b: str
    position: str
    from_sub: str
    to_sub: str
    delta: float

    def __str__(self) -> str:
        return (f"{self.a} -> {self.b}: {self.position} "
                f"{self.from_sub} -> {self.to_sub}, "
                f"delta = {self.delta:+.2f}")


def matched_pairs(names: list[str], rows: list[dict[str, str]], y
                  ) -> list[MatchedPair]:
    """Every pair differing at exactly one position."""
    y = np.asarray(y, float)
    out = []
    for i, j in combinations(range(len(rows)), 2):
        diffs = [p for p in rows[i] if rows[i][p] != rows[j][p]]
        if len(diffs) == 1:
            p = diffs[0]
            out.append(MatchedPair(names[i], names[j], p, rows[i][p],
                                   rows[j][p], float(y[j] - y[i])))
    return out


def transformation_summary(pairs: list[MatchedPair]) -> dict[str, dict]:
    """Average effect of each substituent change across the whole series.

    A transformation with a consistent sign across several pairs is a design
    rule. One with a large spread is context dependent, and the mean is
    misleading.
    """
    groups: dict[str, list[float]] = {}
    for p in pairs:
        key = f"{p.position}: {p.from_sub} -> {p.to_sub}"
        groups.setdefault(key, []).append(p.delta)
    out = {}
    for key, deltas in groups.items():
        d = np.array(deltas, float)
        out[key] = {"n": len(d), "mean": float(d.mean()),
                    "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                    "min": float(d.min()), "max": float(d.max()),
                    "consistent": bool(len(d) > 1 and np.all(np.sign(d) == np.sign(d[0])))}
    return out


def activity_cliffs(pairs: list[MatchedPair], threshold: float = 1.0
                    ) -> list[MatchedPair]:
    """Single-point changes that move activity by more than `threshold`.

    Cliffs are where the information is. A position that tolerates everything
    is not contributing to binding; a position where one atom costs two log
    units is in contact with the target, and is also the point where any
    smooth QSAR model will be at its least reliable.
    """
    return sorted([p for p in pairs if abs(p.delta) >= threshold],
                  key=lambda p: -abs(p.delta))


# ----------------------------------------------------------------------------
# Antimalarial-specific arithmetic
# ----------------------------------------------------------------------------

def resistance_index(ic50_resistant: float, ic50_sensitive: float) -> float:
    """RI = IC50(resistant) / IC50(sensitive).

    For chloroquine against Dd2 versus 3D7 this is typically 10 or more.
    An RI near 1 means the compound is not recognised by the PfCRT efflux
    mechanism, which is the property worth optimising — a 4-aminoquinoline
    that is merely more potent against a sensitive strain has solved nothing.
    """
    return ic50_resistant / ic50_sensitive


def cross_resistance_correlation(pic50_sensitive, pic50_resistant
                                 ) -> dict[str, float]:
    """Correlate potency in the two strains across a series.

    A strong positive correlation with a slope near 1 means the series is
    being driven by the same determinants in both strains, so optimising on
    the sensitive strain is at least not actively misleading. A slope well
    below 1 means gains do not carry across, and the resistant strain must be
    the primary assay.
    """
    s = np.asarray(pic50_sensitive, float)
    r = np.asarray(pic50_resistant, float)
    res = stats.linregress(s, r)
    return {"slope": float(res.slope), "intercept": float(res.intercept),
            "r": float(res.rvalue), "r2": float(res.rvalue ** 2),
            "p": float(res.pvalue),
            "gains_carry_across": bool(res.slope > 0.7 and res.rvalue > 0.7)}


def accumulation_ratio(pka_1: float, pka_2: float | None = None,
                       ph_vacuole: float = 5.2, ph_cytosol: float = 7.4
                       ) -> float:
    """Weak-base accumulation into the digestive vacuole.

    The 4-aminoquinolines work by concentrating in the acidic food vacuole,
    where they block haem detoxification. A diprotic base accumulates far more
    steeply than a monoprotic one, which is the structural reason chloroquine
    carries both a quinoline nitrogen and a basic side-chain nitrogen. The
    ratio follows from the Henderson-Hasselbalch partitioning of the species
    that cannot cross the membrane.
    """
    def protonated_fraction_terms(ph: float) -> float:
        t = 1.0 + 10 ** (pka_1 - ph)
        if pka_2 is not None:
            t += 10 ** (pka_1 + pka_2 - 2 * ph)
        return t

    return float(protonated_fraction_terms(ph_vacuole)
                 / protonated_fraction_terms(ph_cytosol))
