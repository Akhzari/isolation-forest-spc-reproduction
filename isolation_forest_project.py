#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolation Forest in Process Quality Control
===========================================

Independent re-implementation and limited extension of:

    Choi, H., & Jung, K. (2025). Impact of Data Distribution and Bootstrap
    Setting on Anomaly Detection Using Isolation Forest in Process Quality
    Control. Entropy, 27(7), 761. https://doi.org/10.3390/e27070761

The script has four stages:

  1. Synthetic data  : log-normal / gamma / t(3) process data, Phase I
                       (in-control) and Phase II (in-control + mean-shifted
                       out-of-control), saved as CSV and validated.
  2. Baseline        : the 18-scenario design of the paper
                       (3 distributions x 3 mean shifts x 2 bootstrap settings,
                       10 repetitions) for iForest, plus Hotelling's T^2.
  3. Extension       : sensitivity of iForest to n_estimators, max_samples
                       and random_state (seed stability) + run time.
  4. Figures/tables  : everything is written to results/ and figures/.

All design choices that the paper does not report are marked "ASSUMPTION"
in the code and are listed in README.md and the report.

Usage
-----
    python isolation_forest_project.py              # full run (~5-10 min)
    python isolation_forest_project.py --quick      # smoke test (~1 min), writes to _quick_test/
    python isolation_forest_project.py --selftest   # unit checks only
    python isolation_forest_project.py --regenerate # force re-creation of the CSV data

Only NumPy, SciPy, pandas, scikit-learn, Matplotlib and Seaborn are used.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

import matplotlib
matplotlib.use("Agg")  # headless: figures are only saved to disk
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# 0. Configuration
# =============================================================================

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    """All experiment settings in one place (saved to results/config.json)."""

    # ---- design reported in the paper ------------------------------------
    n_phase1: int = 500           # Phase I in-control observations (paper)
    n_phase2_ooc: int = 100       # Phase II out-of-control observations (paper)
    n_features: int = 10          # number of quality characteristics (paper)
    shifts: tuple = (1, 2, 3)     # mean shift in units of sigma (paper)
    bootstrap_levels: tuple = (False, True)   # paper
    n_reps: int = 10              # repetitions per scenario (paper)
    n_trees: int = 100            # iTrees per forest (paper)
    arl0: float = 370.0           # in-control ARL used to set limits (paper)
    t_df: int = 3                 # degrees of freedom of the t-distribution (paper)

    # ---- ASSUMPTIONS (not reported in the paper) ---------------------------
    n_phase2_ic: int = 500        # in-control obs. added to Phase II so that
                                  # precision / accuracy / AUC can be computed
    max_samples: object = "auto"  # sklearn default = min(256, n)
    lognorm_mu: float = 0.0       # log-normal: log-scale mean
    lognorm_sigma: float = 0.5    # log-normal: log-scale sd
    gamma_shape: float = 2.0      # gamma shape k
    gamma_scale: float = 1.0      # gamma scale theta
    base_seed: int = 2025         # master seed for data and models

    # ---- extension (our own study) ----------------------------------------
    ext_distributions: tuple = ("lognormal", "gamma", "t")
    ext_shifts: tuple = (1, 2)                       # the harder shifts
    ext_n_estimators: tuple = (10, 25, 50, 100, 200, 500)
    ext_max_samples: tuple = (16, 32, 64, 128, 256, 500)
    ext_stability_trees: tuple = (10, 50, 100, 200, 500)
    ext_stability_seeds: int = 30

    # ---- output folders -----------------------------------------------------
    out_dir: str = str(PROJECT_DIR)

    @property
    def distributions(self):
        return ("lognormal", "gamma", "t")

    def path(self, *parts) -> Path:
        p = Path(self.out_dir).joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# 1. Synthetic data generation
# =============================================================================

def generate_lognormal_data(n, p, rng, mu=0.0, sigma=0.5):
    """Independent log-normal features: X = exp(mu + sigma * Z)."""
    return rng.lognormal(mean=mu, sigma=sigma, size=(n, p))


def generate_gamma_data(n, p, rng, shape=2.0, scale=1.0):
    """Independent gamma(shape, scale) features."""
    return rng.gamma(shape=shape, scale=scale, size=(n, p))


def generate_t_data(n, p, rng, df=3):
    """Independent Student-t(df) features (symmetric, heavy tailed)."""
    return rng.standard_t(df=df, size=(n, p))


def theoretical_moments(dist: str, cfg: Config) -> dict:
    """Mean, SD, skewness and excess kurtosis of the in-control marginal."""
    if dist == "lognormal":
        d = stats.lognorm(s=cfg.lognorm_sigma, scale=np.exp(cfg.lognorm_mu))
    elif dist == "gamma":
        d = stats.gamma(a=cfg.gamma_shape, scale=cfg.gamma_scale)
    elif dist == "t":
        d = stats.t(df=cfg.t_df)
    else:
        raise ValueError(dist)
    m, v, s, k = d.stats(moments="mvsk")
    return {"mean": float(m), "sd": float(np.sqrt(v)), "skew": float(s),
            "ex_kurtosis": float(k), "frozen": d}


def draw_in_control(dist, n, cfg: Config, rng):
    if dist == "lognormal":
        return generate_lognormal_data(n, cfg.n_features, rng, cfg.lognorm_mu, cfg.lognorm_sigma)
    if dist == "gamma":
        return generate_gamma_data(n, cfg.n_features, rng, cfg.gamma_shape, cfg.gamma_scale)
    if dist == "t":
        return generate_t_data(n, cfg.n_features, rng, cfg.t_df)
    raise ValueError(dist)


def apply_mean_shift(X, delta, sigma):
    """
    Location shift of the in-control distribution.

    ASSUMPTION: every feature's mean is moved by delta * sigma, where sigma is
    the theoretical in-control standard deviation of that feature.  Because it
    is a pure location shift, the shape (skewness, kurtosis) and variance of
    the distribution are preserved - only the process mean changes, which is
    the classical SPC definition of a mean shift.
    """
    return X + delta * sigma


def _seed(cfg: Config, *keys) -> np.random.Generator:
    """Independent, reproducible stream for each (dist, rep, ...) key."""
    return np.random.default_rng(np.random.SeedSequence([cfg.base_seed, *keys]))


DIST_ID = {"lognormal": 0, "gamma": 1, "t": 2}
FEATURES = [f"x{j + 1}" for j in range(10)]


def generate_scenarios(cfg: Config, force: bool = False) -> pd.DataFrame:
    """
    Create (or reuse) all CSV files and return the scenario metadata table.

    Per distribution and repetition r:
      phase1_data/{dist}_rep{r:02d}.csv          500 in-control rows (label 0)
      phase2_data/{dist}_shift{s}_rep{r:02d}.csv  500 in-control (label 0) followed
                                                  by 100 out-of-control rows (label 1)
    The 100 out-of-control rows share the same random noise for all three
    shift levels (common random numbers), so shift levels differ only by delta.
    """
    feats = FEATURES[: cfg.n_features]
    meta_rows = []
    n_written = 0
    for dist in cfg.distributions:
        mom = theoretical_moments(dist, cfg)
        for r in range(cfg.n_reps):
            p1 = cfg.path("synthetic_data", "phase1_data", f"{dist}_rep{r:02d}.csv")
            p2 = {s: cfg.path("synthetic_data", "phase2_data", f"{dist}_shift{s}_rep{r:02d}.csv")
                  for s in cfg.shifts}
            data_seed = [cfg.base_seed, DIST_ID[dist], r]
            if force or not (p1.exists() and all(p.exists() for p in p2.values())):
                rng = _seed(cfg, DIST_ID[dist], r)
                X1 = draw_in_control(dist, cfg.n_phase1, cfg, rng)
                X2_ic = draw_in_control(dist, cfg.n_phase2_ic, cfg, rng)
                base_ooc = draw_in_control(dist, cfg.n_phase2_ooc, cfg, rng)
                df1 = pd.DataFrame(X1, columns=feats)
                df1.insert(0, "obs", np.arange(1, cfg.n_phase1 + 1))
                df1["label"] = 0
                df1.to_csv(p1, index=False, float_format="%.6f")
                for s in cfg.shifts:
                    X_ooc = apply_mean_shift(base_ooc, s, mom["sd"])
                    X2 = np.vstack([X2_ic, X_ooc])
                    df2 = pd.DataFrame(X2, columns=feats)
                    df2.insert(0, "obs", np.arange(1, len(X2) + 1))
                    df2["segment"] = ["in_control"] * cfg.n_phase2_ic + ["out_of_control"] * cfg.n_phase2_ooc
                    df2["label"] = [0] * cfg.n_phase2_ic + [1] * cfg.n_phase2_ooc
                    df2.to_csv(p2[s], index=False, float_format="%.6f")
                n_written += 1
            for s in cfg.shifts:
                meta_rows.append({
                    "scenario_id": f"{dist}_shift{s}_rep{r:02d}",
                    "distribution": dist, "shift_sigma": s, "rep": r,
                    "seed_sequence": json.dumps(data_seed),
                    "phase1_file": str(p1.relative_to(cfg.out_dir)).replace("\\", "/"),
                    "phase2_file": str(p2[s].relative_to(cfg.out_dir)).replace("\\", "/"),
                    "n_phase1": cfg.n_phase1, "n_phase2_in_control": cfg.n_phase2_ic,
                    "n_phase2_out_of_control": cfg.n_phase2_ooc, "n_features": cfg.n_features,
                    "ic_mean": mom["mean"], "ic_sd": mom["sd"], "ic_skew": mom["skew"],
                    "ic_ex_kurtosis": mom["ex_kurtosis"],
                    "shift_added_per_feature": s * mom["sd"],
                    "parameters": _dist_param_str(dist, cfg),
                })
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(cfg.path("synthetic_data", "scenario_metadata.csv"), index=False)
    log(f"Synthetic data: {n_written} (dist, rep) blocks written, "
        f"{len(meta)} Phase II scenarios in scenario_metadata.csv")
    return meta


def _dist_param_str(dist, cfg):
    return {"lognormal": f"lognormal(mu={cfg.lognorm_mu}, sigma={cfg.lognorm_sigma})",
            "gamma": f"gamma(shape={cfg.gamma_shape}, scale={cfg.gamma_scale})",
            "t": f"t(df={cfg.t_df})"}[dist]


def load_dataset(cfg: Config, dist: str, rep: int):
    """Load Phase I and the three Phase II files for one (dist, rep)."""
    feats = FEATURES[: cfg.n_features]
    p1 = pd.read_csv(cfg.path("synthetic_data", "phase1_data", f"{dist}_rep{rep:02d}.csv"))
    phase2 = {}
    for s in cfg.shifts:
        d2 = pd.read_csv(cfg.path("synthetic_data", "phase2_data", f"{dist}_shift{s}_rep{rep:02d}.csv"))
        phase2[s] = (d2[feats].to_numpy(), d2["label"].to_numpy())
    return p1[feats].to_numpy(), phase2


# -----------------------------------------------------------------------------
# 1b. Data quality checks
# -----------------------------------------------------------------------------

def validate_synthetic_data(cfg: Config) -> pd.DataFrame:
    """
    Compare empirical and theoretical moments, run a Kolmogorov-Smirnov test of
    the pooled Phase I data against the target distribution, check the size of
    the mean shift and the labels, and draw histogram / Q-Q / PCA figures.
    """
    rows = []
    for dist in cfg.distributions:
        mom = theoretical_moments(dist, cfg)
        X1_all, ic_all, ooc_all = [], [], {s: [] for s in cfg.shifts}
        label_ok = True
        for r in range(cfg.n_reps):
            X1, ph2 = load_dataset(cfg, dist, r)
            X1_all.append(X1)
            for s, (X2, y2) in ph2.items():
                label_ok &= (y2[: cfg.n_phase2_ic] == 0).all() and (y2[cfg.n_phase2_ic:] == 1).all()
                label_ok &= (len(y2) == cfg.n_phase2_ic + cfg.n_phase2_ooc)
                if s == cfg.shifts[0]:
                    ic_all.append(X2[y2 == 0])
                ooc_all[s].append(X2[y2 == 1])
        X1_all = np.vstack(X1_all)
        ic_all = np.vstack(ic_all)
        pooled = X1_all.ravel()
        # KS test on a random sub-sample (the full 50 000 values make any tiny
        # rounding effect "significant"; 5 000 keeps the test informative)
        sub = np.random.default_rng(0).choice(pooled, 5000, replace=False)
        ks = stats.kstest(sub, mom["frozen"].cdf)
        row = {
            "distribution": dist, "parameters": _dist_param_str(dist, cfg),
            "theory_mean": mom["mean"], "empirical_mean": pooled.mean(),
            "theory_sd": mom["sd"], "empirical_sd": pooled.std(ddof=1),
            "theory_skew": mom["skew"], "empirical_skew": stats.skew(pooled),
            "theory_ex_kurt": mom["ex_kurtosis"], "empirical_ex_kurt": stats.kurtosis(pooled),
            "ks_statistic": ks.statistic, "ks_pvalue": ks.pvalue,
            "max_abs_corr_between_features": np.abs(np.corrcoef(X1_all.T) - np.eye(cfg.n_features)).max(),
            "labels_ok": bool(label_ok),
        }
        for s in cfg.shifts:
            ooc = np.vstack(ooc_all[s])
            # realised shift in sigma units: mean difference / theoretical sd
            row[f"realised_shift_{s}sigma"] = (ooc.mean() - ic_all.mean()) / mom["sd"]
        rows.append(row)
    val = pd.DataFrame(rows)
    val.to_csv(cfg.path("results", "data_validation.csv"), index=False)
    _plot_data_figures(cfg)
    log("Data validation done -> results/data_validation.csv")
    return val


# =============================================================================
# 2. Models
# =============================================================================

def c_factor(n: int) -> float:
    """Average path length of an unsuccessful BST search, c(n) - Eq. (1)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    H = np.log(n - 1) + np.euler_gamma
    return 2.0 * H - 2.0 * (n - 1) / n


def anomaly_score_from_path(mean_path_length, n):
    """s(x, n) = 2^(-E[h(x)] / c(n)) - Eq. (2)."""
    return 2.0 ** (-np.asarray(mean_path_length) / c_factor(n))


def train_isolation_forest(X_train, n_estimators=100, max_samples="auto",
                           bootstrap=False, random_state=None):
    """Fit an sklearn IsolationForest on Phase I data. Returns (model, fit_seconds)."""
    model = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                            bootstrap=bootstrap, contamination="auto",
                            random_state=random_state, n_jobs=1)
    t0 = time.perf_counter()
    model.fit(X_train)
    return model, time.perf_counter() - t0


def iforest_score(model, X):
    """
    Anomaly score s(x, n) in [0, 1] (higher = more anomalous).
    sklearn's score_samples returns -s(x, n), so the sign is flipped.
    """
    return -model.score_samples(X)


class HotellingT2:
    """Individual-observation Hotelling T^2 chart estimated from Phase I."""

    def fit(self, X):
        self.n, self.p = X.shape
        self.mean_ = X.mean(axis=0)
        self.S_inv_ = np.linalg.inv(np.cov(X, rowvar=False))
        return self

    def score(self, X):
        D = X - self.mean_
        return np.einsum("ij,jk,ik->i", D, self.S_inv_, D)

    def theoretical_ucl(self, alpha):
        """Phase II UCL for a future individual observation under normality:
        p(n+1)(n-1) / (n(n-p)) * F_{1-alpha}(p, n-p)."""
        n, p = self.n, self.p
        return p * (n + 1) * (n - 1) / (n * (n - p)) * stats.f.ppf(1 - alpha, p, n - p)


def control_limit(phase1_scores, arl0):
    """
    Empirical control limit with in-control false-alarm rate 1/ARL0
    (ARL0 = 370 -> alpha = 0.0027, the '3-sigma' equivalent).
    ASSUMPTION: the paper states that limits were set from ARL0 = 370 but
    not how; we use the (1 - 1/ARL0) quantile of the Phase I scores, for
    both iForest and T^2 ("same procedure", Section 3.2).
    """
    return float(np.quantile(phase1_scores, 1.0 - 1.0 / arl0))


# =============================================================================
# 3. Evaluation
# =============================================================================

def run_length(alarms_ooc: np.ndarray):
    """Index (1-based) of the first alarm in the ordered out-of-control
    sequence; if there is no alarm, the run is censored at len+1."""
    hits = np.flatnonzero(alarms_ooc)
    if hits.size == 0:
        return len(alarms_ooc) + 1, True
    return int(hits[0]) + 1, False


def evaluate_model(scores, y_true, limit) -> dict:
    """
    Threshold-based metrics (alarm = score > limit) plus threshold-free
    ROC-AUC and PR-AUC (average precision), and the run length to the first
    alarm after the shift (used for ARL1).
    """
    y_pred = (scores > limit).astype(int)
    rl, censored = run_length(y_pred[y_true == 1])
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    rec = recall_score(y_true, y_pred, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": rec,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "fpr": fp / (fp + tn),
        "run_length": rl,                 # one realisation of the run length
        "run_length_censored": censored,
        "arl1_geometric": (1.0 / rec) if rec > 0 else np.nan,  # 1 / P(signal)
    }


# =============================================================================
# 4. Baseline experiment (reproduction of the paper's design)
# =============================================================================

def run_baseline_experiment(cfg: Config) -> pd.DataFrame:
    rows = []
    alpha = 1.0 / cfg.arl0
    for dist in cfg.distributions:
        for r in range(cfg.n_reps):
            X1, ph2 = load_dataset(cfg, dist, r)
            # ---- Isolation Forest, both bootstrap settings ----------------
            for boot in cfg.bootstrap_levels:
                rs = 1000 + 100 * DIST_ID[dist] + r   # same seed for boot False/True
                model, fit_s = train_isolation_forest(X1, cfg.n_trees, cfg.max_samples, boot, rs)
                lim = control_limit(iforest_score(model, X1), cfg.arl0)
                for s, (X2, y2) in ph2.items():
                    m = evaluate_model(iforest_score(model, X2), y2, lim)
                    rows.append({"method": "iForest", "distribution": dist, "shift": s,
                                 "bootstrap": boot, "rep": r, "limit": lim,
                                 "fit_seconds": fit_s, **m})
            # ---- Hotelling T^2 (does not depend on bootstrap) -------------
            t2 = HotellingT2().fit(X1)
            lim_emp = control_limit(t2.score(X1), cfg.arl0)
            lim_th = t2.theoretical_ucl(alpha)
            for s, (X2, y2) in ph2.items():
                sc = t2.score(X2)
                rows.append({"method": "T2", "distribution": dist, "shift": s,
                             "bootstrap": np.nan, "rep": r, "limit": lim_emp,
                             "fit_seconds": np.nan, **evaluate_model(sc, y2, lim_emp)})
                rows.append({"method": "T2_theoretical_UCL", "distribution": dist, "shift": s,
                             "bootstrap": np.nan, "rep": r, "limit": lim_th,
                             "fit_seconds": np.nan, **evaluate_model(sc, y2, lim_th)})
        log(f"  baseline: {dist} done")
    res = pd.DataFrame(rows)
    res.to_csv(cfg.path("results", "baseline_runs.csv"), index=False)
    return res


METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def summarise_baseline(cfg: Config, res: pd.DataFrame) -> dict:
    """Aggregate tables, ANOVA, Tukey, iForest-vs-T2 tests and paper comparison."""
    out = {}
    cols = METRICS + ["run_length", "arl1_geometric", "fpr"]
    ifo = res[res.method == "iForest"].copy()
    ifo["bootstrap"] = ifo["bootstrap"].astype(bool)

    # scenario-level means (18 iForest scenarios)
    scen = (ifo.groupby(["distribution", "shift", "bootstrap"])[cols]
            .agg(["mean", "std"]).round(4))
    scen.columns = [f"{a}_{b}" for a, b in scen.columns]
    scen.to_csv(cfg.path("results", "baseline_iforest_by_scenario.csv"))
    out["by_scenario"] = scen

    # main effects (mean +- sd)
    me = []
    for fac in ["distribution", "shift", "bootstrap"]:
        g = ifo.groupby(fac)[cols].agg(["mean", "std"])
        for lvl, rr in g.iterrows():
            d = {"factor": fac, "level": str(lvl)}
            for c in cols:
                d[f"{c}_mean"] = rr[(c, "mean")]
                d[f"{c}_sd"] = rr[(c, "std")]
            me.append(d)
    me = pd.DataFrame(me).round(4)
    me.to_csv(cfg.path("results", "baseline_main_effects.csv"), index=False)
    out["main_effects"] = me

    # three-factor ANOVA for every metric and ARL1 (run length)
    an = []
    for y in ["run_length"] + METRICS:
        a = three_way_anova(ifo, y, ["distribution", "shift", "bootstrap"])
        a.insert(0, "response", y)
        an.append(a)
    an = pd.concat(an, ignore_index=True)
    an.to_csv(cfg.path("results", "baseline_anova.csv"), index=False)
    out["anova"] = an

    # Tukey HSD on ARL1 for distribution and shift
    tk = []
    for fac in ["distribution", "shift"]:
        levels = sorted(ifo[fac].unique(), key=str)
        groups = [ifo.loc[ifo[fac] == l, "run_length"].to_numpy() for l in levels]
        t = stats.tukey_hsd(*groups)
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                tk.append({"factor": fac, "group_a": levels[i], "group_b": levels[j],
                           "mean_diff": groups[i].mean() - groups[j].mean(),
                           "p_value": t.pvalue[i, j]})
    tk = pd.DataFrame(tk).round(4)
    tk.to_csv(cfg.path("results", "baseline_tukey_arl1.csv"), index=False)
    out["tukey"] = tk

    # iForest vs T2 (empirical limits)
    t2 = res[res.method == "T2"]
    ifo_avg = ifo.groupby(["distribution", "shift", "rep"])[METRICS + ["run_length"]].mean()
    t2_idx = t2.set_index(["distribution", "shift", "rep"])[METRICS + ["run_length"]]
    cmp_rows = []
    for c in METRICS + ["run_length"]:
        welch = stats.ttest_ind(ifo[c], t2[c], equal_var=False)
        paired = stats.ttest_rel(ifo_avg[c], t2_idx.loc[ifo_avg.index, c])
        cmp_rows.append({"metric": c, "iForest_mean": ifo[c].mean(), "T2_mean": t2[c].mean(),
                         "welch_t": welch.statistic, "welch_df": welch.df, "welch_p": welch.pvalue,
                         "paired_t": paired.statistic, "paired_p": paired.pvalue})
    cmp = pd.DataFrame(cmp_rows).round(4)
    cmp.to_csv(cfg.path("results", "baseline_iforest_vs_t2_tests.csv"), index=False)
    out["vs_t2"] = cmp

    # dist x shift table for both methods (ARL1)
    both = res[res.method.isin(["iForest", "T2", "T2_theoretical_UCL"])]
    ds = both.groupby(["method", "distribution", "shift"])[["run_length", "recall", "fpr", "roc_auc"]].mean().round(3)
    ds.to_csv(cfg.path("results", "baseline_method_dist_shift.csv"))
    out["dist_shift"] = ds

    # comparison with the paper's Table 1
    paper = {"accuracy": (0.8942, 0.8642), "precision": (0.9088, 0.8464),
             "recall": (0.4790, 0.3288), "f1": (0.5504, 0.3834),
             "roc_auc": (0.9034, 0.8908), "pr_auc": (0.7880, 0.7349),
             "run_length": (10.3769, 17.9133)}
    pc = []
    for c, (p_if, p_t2) in paper.items():
        r_if, r_t2 = ifo[c].mean(), t2[c].mean()
        pc.append({"metric": "ARL1" if c == "run_length" else c,
                   "paper_iForest": p_if, "ours_iForest": r_if, "diff_iForest": r_if - p_if,
                   "paper_T2": p_t2, "ours_T2": r_t2, "diff_T2": r_t2 - p_t2})
    pc = pd.DataFrame(pc).round(4)
    pc.to_csv(cfg.path("results", "comparison_with_paper.csv"), index=False)
    out["paper_comparison"] = pc

    # scenario-level ARL1 of iForest: bar labels printed in Figure 7 of the paper
    fig7 = {("lognormal", 1, False): 2.6, ("lognormal", 2, False): 1.0, ("lognormal", 3, False): 1.0,
            ("gamma", 1, False): 50.4, ("gamma", 2, False): 10.5, ("gamma", 3, False): 2.8,
            ("t", 1, False): 85.9, ("t", 2, False): 17.5, ("t", 3, False): 1.5,
            ("lognormal", 1, True): 3.0, ("lognormal", 2, True): 1.0, ("lognormal", 3, True): 1.0,
            ("gamma", 1, True): 45.0, ("gamma", 2, True): 9.6, ("gamma", 3, True): 2.7,
            ("t", 1, True): 46.0, ("t", 2, True): 6.5, ("t", 3, True): 1.2}
    ours = ifo.groupby(["distribution", "shift", "bootstrap"])
    sc_rows = []
    for (d_, s_, b_), v in fig7.items():
        g_ = ours.get_group((d_, s_, b_))
        sc_rows.append({"distribution": d_, "shift": s_, "bootstrap": b_, "paper_fig7_ARL1": v,
                        "ours_ARL1_mean": g_["run_length"].mean(), "ours_ARL1_sd": g_["run_length"].std(),
                        "ours_censored_runs": int(g_["run_length_censored"].sum()),
                        "ours_recall": g_["recall"].mean(), "ours_ARL1_geometric": g_["arl1_geometric"].mean()})
    sc = pd.DataFrame(sc_rows).round(3)
    sc.to_csv(cfg.path("results", "comparison_with_paper_fig7_by_scenario.csv"), index=False)
    out["paper_fig7"] = sc
    return out


def three_way_anova(df: pd.DataFrame, y: str, factors: list) -> pd.DataFrame:
    """
    Fixed-effects ANOVA for a balanced full-factorial design (type I = type III
    when balanced).  Implemented with NumPy because statsmodels is outside the
    allowed library list.
    """
    A, B, C = factors
    la, lb, lc = (sorted(df[f].unique(), key=str) for f in (A, B, C))
    cell = df.groupby([A, B, C])[y]
    n_rep = cell.size().unique()
    if len(n_rep) != 1:
        raise ValueError("design is not balanced")
    r = int(n_rep[0])
    M = np.empty((len(la), len(lb), len(lc)))
    for i, a in enumerate(la):
        for j, b in enumerate(lb):
            for k, c in enumerate(lc):
                M[i, j, k] = df.loc[(df[A] == a) & (df[B] == b) & (df[C] == c), y].mean()
    g = M.mean()
    ma, mb, mc = M.mean((1, 2)), M.mean((0, 2)), M.mean((0, 1))
    mab, mac, mbc = M.mean(2), M.mean(1), M.mean(0)
    a_, b_, c_ = M.shape
    ss = {
        A: b_ * c_ * r * ((ma - g) ** 2).sum(),
        B: a_ * c_ * r * ((mb - g) ** 2).sum(),
        C: a_ * b_ * r * ((mc - g) ** 2).sum(),
        f"{A}:{B}": c_ * r * ((mab - ma[:, None] - mb[None, :] + g) ** 2).sum(),
        f"{A}:{C}": b_ * r * ((mac - ma[:, None] - mc[None, :] + g) ** 2).sum(),
        f"{B}:{C}": a_ * r * ((mbc - mb[:, None] - mc[None, :] + g) ** 2).sum(),
        f"{A}:{B}:{C}": r * ((M - mab[:, :, None] - mac[:, None, :] - mbc[None, :, :]
                              + ma[:, None, None] + mb[None, :, None] + mc[None, None, :] - g) ** 2).sum(),
    }
    dfs = {A: a_ - 1, B: b_ - 1, C: c_ - 1,
           f"{A}:{B}": (a_ - 1) * (b_ - 1), f"{A}:{C}": (a_ - 1) * (c_ - 1),
           f"{B}:{C}": (b_ - 1) * (c_ - 1), f"{A}:{B}:{C}": (a_ - 1) * (b_ - 1) * (c_ - 1)}
    cell_mean = df.groupby([A, B, C])[y].transform("mean")
    sse = float(((df[y] - cell_mean) ** 2).sum())
    dfe = a_ * b_ * c_ * (r - 1)
    mse = sse / dfe
    rows = []
    for term in ss:
        F = (ss[term] / dfs[term]) / mse if mse > 0 else np.nan
        rows.append({"term": term, "SS": ss[term], "df": dfs[term], "F": F,
                     "p_value": stats.f.sf(F, dfs[term], dfe), "df_error": dfe,
                     "eta_sq_partial": ss[term] / (ss[term] + sse)})
    rows.append({"term": "Residual", "SS": sse, "df": dfe, "F": np.nan, "p_value": np.nan,
                 "df_error": dfe, "eta_sq_partial": np.nan})
    return pd.DataFrame(rows)


# =============================================================================
# 5. Extension: parameter sensitivity
# =============================================================================

def _eval_config(cfg, dist, rep, n_estimators, max_samples, random_state, shifts):
    X1, ph2 = load_dataset(cfg, dist, rep)
    model, fit_s = train_isolation_forest(X1, n_estimators, max_samples, False, random_state)
    t0 = time.perf_counter()
    s1 = iforest_score(model, X1)
    lim = control_limit(s1, cfg.arl0)
    out = []
    for s in shifts:
        X2, y2 = ph2[s]
        sc = iforest_score(model, X2)
        out.append({"distribution": dist, "shift": s, "rep": rep, "n_estimators": n_estimators,
                    "max_samples": max_samples, "random_state": random_state, "limit": lim,
                    "fit_seconds": fit_s, **evaluate_model(sc, y2, lim)})
    score_s = time.perf_counter() - t0
    for o in out:
        o["score_seconds"] = score_s     # scoring Phase I + all listed shifts
        o["total_seconds"] = fit_s + score_s
    return out, (iforest_score(model, ph2[shifts[0]][0]) if shifts else None)


def run_parameter_sensitivity(cfg: Config) -> dict:
    """Three sub-experiments (bootstrap = False, sklearn default)."""
    res = {}
    # ---- E1: number of trees ------------------------------------------------
    rows = []
    for dist in cfg.ext_distributions:
        for r in range(cfg.n_reps):
            for ne in cfg.ext_n_estimators:
                o, _ = _eval_config(cfg, dist, r, ne, 256, 1000 + r, cfg.ext_shifts)
                rows += o
    res["n_estimators"] = pd.DataFrame(rows)
    res["n_estimators"].to_csv(cfg.path("results", "ext_n_estimators_runs.csv"), index=False)
    log("  extension E1 (n_estimators) done")

    # ---- E2: sub-sample size -----------------------------------------------
    rows = []
    for dist in cfg.ext_distributions:
        for r in range(cfg.n_reps):
            for ms in cfg.ext_max_samples:
                o, _ = _eval_config(cfg, dist, r, cfg.n_trees, min(ms, cfg.n_phase1), 1000 + r, cfg.ext_shifts)
                rows += o
    res["max_samples"] = pd.DataFrame(rows)
    res["max_samples"].to_csv(cfg.path("results", "ext_max_samples_runs.csv"), index=False)
    log("  extension E2 (max_samples) done")

    # ---- E3: seed stability on a fixed data set (rep 0) ---------------------
    rows, score_sd = [], []
    for dist in cfg.ext_distributions:
        for ne in cfg.ext_stability_trees:
            S = []
            for seed in range(cfg.ext_stability_seeds):
                o, sc = _eval_config(cfg, dist, 0, ne, 256, seed, cfg.ext_shifts)
                rows += o
                S.append(sc)
            S = np.vstack(S)  # seeds x observations (Phase II, first shift level)
            score_sd.append({"distribution": dist, "n_estimators": ne,
                             "mean_score_sd_across_seeds": S.std(axis=0, ddof=1).mean()})
    res["seed"] = pd.DataFrame(rows)
    res["seed"].to_csv(cfg.path("results", "ext_seed_stability_runs.csv"), index=False)
    res["score_sd"] = pd.DataFrame(score_sd)
    res["score_sd"].to_csv(cfg.path("results", "ext_seed_score_sd.csv"), index=False)
    log("  extension E3 (seed stability) done")
    return res


def summarise_extension(cfg: Config, ext: dict) -> dict:
    out = {}
    keep = ["accuracy", "recall", "f1", "roc_auc", "pr_auc", "run_length", "fpr", "total_seconds"]
    for key, par in [("n_estimators", "n_estimators"), ("max_samples", "max_samples")]:
        d = ext[key]
        g = d.groupby(["distribution", "shift", par])[keep].agg(["mean", "std"]).round(4)
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g.to_csv(cfg.path("results", f"ext_{key}_summary.csv"))
        out[f"{key}_summary"] = g
        # Friedman test across parameter levels (blocks = data repetitions)
        fr = []
        for (dist, s), sub in d.groupby(["distribution", "shift"]):
            for m in ["roc_auc", "recall", "f1"]:
                wide = sub.pivot_table(index="rep", columns=par, values=m)
                cols_ = [wide[c] for c in wide.columns]
                if len(cols_) >= 3 and len(wide) >= 2:
                    st = stats.friedmanchisquare(*cols_)
                    name, stat_, p_ = "friedman_chi2", st.statistic, st.pvalue
                else:  # only two levels (quick mode): paired Wilcoxon test
                    try:
                        st = stats.wilcoxon(cols_[0], cols_[-1])
                        name, stat_, p_ = "wilcoxon_W", st.statistic, st.pvalue
                    except ValueError:
                        name, stat_, p_ = "wilcoxon_W", np.nan, np.nan
                fr.append({"distribution": dist, "shift": s, "metric": m,
                           "test": name, "statistic": stat_, "p_value": p_})
        fr = pd.DataFrame(fr).round(4)
        fr.to_csv(cfg.path("results", f"ext_{key}_friedman.csv"), index=False)
        out[f"{key}_friedman"] = fr

    seed = ext["seed"]
    st = (seed.groupby(["distribution", "shift", "n_estimators"])
          [["roc_auc", "recall", "f1", "run_length", "limit"]]
          .agg(["mean", "std"]).round(4))
    st.columns = [f"{a}_{b}" for a, b in st.columns]
    st = st.reset_index()
    for m in ["roc_auc", "recall", "f1"]:
        st[f"{m}_cv_pct"] = (100 * st[f"{m}_std"] / st[f"{m}_mean"]).round(2)
    st.to_csv(cfg.path("results", "ext_seed_stability_summary.csv"), index=False)
    out["seed_summary"] = st

    # Levene test: is the across-seed variance of ROC-AUC different between tree counts?
    lev = []
    for (dist, s), sub in seed.groupby(["distribution", "shift"]):
        groups = [g["roc_auc"].to_numpy() for _, g in sub.groupby("n_estimators")]
        t = stats.levene(*groups)
        lev.append({"distribution": dist, "shift": s, "levene_W": t.statistic, "p_value": t.pvalue})
    lev = pd.DataFrame(lev).round(4)
    lev.to_csv(cfg.path("results", "ext_seed_levene.csv"), index=False)
    out["seed_levene"] = lev

    # run time vs parameters
    rt = []
    for key, par in [("n_estimators", "n_estimators"), ("max_samples", "max_samples")]:
        d = ext[key].drop_duplicates(["distribution", "rep", par])
        g = d.groupby(par)[["fit_seconds", "score_seconds", "total_seconds"]].agg(["mean", "std"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g = g.reset_index().rename(columns={par: "level"})
        g.insert(0, "parameter", par)
        rho = stats.spearmanr(d[par], d["total_seconds"])
        g["spearman_rho_vs_level"] = rho.statistic
        rt.append(g)
    rt = pd.concat(rt).round(5)
    rt.to_csv(cfg.path("results", "ext_runtime_summary.csv"), index=False)
    out["runtime"] = rt
    return out


# =============================================================================
# 6. Figures
# =============================================================================

PAL_DIST = {"lognormal": "#2a6f97", "gamma": "#c8553d", "t": "#588157"}
PAL_METHOD = {"iForest": "#1d3557", "T2": "#e76f51", "T2_theoretical_UCL": "#f4a261"}
DIST_LABEL = {"lognormal": "Log-normal", "gamma": "Gamma", "t": "t (df=3)"}


def _style():
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.75)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})


def _save(fig, cfg, name):
    fig.savefig(cfg.path("figures", name))
    plt.close(fig)


def _plot_data_figures(cfg: Config):
    _style()
    # histogram + theoretical pdf, in-control vs. shifted (feature x1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, dist in zip(axes, cfg.distributions):
        mom = theoretical_moments(dist, cfg)
        X1, ph2 = load_dataset(cfg, dist, 0)
        allX = np.vstack([load_dataset(cfg, dist, r)[0] for r in range(cfg.n_reps)])[:, 0]
        lo, hi = np.quantile(allX, [0.002, 0.995])
        hi = hi + 3.2 * mom["sd"]
        bins = np.linspace(lo, hi, 70)
        ax.hist(allX, bins=bins, density=True, color="#9aa5b1", alpha=0.6, label="Phase I (in-control)")
        xs = np.linspace(lo, hi, 400)
        ax.plot(xs, mom["frozen"].pdf(xs), color="black", lw=1.6, label="theoretical pdf")
        for s, ls in zip(cfg.shifts, ["-", "--", ":"]):
            ooc = np.vstack([load_dataset(cfg, dist, r)[1][s][0][cfg.n_phase2_ic:] for r in range(cfg.n_reps)])[:, 0]
            kde = stats.gaussian_kde(ooc)
            ax.plot(xs, kde(xs), color=PAL_DIST[dist], ls=ls, lw=1.8, label=f"out-of-control, {s}σ shift")
        ax.set_title(f"{DIST_LABEL[dist]}  —  {_dist_param_str(dist, cfg)}", fontsize=11)
        ax.set_xlabel("x1"); ax.set_ylabel("density")
        ax.legend(fontsize=8)
    fig.suptitle("Synthetic data: histogram, theoretical density and shifted densities (feature x1)", y=1.02)
    _save(fig, cfg, "fig01_data_histograms.png")

    # Q-Q plots
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, dist in zip(axes, cfg.distributions):
        mom = theoretical_moments(dist, cfg)
        X1, _ = load_dataset(cfg, dist, 0)
        x = np.sort(X1[:, 0])
        q = mom["frozen"].ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
        ax.scatter(q, x, s=10, color=PAL_DIST[dist], alpha=0.7)
        lim = [min(q.min(), x.min()), max(q.max(), x.max())]
        ax.plot(lim, lim, color="black", lw=1)
        ax.set_title(f"Q-Q: {DIST_LABEL[dist]} (Phase I, x1, n=500)", fontsize=11)
        ax.set_xlabel("theoretical quantile"); ax.set_ylabel("sample quantile")
    _save(fig, cfg, "fig02_qq_plots.png")

    # PCA view (cf. Figure 2 of the paper)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, dist in zip(axes, cfg.distributions):
        X1, ph2 = load_dataset(cfg, dist, 0)
        X2, y2 = ph2[1]
        pca = PCA(n_components=2).fit(X1)
        Z1, Z2 = pca.transform(X1), pca.transform(X2[y2 == 1])
        ax.scatter(Z1[:, 0], Z1[:, 1], s=9, color="#9aa5b1", alpha=0.7, label="normal (Phase I)")
        ax.scatter(Z2[:, 0], Z2[:, 1], s=14, color=PAL_DIST[dist], alpha=0.9, marker="^", label="anomaly (1σ shift)")
        ax.set_title(DIST_LABEL[dist], fontsize=12)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)
    fig.suptitle("Normal vs. 1σ-shifted data projected on two principal components", y=1.02)
    _save(fig, cfg, "fig03_pca_normal_vs_anomaly.png")


def demo_path_length(cfg: Config, n_trees=500, seed=7):
    """
    Didactic figure: build iTrees from scratch (pure NumPy) on 2-D normal data
    and record the path length of a typical point and an outlying point.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(256, 2))
    inlier, outlier = np.array([0.1, -0.2]), np.array([3.2, 3.0])
    X = np.vstack([X[:-2], inlier, outlier])
    h_in, h_out = [], []

    def path(x, idx, depth, limit):
        if depth >= limit or len(idx) <= 1:
            return depth + c_factor(len(idx))
        q = rng.integers(2)
        lo, hi = X[idx, q].min(), X[idx, q].max()
        if lo == hi:
            return depth + c_factor(len(idx))
        p = rng.uniform(lo, hi)
        side = idx[X[idx, q] < p] if x[q] < p else idx[X[idx, q] >= p]
        return path(x, side, depth + 1, limit)

    lim = int(np.ceil(np.log2(len(X))))
    for _ in range(n_trees):
        idx = np.arange(len(X))
        h_in.append(path(inlier, idx, 0, 50))
        h_out.append(path(outlier, idx, 0, 50))
    n = len(X)
    s_in = anomaly_score_from_path(np.mean(h_in), n)
    s_out = anomaly_score_from_path(np.mean(h_out), n)
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=10, color="#9aa5b1")
    ax.scatter(*inlier, s=90, color="#1d3557", label=f"typical point  s={s_in:.2f}")
    ax.scatter(*outlier, s=90, color="#e63946", marker="*", label=f"outlier  s={s_out:.2f}")
    ax.legend(fontsize=9, loc="lower right"); ax.set_title("2-D in-control data (n = 256)")
    ax = axes[1]
    bins = np.arange(0, max(max(h_in), max(h_out)) + 2, 1)
    ax.hist(h_in, bins=bins, alpha=0.65, color="#1d3557", label=f"typical point  E[h]={np.mean(h_in):.1f}")
    ax.hist(h_out, bins=bins, alpha=0.65, color="#e63946", label=f"outlier  E[h]={np.mean(h_out):.1f}")
    ax.axvline(c_factor(n), color="black", ls="--", lw=1.2, label=f"c(n) = {c_factor(n):.2f}")
    ax.set_xlabel("path length h(x) over 500 random iTrees"); ax.set_ylabel("count")
    ax.legend(fontsize=9); ax.set_title("Outliers are isolated with fewer splits")
    _save(fig, cfg, "fig00_path_length_demo.png")
    return {"E_h_inlier": float(np.mean(h_in)), "E_h_outlier": float(np.mean(h_out)),
            "s_inlier": float(s_in), "s_outlier": float(s_out), "c_n": c_factor(n)}


def plot_results(cfg: Config, res: pd.DataFrame, ext: dict | None):
    _style()
    ifo = res[res.method == "iForest"].copy()
    ifo["bootstrap"] = ifo["bootstrap"].astype(bool).map({False: "False", True: "True"})
    ifo["dist"] = ifo["distribution"].map(DIST_LABEL)
    order_d = [DIST_LABEL[d] for d in cfg.distributions]

    # fig04: main effects (cf. paper Fig. 3)
    ys = [("run_length", "ARL1"), ("accuracy", "Accuracy"), ("precision", "Precision"),
          ("recall", "Recall"), ("f1", "F1-score"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    fig, axes = plt.subplots(len(ys), 3, figsize=(12, 2.35 * len(ys)), sharey="row")
    for i, (col, lab) in enumerate(ys):
        for j, (fac, order) in enumerate([("dist", order_d), ("shift", list(cfg.shifts)),
                                          ("bootstrap", ["False", "True"])]):
            ax = axes[i, j]
            sns.pointplot(data=ifo, x=fac, y=col, order=order, errorbar="se", ax=ax,
                          color="#1d3557", capsize=0.15, markersize=6)
            ax.set_xlabel({"dist": "distribution", "shift": "mean shift (σ)", "bootstrap": "bootstrap"}[fac]
                          if i == len(ys) - 1 else "")
            ax.set_ylabel(lab if j == 0 else "")
    fig.suptitle(f"Reproduction — iForest main effects (mean ± SE, {cfg.n_reps} reps per scenario)", y=1.0)
    fig.tight_layout()
    _save(fig, cfg, "fig04_iforest_main_effects.png")

    # fig05: interaction distribution x shift on ARL1 (cf. paper Fig. 4)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.pointplot(data=ifo, x="shift", y="run_length", hue="dist", hue_order=order_d,
                  palette=[PAL_DIST[d] for d in cfg.distributions], errorbar="se", capsize=0.1,
                  ax=ax, dodge=0.15)
    ax.set_xlabel("mean shift (σ)"); ax.set_ylabel("ARL1 (observations to first signal)")
    ax.set_title("Reproduction — distribution × mean shift interaction on ARL1")
    ax.legend(title="distribution")
    _save(fig, cfg, "fig05_interaction_dist_shift_arl1.png")

    # fig06: iForest vs T2 on ARL1 (cf. paper Fig. 5)
    two = res[res.method.isin(["iForest", "T2"])].copy()
    two["dist"] = two["distribution"].map(DIST_LABEL)
    g = sns.catplot(data=two, x="shift", y="run_length", hue="method", col="dist", col_order=order_d,
                    kind="bar", errorbar="se", palette=PAL_METHOD, height=4, aspect=1.0, capsize=0.1)
    g.set_axis_labels("mean shift (σ)", "ARL1")
    g.set_titles("{col_name}")
    g.figure.suptitle("Reproduction — iForest vs Hotelling's T² (empirical limits, ARL0 = 370)", y=1.04)
    g.savefig(cfg.path("figures", "fig06_iforest_vs_t2_arl1.png"))
    plt.close(g.figure)

    # fig07: metric comparison (cf. paper Fig. 6)
    long = two.melt(id_vars=["method"], value_vars=METRICS, var_name="metric", value_name="value")
    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    sns.barplot(data=long, x="metric", y="value", hue="method", palette=PAL_METHOD,
                errorbar="se", capsize=0.08, ax=ax1)
    ax1.set_ylim(0, 1.05); ax1.set_xlabel(""); ax1.set_ylabel("metric value")
    for c in ax1.containers:
        ax1.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
    ax1.set_title("Reproduction — classification metrics, iForest vs T² (mean ± SE)")
    _save(fig, cfg, "fig07_metrics_iforest_vs_t2.png")

    # fig08: bootstrap effect on ARL1 by distribution/shift (cf. paper Fig. 7)
    g = sns.catplot(data=ifo, x="shift", y="run_length", hue="bootstrap", col="dist", col_order=order_d,
                    kind="point", errorbar="se", palette=["#8d99ae", "#2b2d42"], height=3.8,
                    aspect=1.0, dodge=0.2, capsize=0.1)
    g.set_axis_labels("mean shift (σ)", "ARL1"); g.set_titles("{col_name}")
    g.figure.suptitle("Reproduction — effect of bootstrap on iForest ARL1", y=1.04)
    g.savefig(cfg.path("figures", "fig08_bootstrap_effect_arl1.png"))
    plt.close(g.figure)

    # fig09: score distributions with control limit (one example)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, dist in zip(axes, cfg.distributions):
        X1, ph2 = load_dataset(cfg, dist, 0)
        model, _ = train_isolation_forest(X1, cfg.n_trees, cfg.max_samples, False, 1000 + 100 * DIST_ID[dist])
        lim = control_limit(iforest_score(model, X1), cfg.arl0)
        X2, y2 = ph2[1]
        sc = iforest_score(model, X2)
        bins = np.linspace(min(sc.min(), 0.3), max(sc.max(), lim) + 0.02, 45)
        ax.hist(sc[y2 == 0], bins=bins, alpha=0.6, color="#9aa5b1", density=True, label="in-control")
        ax.hist(sc[y2 == 1], bins=bins, alpha=0.6, color=PAL_DIST[dist], density=True, label="1σ shift")
        ax.axvline(lim, color="black", ls="--", label=f"control limit {lim:.3f}")
        ax.set_title(DIST_LABEL[dist]); ax.set_xlabel("anomaly score s(x, n)"); ax.legend(fontsize=8)
    fig.suptitle("Phase II anomaly scores (rep 0, 1σ shift) and the ARL0 = 370 control limit", y=1.03)
    _save(fig, cfg, "fig09_score_distributions.png")

    if ext is None:
        return
    # fig10: n_estimators sensitivity
    for key, par, fname, xlabel in [("n_estimators", "n_estimators", "fig10_ext_n_estimators.png", "n_estimators (log scale)"),
                                    ("max_samples", "max_samples", "fig11_ext_max_samples.png", "max_samples (log scale)")]:
        d = ext[key].copy()
        d["dist"] = d["distribution"].map(DIST_LABEL)
        mets = [("roc_auc", "ROC-AUC"), ("recall", "Recall"), ("f1", "F1-score"), ("accuracy", "Accuracy")]
        fig, axes = plt.subplots(len(cfg.ext_shifts), len(mets), figsize=(17, 4 * len(cfg.ext_shifts)), squeeze=False)
        for i, s in enumerate(cfg.ext_shifts):
            for j, (m, lab) in enumerate(mets):
                ax = axes[i, j]
                sub = d[d["shift"] == s]
                for dist in cfg.distributions:
                    gg = sub[sub.distribution == dist].groupby(par)[m].agg(["mean", "std"])
                    ax.errorbar(gg.index, gg["mean"], yerr=gg["std"], marker="o", capsize=3,
                                color=PAL_DIST[dist], label=DIST_LABEL[dist])
                ax.set_xscale("log"); ax.set_xticks(list(gg.index)); ax.set_xticklabels([str(v) for v in gg.index], fontsize=8)
                ax.minorticks_off()
                ax.set_title(f"{lab} — {s}σ shift", fontsize=11)
                if i == len(cfg.ext_shifts) - 1:
                    ax.set_xlabel(xlabel)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Extension — sensitivity to {par} (mean ± SD over {cfg.n_reps} data repetitions)", y=1.01)
        fig.tight_layout()
        _save(fig, cfg, fname)

    # fig12: seed stability
    st = ext["seed"].copy()
    agg = st.groupby(["distribution", "shift", "n_estimators"])[["roc_auc", "recall"]].std().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for s, ls in zip(cfg.ext_shifts, ["-", "--"]):
        for dist in cfg.distributions:
            a = agg[(agg["shift"] == s) & (agg.distribution == dist)]
            axes[0].plot(a.n_estimators, a.roc_auc, ls=ls, marker="o", color=PAL_DIST[dist],
                         label=f"{DIST_LABEL[dist]}, {s}σ")
            axes[1].plot(a.n_estimators, a.recall, ls=ls, marker="o", color=PAL_DIST[dist])
    sd = ext["score_sd"]
    for dist in cfg.distributions:
        a = sd[sd.distribution == dist]
        axes[2].plot(a.n_estimators, a.mean_score_sd_across_seeds, marker="o", color=PAL_DIST[dist],
                     label=DIST_LABEL[dist])
    ref = sd.groupby("n_estimators").mean_score_sd_across_seeds.mean()
    axes[2].plot(ref.index, ref.iloc[0] * np.sqrt(ref.index[0] / ref.index), color="black", ls=":",
                 label="∝ 1/√trees")
    for ax, t in zip(axes, [f"SD of ROC-AUC across {cfg.ext_stability_seeds} seeds", f"SD of Recall across {cfg.ext_stability_seeds} seeds",
                            "mean per-observation SD of s(x)"]):
        ax.set_xscale("log"); ax.set_xlabel("n_estimators (log scale)"); ax.set_title(t, fontsize=11)
        ax.set_xticks(list(cfg.ext_stability_trees)); ax.set_xticklabels([str(v) for v in cfg.ext_stability_trees])
        ax.minorticks_off()
    axes[0].legend(fontsize=7); axes[2].legend(fontsize=8)
    fig.suptitle("Extension — stability with respect to random_state (fixed data set)", y=1.03)
    _save(fig, cfg, "fig12_ext_seed_stability.png")

    # fig13: run time
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for ax, (key, par) in zip(axes, [("n_estimators", "n_estimators"), ("max_samples", "max_samples")]):
        d = ext[key].drop_duplicates(["distribution", "rep", par])
        g = d.groupby(par)[["fit_seconds", "score_seconds"]].mean()
        ax.plot(g.index, g.fit_seconds * 1000, marker="o", color="#1d3557", label="fit (Phase I)")
        ax.plot(g.index, g.score_seconds * 1000, marker="s", color="#e76f51", label="score (Phase I + II)")
        ax.set_xscale("log"); ax.set_xticks(list(g.index)); ax.set_xticklabels([str(v) for v in g.index])
        ax.minorticks_off()
        ax.set_xlabel(f"{par} (log scale)"); ax.set_ylabel("milliseconds per model"); ax.legend(fontsize=9)
        ax.set_title(f"Run time vs {par}", fontsize=11)
    fig.suptitle("Extension — computational cost (single CPU core, n_jobs=1)", y=1.03)
    _save(fig, cfg, "fig13_ext_runtime.png")


# =============================================================================
# 7. Saving and self-tests
# =============================================================================

def save_results(cfg: Config, base_summary: dict, ext_summary: dict | None, extra: dict):
    """Write config + a compact JSON digest used by the report/slides."""
    with open(cfg.path("results", "config.json"), "w", encoding="utf-8") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
                  f, indent=2, default=str)
    digest = {"paper_comparison": base_summary["paper_comparison"].to_dict("records"),
              "extra": extra}
    with open(cfg.path("results", "summary_digest.json"), "w", encoding="utf-8") as f:
        json.dump(digest, f, indent=2, default=float)


def self_test():
    """Small deterministic checks of the building blocks."""
    ok = []
    # c(n): known values from Liu et al. (2012) formula
    assert abs(c_factor(256) - (2 * (np.log(255) + np.euler_gamma) - 2 * 255 / 256)) < 1e-12
    assert c_factor(2) == 1.0 and c_factor(1) == 0.0
    ok.append("c(n) formula")
    # s = 0.5 when E[h] = c(n); s -> 1 when E[h] -> 0
    assert abs(anomaly_score_from_path(c_factor(256), 256) - 0.5) < 1e-12
    assert abs(anomaly_score_from_path(0.0, 256) - 1.0) < 1e-12
    ok.append("anomaly score s(x,n)")
    # sklearn's score_samples equals -s(x, n) built from its own depths
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    m = IsolationForest(n_estimators=50, random_state=0).fit(X)
    s = iforest_score(m, X)
    assert np.all((s > 0) & (s < 1))
    ok.append("sklearn score in (0,1)")
    # metrics on a toy example: 4 positives, 6 negatives
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    sc = np.array([.1, .2, .3, .4, .9, .2, .8, .3, .95, .85])
    e = evaluate_model(sc, y, 0.5)        # pred: FP=1 (0.9), TP=3, FN=1
    assert abs(e["precision"] - 0.75) < 1e-12 and abs(e["recall"] - 0.75) < 1e-12
    assert abs(e["accuracy"] - 0.8) < 1e-12 and abs(e["fpr"] - 1 / 6) < 1e-12
    assert e["run_length"] == 1 and not e["run_length_censored"]
    ok.append("confusion-matrix metrics")
    assert run_length(np.array([0, 0, 1, 0])) == (3, False)
    assert run_length(np.array([0, 0, 0])) == (4, True)
    ok.append("run length / censoring")
    # Hotelling T^2 equals squared Mahalanobis distance
    t2 = HotellingT2().fit(X)
    d = X[0] - X.mean(0)
    assert abs(t2.score(X[:1])[0] - d @ np.linalg.inv(np.cov(X.T)) @ d) < 1e-9
    ok.append("Hotelling T^2")
    # mean shift moves the mean by delta*sigma exactly
    Z = rng.gamma(2, 1, size=(1000, 2))
    assert np.allclose(apply_mean_shift(Z, 2, np.sqrt(2)).mean(0) - Z.mean(0), 2 * np.sqrt(2))
    ok.append("mean shift")
    # ANOVA on a design with a pure A-effect
    rows = [{"A": a, "B": b, "C": c, "y": (5.0 if a == 1 else 0.0) + rng.normal(0, 0.1)}
            for a in range(2) for b in range(2) for c in range(2) for _ in range(5)]
    an = three_way_anova(pd.DataFrame(rows), "y", ["A", "B", "C"]).set_index("term")
    assert an.loc["A", "p_value"] < 1e-10 and an.loc["B", "p_value"] > 0.001
    assert an.loc["Residual", "df"] == 32
    ok.append("3-way ANOVA")
    for o in ok:
        print(f"  [PASS] {o}")
    return ok


# =============================================================================
# 8. Main
# =============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2 repetitions, small grids, output in _quick_test/")
    ap.add_argument("--selftest", action="store_true", help="run unit checks only")
    ap.add_argument("--regenerate", action="store_true", help="re-create the synthetic CSV files")
    ap.add_argument("--skip-extension", action="store_true", help="baseline only")
    ap.add_argument("--seed", type=int, default=2025, help="master seed (default 2025)")
    args = ap.parse_args(argv)

    log("Self-test of building blocks")
    self_test()
    if args.selftest:
        return

    cfg = Config(base_seed=args.seed)
    if args.quick:
        cfg = Config(base_seed=args.seed, n_reps=2, ext_n_estimators=(10, 100), ext_max_samples=(32, 256),
                     ext_stability_trees=(10, 100), ext_stability_seeds=4,
                     out_dir=str(PROJECT_DIR / "_quick_test"))
    elif args.seed != 2025:
        # a different seed must not overwrite the reference outputs
        cfg.out_dir = str(PROJECT_DIR / f"_seed_{args.seed}")
    t_start = time.perf_counter()

    log("Stage 1/4: synthetic data")
    generate_scenarios(cfg, force=args.regenerate)
    val = validate_synthetic_data(cfg)
    print(val[["distribution", "theory_mean", "empirical_mean", "theory_sd", "empirical_sd",
               "ks_pvalue", "realised_shift_1sigma", "realised_shift_2sigma",
               "realised_shift_3sigma", "labels_ok"]].round(3).to_string(index=False))
    demo = demo_path_length(cfg)

    log("Stage 2/4: baseline experiment (18 scenarios x reps)")
    res = run_baseline_experiment(cfg)
    base = summarise_baseline(cfg, res)
    print("\nComparison with Table 1 of the paper (overall means):")
    print(base["paper_comparison"].to_string(index=False))

    ext, ext_sum = None, None
    if not args.skip_extension:
        log("Stage 3/4: extension - parameter sensitivity")
        ext = run_parameter_sensitivity(cfg)
        ext_sum = summarise_extension(cfg, ext)
        print("\nRun time summary:")
        print(ext_sum["runtime"].to_string(index=False))

    log("Stage 4/4: figures and files")
    plot_results(cfg, res, ext)
    save_results(cfg, base, ext_sum, {"path_length_demo": demo,
                                      "runtime_total_seconds": time.perf_counter() - t_start})
    log(f"Finished in {time.perf_counter() - t_start:.1f} s. Outputs in {cfg.out_dir}")


if __name__ == "__main__":
    main()
