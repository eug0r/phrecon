#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# =========================================================================== #
# TWEAKABLE VALUES  (change these, or use the command-line flags)
# =========================================================================== #
SEED = 42                # random seed: same seed -> identical split and results
TRAIN_FRAC = 0.70        # share of functions used for training
VAL_FRAC = 0.15          # share used for validation; test share = 1 - TRAIN - VAL
OUTLIER_QUANTILE = 0.95  # CLIP: drop functions whose frame is above this
                         #   quantile of the label (0.95 = discard the biggest 5%).
                         #   Lower = more aggressive. 1.0 = keep everything.
CV_FOLDS = 5             # folds for grouped cross-validation
STANDARDIZE = True       # z-score features before OLS (no effect on predictions)
DEMO_ROWS = 10           # functions shown in the actual-vs-predicted table

TARGET = "stack_frame_size"
GROUP = "source_id"      # split by source-function identity, never by compiled instance

# Candidate feature sets (each 1-6 features). The best by CV MAE is used.
CANDIDATES = {
    "A_size_only": ["n_instructions"],
    "B_core4":     ["n_instructions", "n_stack_refs", "n_calls", "n_push"],
    "D_slots6":    ["n_instructions", "n_stack_slots", "n_stack_stores",
                    "n_calls", "n_push", "n_basic_blocks"],
    "E_lean6":     ["n_instructions", "n_stack_slots", "n_arg_spills",
                    "n_lea_stack", "n_indexed_stack", "n_calls"],
    "F_locals5":   ["n_stack_slots", "n_arg_spills", "n_lea_stack",
                    "n_indexed_stack", "n_byte_stack"],
}

W = 74  # width of the console report


# =========================================================================== #
# Data preparation
# =========================================================================== #
def load_and_clip(path: Path, outlier_quantile: float):
    """Load, drop broken rows, then CLIP the top of the label range."""
    df = pd.read_csv(path)
    needed = {GROUP, TARGET, *{f for fs in CANDIDATES.values() for f in fs}}
    missing = needed - set(df.columns)
    if missing:
        raise SystemExit(f"dataset is missing columns {sorted(missing)} - rerun mine_libc.py")

    n_loaded = len(df)
    df = df.dropna(subset=list(needed)).drop_duplicates()
    df = df[df[TARGET] >= 0]

    # every function with a frame above the cut is DELETED
    # (not shrunk). Huge frames (big local buffers) are what OLS cannot explain
    # from instruction counts, and they drag the fitted line upward.
    cap = float(df[TARGET].quantile(outlier_quantile))
    df = df[df[TARGET] <= cap].reset_index(drop=True)
    return df, {"loaded": n_loaded, "kept": len(df), "cap": cap, "q": outlier_quantile}


def split_by_group(df: pd.DataFrame, seed: int):
    """Train/val/test split that keeps all rows of one source function together."""
    gss = GroupShuffleSplit(n_splits=1, train_size=TRAIN_FRAC, random_state=seed)
    tr, rest_idx = next(gss.split(df, groups=df[GROUP]))
    rest = df.iloc[rest_idx]
    val_share = VAL_FRAC / (1.0 - TRAIN_FRAC)  # fraction of the remainder that is validation
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_share, random_state=seed)
    va, te = next(gss2.split(rest, groups=rest[GROUP]))
    return df.iloc[tr], rest.iloc[va], rest.iloc[te]


# =========================================================================== #
# Model + metrics
# =========================================================================== #
def make_model():
    """Ordinary least squares, optionally preceded by standardisation."""
    steps = ([StandardScaler()] if STANDARDIZE else []) + [LinearRegression()]
    return make_pipeline(*steps)


def predict_bytes(model, X) -> np.ndarray:
    return np.maximum(model.predict(X), 0.0)  # a frame cannot be negative


def metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def raw_equation(model, features):
    """Coefficients in raw feature units: size = b0 + sum(bi * xi)."""
    lr = model.named_steps["linearregression"]
    scaler = model.named_steps.get("standardscaler")
    if scaler is None:
        return float(lr.intercept_), dict(zip(features, map(float, lr.coef_)))
    coefs = lr.coef_ / scaler.scale_
    b0 = lr.intercept_ - np.sum(lr.coef_ * scaler.mean_ / scaler.scale_)
    return float(b0), dict(zip(features, map(float, coefs)))


# =========================================================================== #
# Console report helpers
# =========================================================================== #
def bar(title: str = "", ch: str = "=") -> None:
    print(ch * W if not title else f"\n{ch * 3} {title} " + ch * (W - len(title) - 5))


def metric_row(label: str, m: dict, mark: str = "") -> str:
    return (f"  {label:<26}{m['MAE']:>9.1f}{m['MSE']:>12.0f}{m['RMSE']:>10.1f}"
            f"{m['R2']:>9.3f}  {mark}")


# =========================================================================== #
# Main experiment
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("dataset.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--outlier-quantile", type=float, default=OUTLIER_QUANTILE)
    ap.add_argument("--verbose", action="store_true", help="also print feature statistics/correlations")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------------- #
    df, clip = load_and_clip(args.data, args.outlier_quantile)
    train, val, test = split_by_group(df, args.seed)
    trval = pd.concat([train, val])
    assert not (set(train[GROUP]) & set(val[GROUP]) or set(train[GROUP]) & set(test[GROUP])
                or set(val[GROUP]) & set(test[GROUP])), "group leakage between splits"

    bar()
    print(" STACK FRAME SIZE PREDICTION - multiple linear regression (OLS)")
    bar()
    bar("DATA")
    print(f"  functions loaded ........ {clip['loaded']}")
    print(f"  CLIP (brutal) ... removed {clip['loaded'] - clip['kept']} functions "
          f"({1 - clip['kept'] / clip['loaded']:.1%}) with frame > {clip['cap']:.0f} B")
    print(f"                            (everything above the {clip['q']:.0%} quantile is DELETED;"
          f" all numbers below are on clipped data)")
    print(f"  functions used .......... {clip['kept']}")
    print(f"  split (by function) ..... train {len(train)} | validation {len(val)} | test {len(test)}")

    if args.verbose:
        feats_all = sorted({f for fs in CANDIDATES.values() for f in fs})
        bar("FEATURE STATISTICS (verbose)")
        print(df[feats_all + [TARGET]].describe().round(2).T[["mean", "std", "min", "50%", "max"]].to_string())
        bar("CORRELATION WITH TARGET (verbose)")
        print(df[feats_all].corrwith(df[TARGET]).round(3).sort_values(ascending=False).to_string())

    # ---- feature-set selection (test set untouched) ------------------------ #
    cv = GroupKFold(n_splits=CV_FOLDS)
    table = {}
    for name, feats in CANDIDATES.items():
        m = make_model().fit(train[feats], train[TARGET])
        v = metrics(val[TARGET], predict_bytes(m, val[feats]))
        s = cross_val_score(make_model(), trval[feats], trval[TARGET], groups=trval[GROUP],
                            cv=cv, scoring="neg_mean_absolute_error")
        table[name] = {"cv_mae": float(-s.mean()), "cv_std": float(s.std()), "val": v}
    best = min(table, key=lambda k: table[k]["cv_mae"])
    feats = CANDIDATES[best]

    bar("FEATURE-SET SELECTION")
    print(f"  {'candidate':<14}{'#feat':>6}{f'{CV_FOLDS}-fold CV MAE (B)':>22}{'val MAE (B)':>14}{'val R2':>9}")
    for name, r in table.items():
        mark = "<-- chosen" if name == best else ""
        print(f"  {name:<14}{len(CANDIDATES[name]):>6}{r['cv_mae']:>16.1f} +/- {r['cv_std']:<4.1f}"
              f"{r['val']['MAE']:>9.1f}{r['val']['R2']:>9.3f}  {mark}")

    # ---- final fit on train+val, ONE evaluation on test -------------------- #
    model = make_model().fit(trval[feats], trval[TARGET])
    base = DummyRegressor(strategy="mean").fit(trval[feats], trval[TARGET])  # "always predict the mean"
    m_trval = metrics(trval[TARGET], predict_bytes(model, trval[feats]))
    test_pred = predict_bytes(model, test[feats])
    m_test = metrics(test[TARGET], test_pred)
    m_base = metrics(test[TARGET], base.predict(test[feats]))

    bar("MODEL PERFORMANCE")
    print(f"  {'':<26}{'MAE (B)':>9}{'MSE':>12}{'RMSE (B)':>10}{'R2':>9}")
    print(metric_row("Baseline (predict mean)", m_base))
    print(metric_row("Train + validation", m_trval))
    print(metric_row("TEST (final, unseen)", m_test, "<-- headline result"))
    gain = 1 - m_test["MAE"] / m_base["MAE"]
    print(f"\n  >> On unseen functions the model is off by {m_test['MAE']:.1f} bytes on average "
          f"({gain:.0%} better than the baseline's {m_base['MAE']:.1f} B).")
    print(f"  >> It explains {m_test['R2']:.0%} of the variation in stack frame size (R2 = {m_test['R2']:.3f}).")

    b0, coefs = raw_equation(model, feats)
    bar("LEARNED MODEL")
    print(f"  stack_frame_size = {b0:.2f}  (intercept)")
    for f, c in coefs.items():
        print(f"      {'+' if c >= 0 else '-'} {abs(c):>7.3f} B  x  {f}")

    # ---- demo table + artefacts -------------------------------------------- #
    demo = test[["function", "source_file", TARGET]].copy()
    demo["predicted"] = np.round(test_pred, 1)
    demo["abs_error"] = (demo["predicted"] - demo[TARGET]).abs().round(1)
    demo.to_csv(args.out_dir / "test_predictions.csv", index=False)

    bar(f"EXAMPLES - {DEMO_ROWS} random unseen functions")
    print(f"  {'function':<22}{'actual (B)':>12}{'predicted (B)':>15}{'error (B)':>11}")
    for _, r in demo.sample(min(DEMO_ROWS, len(demo)), random_state=args.seed).iterrows():
        print(f"  {r['function'][:21]:<22}{r[TARGET]:>12.0f}{r['predicted']:>15.1f}{r['abs_error']:>11.1f}")

    joblib.dump({"model": model, "features": feats}, args.out_dir / "stack_frame_model.joblib")
    with open(args.out_dir / "report.json", "w") as f:
        json.dump({"features": feats, "intercept": b0, "coefficients": coefs,
                   "outlier_clip": clip, "selection": table,
                   "train_val": m_trval, "test": m_test, "baseline": m_base,
                   "n_rows": {"train": len(train), "val": len(val), "test": len(test)}}, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(test[TARGET], test_pred, s=10, alpha=0.5)
        lim = [0, max(test[TARGET].max(), test_pred.max())]
        ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
        ax.set(xlabel="actual frame size (B)", ylabel="predicted (B)",
               title=f"Test set  R2={m_test['R2']:.2f}  MAE={m_test['MAE']:.0f} B")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "pred_vs_actual.png", dpi=150)
    except ImportError:
        pass

    bar()
    print(f"  saved: {args.out_dir}/ (model, test_predictions.csv, report.json, pred_vs_actual.png)")
    bar()


if __name__ == "__main__":
    main()