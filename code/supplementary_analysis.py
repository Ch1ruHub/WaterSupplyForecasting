"""Supplementary analysis for the water-supply forecasting report.

Reads the files saved by the main run (test/validation predictions and the
cleaned model data) and reproduces, from them alone:
  * extra baselines (last value, per-ULB mean, per-ULB x month mean)
  * block-bootstrap intervals and paired MAE differences
  * WAPE, tolerance shares, ULB / region / day-type / month summaries
  * split-conformal 90% intervals and their coverage
  * the model-independent spike audit and its sensitivity analysis
  * the two multi-panel figures used in the report

Usage:
    python supplementary_analysis.py --data-dir data/model_outputs --out-dir results
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_COLS = {
    "Gradient Boosting": "predicted_gradient_boosting_mld",
    "Random Forest": "predicted_random_forest_mld",
    "Linear Regression": "predicted_linear_regression_mld",
    "7-day seasonal naive": "predicted_seasonal_naive_7_day_lag_mld",
    "Training mean": "predicted_training_mean_baseline_mld",
}
BANDS = [(0, 250, "<250"), (250, 1000, "250-999"), (1000, 5000, "1000-4999"), (5000, 1e9, ">=5000")]
SEED = 42


def load(data_dir):
    t = pd.read_csv(os.path.join(data_dir, "test_predictions_2025.csv"), parse_dates=["date"])
    v = pd.read_csv(os.path.join(data_dir, "validation_predictions.csv"), parse_dates=["date"])
    c = pd.read_csv(os.path.join(data_dir, "clean_model_data.csv"), parse_dates=["date"])
    return t, v, c


def attach(df, c, ulb_mean, ulb_month):
    feats = ["lag_1", "lag_7", "is_holiday", "is_weekend", "rolling_mean_28", "rolling_mean_7", "region"]
    k = df.merge(c[["ulb_name", "date"] + feats], on=["ulb_name", "date"], how="left")
    k["m"] = k["date"].dt.month
    k["pred_last_value"] = k["lag_1"].fillna(k["ulb_name"].map(ulb_mean))
    k["pred_ulb_mean"] = k["ulb_name"].map(ulb_mean)
    k["pred_ulb_month_mean"] = [ulb_month.get((u, m), np.nan) for u, m in zip(k["ulb_name"], k["m"])]
    return k


def block_bootstrap(T, cols, block, n_boot, rng):
    y = T["actual_demand_mld"].values
    dates = np.sort(T["date"].unique())
    nd = len(dates)
    di = T["date"].map({d: i for i, d in enumerate(dates)}).values
    cnt = np.bincount(di, minlength=nd).astype(float)
    S = {}
    for n, cn in cols.items():
        e = T[cn].values - y
        S[n] = (np.bincount(di, weights=np.abs(e), minlength=nd), np.bincount(di, weights=e ** 2, minlength=nd))
    pairs = [("Gradient Boosting", "Random Forest"), ("Gradient Boosting", "Linear Regression"),
             ("Gradient Boosting", "7-day seasonal naive"), ("Gradient Boosting", "Last value (lag 1)"),
             ("Random Forest", "Linear Regression")]
    nb = int(np.ceil(nd / block))
    mae = {n: [] for n in cols}
    rmse = {n: [] for n in cols}
    diff = {p: [] for p in pairs}
    for _ in range(n_boot):
        starts = rng.integers(0, nd - block + 1, size=nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:nd]
        tot = cnt[idx].sum()
        a = {n: S[n][0][idx].sum() / tot for n in cols}
        for n in cols:
            mae[n].append(a[n])
            rmse[n].append(np.sqrt(S[n][1][idx].sum() / tot))
        for p in pairs:
            diff[p].append(a[p[0]] - a[p[1]])
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {
        "mae_ci": {n: q(mae[n]) for n in cols},
        "rmse_ci": {n: q(rmse[n]) for n in cols},
        "paired_mae_diff": {f"{a} - {b}": [float(np.mean(diff[(a, b)]))] + q(diff[(a, b)]) for a, b in pairs},
    }


def share(df):
    r = df["rel"]
    return dict(n=int(len(df)), within5=float((r.abs() <= .05).mean()), within10=float((r.abs() <= .10).mean()),
                under10=float((r < -.10).mean()), over10=float((r > .10).mean()), under20=float((r < -.20).mean()))


def run(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t, v, c = load(data_dir)
    tr = c[c["split_suggestion"] == "train"]
    ulb_mean = tr.groupby("ulb_name")["demand_mld"].mean()
    ulb_month = tr.groupby(["ulb_name", "month"])["demand_mld"].mean()
    T, V = attach(t, c, ulb_mean, ulb_month), attach(v, c, ulb_mean, ulb_month)
    y = T["actual_demand_mld"].values
    R = {}

    cols = dict(MODEL_COLS)
    cols.update({"Last value (lag 1)": "pred_last_value", "Per-ULB training mean": "pred_ulb_mean",
                 "Per-ULB x month training mean": "pred_ulb_month_mean"})
    R["all_models"] = {}
    for k, cn in cols.items():
        e = T[cn].values - y
        R["all_models"][k] = dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                                  R2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    T["band"] = pd.cut(T["actual_demand_mld"], [b[0] for b in BANDS] + [1e9], right=False, labels=[b[2] for b in BANDS])
    R["band_mae"] = {k: {str(b): float((T[cn] - T["actual_demand_mld"]).abs()[T["band"] == b].mean())
                         for b in T["band"].cat.categories} for k, cn in cols.items()}
    R["band_n"] = {str(b): int((T["band"] == b).sum()) for b in T["band"].cat.categories}

    boot_cols = {k: cols[k] for k in ["Gradient Boosting", "Random Forest", "Linear Regression",
                                      "7-day seasonal naive", "Last value (lag 1)", "Per-ULB x month training mean"]}
    for L in (7, 14, 28):
        R[f"bootstrap_block{L}"] = block_bootstrap(T, boot_cols, L, 4000, rng)

    g = T.copy()
    g["e"] = g["predicted_gradient_boosting_mld"] - g["actual_demand_mld"]
    g["ae"] = g["e"].abs()
    g["rel"] = g["e"] / g["actual_demand_mld"]
    R["wape_gb"] = float(g["ae"].sum() / g["actual_demand_mld"].sum())
    R["mean_test_target"] = float(g["actual_demand_mld"].mean())
    R["median_ae"], R["p90_ae"], R["p99_ae"] = [float(g["ae"].quantile(q)) for q in (.5, .9, .99)]
    u = g.groupby("ulb_name").agg(mean_y=("actual_demand_mld", "mean"), mae=("ae", "mean"), bias=("e", "mean"))
    u["wape"] = u["mae"] / u["mean_y"]
    R["ulb_table"] = u.sort_values("mae", ascending=False).round(4).reset_index().to_dict("records")
    R["spearman_mae_vs_volume"] = float(u["mae"].corr(u["mean_y"], method="spearman"))
    sn_mae = (g["predicted_seasonal_naive_7_day_lag_mld"] - g["actual_demand_mld"]).abs().groupby(g["ulb_name"]).mean()
    R["ulbs_gb_beats_seasonal_naive"] = int((u["mae"] < sn_mae).sum())
    mo = g.groupby("m").agg(act=("actual_demand_mld", "sum"), pred=("predicted_gradient_boosting_mld", "sum"), mae=("ae", "mean"))
    R["monthly"] = mo.round(4).reset_index().to_dict("records")
    g["daytype"] = np.where(g["is_holiday"] == 1, "holiday", np.where(g["is_weekend"] == 1, "weekend", "weekday"))
    R["daytype"] = g.groupby("daytype").agg(n=("ae", "size"), mae=("ae", "mean")).round(4).reset_index().to_dict("records")
    R["tolerance_all"] = share(g)
    R["tolerance_by_band"] = {str(b): share(g[g["band"] == b]) for b in g["band"].cat.categories}

    # split-conformal 90% interval, scale = trailing 28-day mean known at forecast time
    def scale(df):
        s = df["rolling_mean_28"].fillna(df["rolling_mean_7"]).fillna(df["lag_1"]).fillna(df["ulb_name"].map(ulb_mean))
        return s
    sv = scale(V)
    score = (V["actual_demand_mld"] - V["predicted_gradient_boosting_mld"]).abs() / sv
    nV = len(score)
    qhat = float(np.quantile(score, min(1, np.ceil((nV + 1) * 0.9) / nV)))
    st = scale(T)
    lo, hi = T["predicted_gradient_boosting_mld"] - qhat * st, T["predicted_gradient_boosting_mld"] + qhat * st
    cov = (T["actual_demand_mld"] >= lo) & (T["actual_demand_mld"] <= hi)
    R["conformal90"] = dict(q=qhat, coverage=float(cov.mean()), mean_width=float((hi - lo).mean()),
                            coverage_by_band={str(b): float(cov[T["band"] == b].mean()) for b in T["band"].cat.categories},
                            coverage_by_month={int(k): float(x) for k, x in cov.groupby(T["m"]).mean().items()},
                            coverage_by_ulb_range=[float(cov.groupby(T["ulb_name"]).mean().min()), float(cov.groupby(T["ulb_name"]).mean().max())])

    # spike audit: target / mean of the previous 28 days (rolling_mean_28 is backward-looking)
    c = c.sort_values(["ulb_name", "date"]).copy()
    c["ratio"] = c["demand_mld"] / c["rolling_mean_28"]
    c["next"] = c.groupby("ulb_name")["demand_mld"].shift(-1)
    c["prev_ratio"] = c.groupby("ulb_name")["ratio"].shift(1)
    sp2 = c[c["ratio"] > 2]
    R["spike_audit"] = dict(rows_with_ratio=int(c["ratio"].notna().sum()), over_1_5=int((c["ratio"] > 1.5).sum()),
                            over_2=int((c["ratio"] > 2).sum()), under_0_5=int((c["ratio"] < .5).sum()),
                            by_split={s: [int((x["ratio"] > 1.5).sum()), int((x["ratio"] > 2).sum())] for s, x in c.groupby("split_suggestion")},
                            next_day_over_spike_range=[float((sp2["next"] / sp2["demand_mld"]).min()), float((sp2["next"] / sp2["demand_mld"]).max())])
    dl = c[(c["ulb_name"] == "Delhi") & (c["date"] == "2025-09-27")]
    R["spike_audit"]["delhi_max_row_ratio"] = float(dl["ratio"].iloc[0])
    tt = g.merge(c[["ulb_name", "date", "ratio", "prev_ratio"]], on=["ulb_name", "date"], how="left", suffixes=("", "_c"))
    flag, after = tt["ratio"] > 1.5, tt["prev_ratio"] > 1.5
    R["spike_audit"]["test_flagged"] = dict(n=int(flag.sum()), gb_mae=float(tt["ae"][flag].mean()), gb_mae_rest=float(tt["ae"][~flag].mean()),
                                            share_abs_error=float(tt["ae"][flag].sum() / tt["ae"].sum()),
                                            day_after_n=int(after.sum()), day_after_mae=float(tt["ae"][after].mean()))
    keep = ~(flag.values | after.values)
    sens = {}
    for k, cn in {"Gradient Boosting": MODEL_COLS["Gradient Boosting"], "Random Forest": MODEL_COLS["Random Forest"],
                  "Linear Regression": MODEL_COLS["Linear Regression"], "7-day seasonal naive": MODEL_COLS["7-day seasonal naive"],
                  "Last value (lag 1)": "pred_last_value"}.items():
        e = (tt[cn] - tt["actual_demand_mld"])[keep]
        sens[k] = dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), n=int(keep.sum()))
    R["spike_sensitivity_excluding_flagged_and_next_day"] = sens

    with open(os.path.join(out_dir, "supplementary_results.json"), "w") as f:
        json.dump(R, f, indent=1)

    make_figures(R, g, out_dir, data_dir)
    return R


def make_figures(R, g, out_dir, data_dir):
    plt.rcParams.update({"font.family": "serif", "font.size": 6.5, "axes.linewidth": .5, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 300})
    BL, OR, GR, RD = "#1f5fa8", "#d9741a", "#2a8c5a", "#c0392b"
    bands = [b[2] for b in BANDS]
    bl = ["<250", "250–999", "1,000–4,999", "≥5,000"]
    bt = pd.read_csv(os.path.join(data_dir, "test_metrics_by_demand_band.csv"))
    gb = bt[bt["Model"] == "Gradient Boosting"].set_index("Demand band (MLD)")
    n = R["band_n"]
    x = np.arange(4)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.25), gridspec_kw={"width_ratios": [1, 1.05, .8]})
    w = .38
    a.bar(x - w / 2, [gb.loc[k, "MAE_MLD"] for k in bands], w, color=BL, label="MAE")
    a.bar(x + w / 2, [gb.loc[k, "RMSE_MLD"] for k in bands], w, color=OR, label="RMSE")
    for i, k in enumerate(bands):
        a.text(i - w / 2, gb.loc[k, "MAE_MLD"] + 8, f"{gb.loc[k, 'MAE_MLD']:.0f}", ha="center", fontsize=5)
        a.text(i + w / 2, gb.loc[k, "RMSE_MLD"] + 8, f"{gb.loc[k, 'RMSE_MLD']:.0f}", ha="center", fontsize=5)
    a.set_xticks(x)
    a.set_xticklabels([f"{l}\n(n={n[k]:,})" for l, k in zip(bl, bands)], fontsize=5.5)
    a.set_ylabel("Gradient Boosting error (MLD)")
    a.set_xlabel("Observed-demand band (MLD)")
    a.legend(frameon=False, loc="upper left")
    a.set_title("(a)", loc="left", fontsize=7)
    mods = [("Gradient Boosting", BL), ("Random Forest", GR), ("Linear Regression", "#8e44ad"),
            ("Last value (lag 1)", "#7f8c8d"), ("7-day seasonal naive", RD)]
    w = .16
    for j, (m, col) in enumerate(mods):
        b.bar(x + (j - 2) * w, [R["band_mae"][m][k] for k in bands], w, color=col, label=m)
    b.set_yscale("log")
    b.set_xticks(x)
    b.set_xticklabels(bl, fontsize=5.5)
    b.set_ylabel("MAE (MLD, log scale)")
    b.set_xlabel("Observed-demand band (MLD)")
    b.set_ylim(3, 2500)
    b.legend(frameon=False, fontsize=5, loc="upper left")
    b.set_title("(b)", loc="left", fontsize=7)
    c.scatter(g["actual_demand_mld"], g["predicted_gradient_boosting_mld"], s=1.5, alpha=.25, color=BL, lw=0, rasterized=True)
    mx = g.loc[g["actual_demand_mld"].idxmax()]
    c.scatter([mx["actual_demand_mld"]], [mx["predicted_gradient_boosting_mld"]], marker="x", color=RD, s=18, label="Delhi maximum", zorder=5)
    c.plot([10, 20000], [10, 20000], "k--", lw=.6, label="Perfect prediction")
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(10, 20000); c.set_ylim(10, 20000)
    c.set_xlabel("Observed (MLD, log)"); c.set_ylabel("Predicted (MLD, log)")
    c.legend(frameon=False, fontsize=5, loc="upper left")
    c.set_title("(c)", loc="left", fontsize=7)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(out_dir, "figA_band_scatter.png"))
    plt.close(fig)

    mo = pd.DataFrame(R["monthly"])
    mn = list("JFMAMJJASOND")
    u = pd.DataFrame(R["ulb_table"]).head(10)
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(7.16, 2.25), gridspec_kw={"width_ratios": [1, 1, .9, .75]})
    a.plot(range(12), mo["act"] / 1000, "-o", color="k", ms=2.5, lw=.9, label="Actual")
    a.plot(range(12), mo["pred"] / 1000, "--s", color=BL, ms=2.5, lw=.9, label="Gradient Boosting")
    a.set_xticks(range(12)); a.set_xticklabels(mn)
    a.set_ylabel("Monthly total (×1,000 MLD)"); a.set_xlabel("Month (2025)")
    a.legend(frameon=False, loc="lower right", fontsize=5.5); a.grid(alpha=.25, lw=.4)
    a.set_title("(a)", loc="left", fontsize=7)
    b.bar(range(12), mo["mae"], color=OR, width=.7)
    b.axhline(R["all_models"]["Gradient Boosting"]["MAE"], color="k", lw=.6, ls=":")
    b.set_xticks(range(12)); b.set_xticklabels(mn)
    b.set_ylabel("Monthly MAE (MLD)"); b.set_xlabel("Month (2025)")
    for i, val in enumerate(mo["mae"]):
        b.text(i, val + .8, f"{val:.0f}", ha="center", fontsize=5)
    b.set_title("(b)", loc="left", fontsize=7)
    yy = np.arange(10)[::-1]
    c.barh(yy, u["mae"], color=BL)
    for i, val in enumerate(u["mae"]):
        c.text(val + 3, yy[i], f"{val:.0f}", va="center", fontsize=5)
    c.set_yticks(yy); c.set_yticklabels(u["ulb_name"], fontsize=5.5)
    c.set_xlabel("MAE (MLD)"); c.set_xlim(0, 300); c.set_title("(c)", loc="left", fontsize=7)
    d.barh(yy, u["bias"], color=[GR if val > 0 else RD for val in u["bias"]])
    d.axvline(0, color="k", lw=.5)
    for i, val in enumerate(u["bias"]):
        d.text(val + (3 if val >= 0 else -3), yy[i], f"{val:+.0f}", va="center", ha="left" if val >= 0 else "right", fontsize=5)
    d.set_yticks(yy); d.set_yticklabels([])
    d.set_xlabel("Pred − actual (MLD)"); d.set_xlim(-185, 60); d.set_title("(d)", loc="left", fontsize=7)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(out_dir, "figB_monthly_ulb.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/model_outputs")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    res = run(args.data_dir, args.out_dir)
    am = res["all_models"]
    print("Test MAE/RMSE:", {k: (round(v["MAE"], 2), round(v["RMSE"], 2)) for k, v in am.items()})
    print("Conformal 90% coverage:", round(res["conformal90"]["coverage"], 3))
    print("Spike rows >2x:", res["spike_audit"]["over_2"], "| written to", args.out_dir)
