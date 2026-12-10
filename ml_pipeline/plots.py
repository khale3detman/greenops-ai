import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from . import config as C

sns.set_theme(style="whitegrid")


def _save(fig, name):
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / name, dpi=130)
    plt.close(fig)


def forecast_plot(res, building_id, days=14):
    seg = res.dropna(subset=["y", "expected"]).iloc[-24 * days:]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(seg.index, seg["y"], label="actual", lw=1)
    ax.plot(seg.index, seg["expected"], label="expected", lw=1)
    fl = seg[seg["flag"]]
    ax.scatter(fl.index, fl["y"], color="red", s=14, label="anomaly", zorder=3)
    ax.set_title(f"{building_id}: actual vs expected (last {days} days of test)")
    ax.set_ylabel("kWh"); ax.legend()
    _save(fig, f"forecast_{building_id}.png")


def metrics_plot(metrics_df, building_id):
    t = metrics_df[metrics_df.split == "test"]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=t, x="model", y="MAE", ax=ax)
    ax.set_title(f"{building_id}: test MAE by model"); ax.tick_params(axis="x", rotation=25)
    _save(fig, f"model_comparison_{building_id}.png")


def anomaly_timeline(res, building_id):
    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.plot(res.index, res["rel_resid"] * 100, lw=0.5)
    fl = res[res["flag"]]
    ax.scatter(fl.index, fl["rel_resid"] * 100, color="red", s=10)
    ax.axhline(C.MIN_DEV_PCT, color="gray", ls="--")
    ax.set_ylabel("deviation %"); ax.set_title(f"{building_id}: relative residual (val+test)")
    _save(fig, f"anomalies_{building_id}.png")


def injection_plot(inj, building_id):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(inj["injected_increase_%"], inj["event_recall_%"], marker="o", label="event recall")
    ax.plot(inj["injected_increase_%"], inj["hour_recall_%"], marker="s", label="hour recall")
    ax.set_xlabel("injected increase %"); ax.set_ylabel("detected %"); ax.legend()
    ax.set_title(f"{building_id}: detection vs injected spike size")
    _save(fig, f"injection_{building_id}.png")
