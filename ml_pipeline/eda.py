"""Phase 1: استكشاف + جودة البيانات.   python -m ml_pipeline.eda"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from . import config as C
from . import data_loader as D
from . import features as F
from . import plots as P


def main():
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, wide = D.load_metadata(), D.load_electricity_wide()
    print("metadata:", meta.shape, "| electricity (hours x buildings):", wide.shape)
    print("time range:", wide.index.min(), "->", wide.index.max())
    print("duplicate timestamps removed by loader; irregular steps:",
          int((wide.index.to_series().diff().dropna() != wide.index[1] - wide.index[0]).sum()))
    comp = wide.notna().mean()
    print("completeness: min=%.2f median=%.2f max=%.2f" % (comp.min(), comp.median(), comp.max()))
    print("buildings with completeness >= %.0f%%: %d" % (C.MIN_COMPLETENESS * 100, (comp >= C.MIN_COMPLETENESS).sum()))
    print("negative readings:", int((wide < 0).sum().sum()))

    cands = D.candidate_buildings(meta, wide)
    cands.to_csv(C.OUT_DIR / "candidate_buildings.csv")
    print("\ntop candidates:\n", cands.head(10).to_string())

    target = D.pick_target(cands)
    site = cands.loc[target, C.COL["site"]]
    df = F.build_features(wide[target].dropna(), D.load_weather(site))
    print("\nselected:", target, "site:", site, "| zero share: %.2f%%" % (cands.loc[target, "zero_share"] * 100))

    fig, axs = plt.subplots(1, 3, figsize=(18, 4))
    comp.hist(bins=30, ax=axs[0]); axs[0].set_title("completeness per building")
    piv = df.pivot_table(index="dayofweek", columns="hour", values="y", aggfunc="mean")
    sns.heatmap(piv, ax=axs[1], cmap="viridis"); axs[1].set_title(f"{target}: mean kWh by weekday x hour")
    axs[2].scatter(df["temp"], df["y"], s=2, alpha=0.3); axs[2].set_xlabel("temp"); axs[2].set_title("kWh vs temperature")
    P._save(fig, "eda_overview.png")
    print("saved:", C.OUT_DIR / "eda_overview.png")


if __name__ == "__main__":
    main()
