"""
تشغيل كامل:  python -m ml_pipeline.run_pipeline            (من فولدر الريبو)
اختيار مبنى بنفسك:  python -m ml_pipeline.run_pipeline --building اسم_المبنى
"""
import argparse
import pandas as pd
from . import anomaly as A
from . import config as C
from . import data_loader as D
from . import evaluate as E
from . import export as X
from . import features as F
from . import models as M
from . import plots as P


def run_building(bid, wide, meta, cands, weather):
    print(f"\n=== {bid} ===")
    y = wide[bid].dropna()
    df = F.build_features(y, weather)
    feats = F.feature_columns()
    i1, i2 = M.split_indices(len(df))
    print(f"rows={len(df)}  missing_y={df['y'].isna().mean():.1%}  "
          f"train<{df.index[i1].date()}  val<{df.index[i2].date()}  test until {df.index[-1].date()}")

    preds = M.get_predictions(df, feats, i1)
    mt = E.compare_models(df, preds, i1, i2)
    print(mt.round(2).to_string(index=False))

    # أحسن موديل على الـ validation (من غير seasonal naive لأنه بيعتمد على آخر أسبوع فعلي)
    elig = mt[(mt.split == "val") & (~mt.model.isin(M.BASELINES_FOR_REFERENCE))]
    best = elig.sort_values("MAE").iloc[0]["model"]
    print(f"best ML model on validation (MAE, excluding reference baselines): {best}")

    df["expected"] = preds[best]
    med, scale = A.fit_threshold(df["y"].iloc[i1:i2], df["expected"].iloc[i1:i2])
    vt = df.iloc[i1:]                                        # val + test: out-of-sample للموديل
    res = vt.join(A.flag_series(vt["y"], vt["expected"], med, scale))
    res["iso_flag"] = A.isolation_forest_check(df, A.flag_series(df["y"], df["expected"], med, scale), i1, i2).iloc[i1:]

    test = res.iloc[i2 - i1:]
    inj, fp = E.injection_test(test["y"], test["expected"], med, scale)
    heat = E.heat_check(test, test["flag"])
    print("\nanomaly threshold: median=%.3f scale=%.3f" % (med, scale))
    print("false-alarm rate on test (hours flagged / valid hours): %.2f%%" % fp)
    print("heat check:", heat)
    print(inj.to_string(index=False))
    both = (test["flag"] & test["iso_flag"]).sum()
    print(f"flagged hours in test: residual-method={int(test['flag'].sum())}  IsolationForest={int(test['iso_flag'].sum())}  both={int(both)}")

    P.forecast_plot(res, bid); P.metrics_plot(mt, bid); P.anomaly_timeline(res, bid); P.injection_plot(inj, bid)
    mt.assign(building_id=bid).to_csv(C.OUT_DIR / f"metrics_{bid}.csv", index=False)
    inj.to_csv(C.OUT_DIR / f"injection_{bid}.csv", index=False)
    return res, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", default=None)
    args = ap.parse_args()
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = D.load_metadata()
    wide = D.load_electricity_wide()
    cands = D.candidate_buildings(meta, wide)
    cands.to_csv(C.OUT_DIR / "candidate_buildings.csv")
    target = args.building or D.pick_target(cands)
    peers = D.get_peers(cands, target)
    print("target:", target, "| peers:", peers)

    c = C.COL
    site = cands.loc[target, c["site"]]
    weather = D.load_weather(site)
    results, records = {}, []
    meta_i = meta.set_index(c["building"])
    for bid in [target] + peers:
        res, full = run_building(bid, wide, meta, cands, weather)
        results[bid] = full
        records += X.anomalies_to_records(res, bid, meta_i.loc[bid])
    X.write_json_csv(records)
    db = X.write_db(results, meta, {site: weather})
    print(f"\nexported {len(records)} anomaly rows -> {C.OUT_DIR / 'anomalies.json'}")
    print("db for backend integration ->", db)


if __name__ == "__main__":
    main()
