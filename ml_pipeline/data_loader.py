import pandas as pd
from . import config as C


def _find(name):
    hits = sorted(C.DATA_DIR.rglob(name))
    if not hits:
        raise FileNotFoundError(f"'{name}' not found under {C.DATA_DIR}. Check DATA_DIR / file names in config.py")
    return hits[0]


def _check_cols(cols, needed, label):
    missing = [c for c in needed if c not in cols]
    if missing:
        raise KeyError(f"{label}: missing columns {missing}. Actual columns: {list(cols)[:40]}. "
                       f"Fix the names in config.COL")


def load_metadata():
    meta = pd.read_csv(_find(C.METADATA_FILE))
    c = C.COL
    _check_cols(meta.columns, [c["building"], c["site"], c["usage"], c["subusage"], c["sqm"]], "metadata")
    meta[c["usage"]] = meta[c["usage"]].astype("string").str.strip()
    meta = meta[meta[c["usage"]] == C.PRIMARY_USAGE].copy()
    if meta.empty:
        raise ValueError(f"No '{C.PRIMARY_USAGE}' buildings found in BDG2 metadata.")
    return meta


def load_electricity_wide():
    """ملف الكهرباء wide: صف لكل ساعة وعمود لكل مبنى."""
    path = _find(C.ELECTRICITY_FILE)
    _check_cols(pd.read_csv(path, nrows=0).columns, [C.COL["ts"]], "electricity")
    wide = pd.read_csv(path, parse_dates=[C.COL["ts"]], index_col=C.COL["ts"])
    wide = wide[~wide.index.duplicated(keep="first")].sort_index()
    return wide.astype("float32")


def load_weather(site_id):
    w = pd.read_csv(_find(C.WEATHER_FILE))
    c = C.COL
    _check_cols(w.columns, [c["ts"], c["site"], c["temp"]], "weather")
    w = w[w[c["site"]] == site_id].copy()
    w[c["ts"]] = pd.to_datetime(w[c["ts"]])
    w = w[~w[c["ts"]].duplicated(keep="first")].set_index(c["ts"]).sort_index()
    return w[[c["temp"]]].rename(columns={c["temp"]: "temp"})


def candidate_buildings(meta, wide):
    """جدول يساعدك تختار المبنى: اكتمال القراءات + نسبة الأصفار + كام مبنى مثيل صالح في نفس الموقع/النوع."""
    c = C.COL
    comp = wide.notna().mean().rename("completeness")
    zero = (wide == 0).mean().rename("zero_share")
    m = meta.set_index(c["building"])[[c["site"], c["usage"], c["subusage"], c["sqm"]]]
    m = m.join(comp, how="inner").join(zero)
    good = m[m.completeness >= C.MIN_COMPLETENESS]
    grp = good.groupby([c["site"], c["subusage"]]).size().rename("n_good_in_group")
    m = m.join(grp, on=[c["site"], c["subusage"]])
    m["n_good_in_group"] = m["n_good_in_group"].fillna(0).astype(int)
    return m.sort_values(["n_good_in_group", "completeness"], ascending=False)


def pick_target(cands):
    c = C.COL
    pool = cands[(cands[c["usage"]] == C.PRIMARY_USAGE) & (cands.completeness >= C.MIN_COMPLETENESS)]
    if pool.empty:
        raise ValueError(f"No qualifying '{C.PRIMARY_USAGE}' buildings available.")
    pool = pool[pool.n_good_in_group >= 1 + C.N_PEERS] if (pool.n_good_in_group >= 1 + C.N_PEERS).any() else pool
    return pool.index[0]


def get_peers(cands, building_id):
    c = C.COL
    row = cands.loc[building_id]
    same = cands[(cands[c["site"]] == row[c["site"]]) & (cands[c["subusage"]] == row[c["subusage"]])
                 & (cands.completeness >= C.MIN_COMPLETENESS)]
    return [b for b in same.index if b != building_id][: C.N_PEERS]
