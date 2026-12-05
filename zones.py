# Part B (Kevin). Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Kevin Sicat.

"""Assign trip pickup/dropoff points to 2020 NTA / CDTA / borough."""
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NTA_PATH = os.path.join(HERE, "boundaries", "nta2020.geojson")
ZONES_PATH = os.path.join(HERE, "zones.parquet")
CSV_PATH = os.path.join(HERE, "NYC.csv")
ZONE_COLS = ["pu_nta", "pu_cdta", "pu_boro", "do_nta", "do_cdta", "do_boro"]

OUTSIDE = "OUTSIDE"
SNAP_FEET = 656  # ~200 m in EPSG:2263 units
_COLS = ["nta2020", "cdta2020", "boroname", "ntaname", "geometry"]


def load_ntas(path=NTA_PATH):
    ntas = gpd.read_file(path)
    ntas.columns = [c.lower() for c in ntas.columns]
    ntas = ntas[_COLS].copy()
    # Official data labels QN0151 (Rikers Island) "Bronx" although its CDTA is QN01
    # (Queens). Use each CDTA's majority borough so CDTA -> borough is one-to-one.
    ntas["boroname"] = ntas.groupby("cdta2020")["boroname"].transform(lambda s: s.mode().iloc[0])
    if ntas.crs is None:
        ntas = ntas.set_crs("EPSG:4326")
    return ntas.to_crs("EPSG:4326").reset_index(drop=True)


def check_nesting(ntas):
    bad = ntas[[not n.startswith(c) for n, c in zip(ntas["nta2020"], ntas["cdta2020"])]]
    if len(bad):
        raise ValueError(f"NTA codes not nested in their CDTA: {bad['nta2020'].tolist()}")
    nb = ntas.groupby("cdta2020")["boroname"].nunique()
    if (nb != 1).any():
        raise ValueError(f"CDTAs spanning several boroughs: {nb[nb != 1].index.tolist()}")


def assign_points(lat, lon, ntas):
    """Return DataFrame[nta, cdta, boro], one row per input point, in input order."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    # Integer keys at 1e-4 degree (~11 m) so duplicates collapse exactly.
    pts = pd.DataFrame({"ky": np.round(lat * 1e4).astype("int64"),
                        "kx": np.round(lon * 1e4).astype("int64")})
    uniq = pts.drop_duplicates().reset_index(drop=True)
    geom = gpd.points_from_xy(uniq["kx"] / 1e4, uniq["ky"] / 1e4)
    gpts = gpd.GeoDataFrame(uniq, geometry=geom, crs="EPSG:4326")
    polys = ntas[["nta2020", "cdta2020", "boroname", "geometry"]]

    hit = gpd.sjoin(gpts, polys, how="inner", predicate="within")
    hit = hit[~hit.index.duplicated(keep="first")]
    res = pd.DataFrame(index=uniq.index, columns=["nta", "cdta", "boro"], dtype=object)
    res.loc[hit.index, ["nta", "cdta", "boro"]] = hit[["nta2020", "cdta2020", "boroname"]].values

    miss = gpts.loc[~gpts.index.isin(hit.index)]
    if len(miss):
        near = gpd.sjoin_nearest(miss.to_crs("EPSG:2263"), polys.to_crs("EPSG:2263"),
                                 how="inner", max_distance=SNAP_FEET)
        near = near[~near.index.duplicated(keep="first")]
        res.loc[near.index, ["nta", "cdta", "boro"]] = near[["nta2020", "cdta2020", "boroname"]].values

    res = res.fillna(OUTSIDE)
    out = pd.concat([uniq[["ky", "kx"]], res], axis=1)
    return pts.merge(out, on=["ky", "kx"], how="left")[["nta", "cdta", "boro"]]


def build_zone_table(df, ntas):
    pu = assign_points(df["pickup_latitude"].values, df["pickup_longitude"].values, ntas)
    do = assign_points(df["dropoff_latitude"].values, df["dropoff_longitude"].values, ntas)
    return pd.DataFrame({
        "id": df["id"].values,
        "pu_nta": pu["nta"].values, "pu_cdta": pu["cdta"].values, "pu_boro": pu["boro"].values,
        "do_nta": do["nta"].values, "do_cdta": do["cdta"].values, "do_boro": do["boro"].values,
    })


def build_cache(path=ZONES_PATH, csv_path=CSV_PATH):
    """Build zones.parquet for ALL trips in NYC.csv and save it. Returns the table."""
    import data_prep as dp

    df = dp.load_data(csv_path)
    ntas = load_ntas()
    check_nesting(ntas)
    table = build_zone_table(df, ntas)
    table.to_parquet(path, index=False)
    return table


def add_zones(df, path=ZONES_PATH):
    if not os.path.exists(path):
        build_cache(path)
    table = pd.read_parquet(path)
    df = df.drop(columns=[c for c in ZONE_COLS if c in df.columns])
    out = df.merge(table, on="id", how="left", validate="m:1")
    missing = int(out["pu_nta"].isna().sum())
    if missing:
        raise ValueError(f"stale {path}: {missing} ids missing, delete it to rebuild")
    out.index = df.index
    return out


if __name__ == "__main__":
    t0 = time.time()
    table = build_cache()
    print("rows:", len(table))
    print("OUTSIDE pickup share: %.4f" % (table["pu_nta"] == OUTSIDE).mean())
    print("OUTSIDE dropoff share: %.4f" % (table["do_nta"] == OUTSIDE).mean())
    print("runtime: %.1fs" % (time.time() - t0))
