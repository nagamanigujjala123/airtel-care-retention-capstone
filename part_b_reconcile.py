"""Reconcile SQLite answers with pandas and DuckDB.
Note on tolerance: SQL ROUND rounds a half away from zero, pandas rounds a half to the even digit,
so two engines can differ by exactly 0.01 on an exact half (e.g. S1861 in q08: -15.63 vs -15.62).
Numeric columns are therefore compared with abs(a - b) <= 0.01 + 1e-9."""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

subs = pd.read_sql_query("SELECT * FROM subscribers", con)
plans = pd.read_sql_query("SELECT * FROM plans", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
SQL = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def compare(name, engine, sql_df, other, keys):
    other = other[list(sql_df.columns)]
    a = sql_df.sort_values(keys).reset_index(drop=True)
    b = other.sort_values(keys).reset_index(drop=True)
    match = len(a) == len(b)
    if match:
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                x, y = a[c].astype(float).to_numpy(), b[c].astype(float).to_numpy()
                match &= bool(np.all((np.isnan(x) & np.isnan(y)) | np.isclose(x, y, atol=TOL, rtol=0)))
            else:
                match &= bool((a[c].astype(str) == b[c].astype(str)).all())
    return (name, engine, len(sql_df), len(other), bool(match))


def p_q02():
    m = subs.merge(plans, on="plan_id")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = 100.0 * g["churned"] / g["subscribers"]
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].round(2)


def p_q03():
    c = subs.groupby("plan_id").size().rename("subscribers").reset_index()
    m = plans.merge(c, on="plan_id", how="left").fillna({"subscribers": 0})
    m["subscribers"] = m["subscribers"].astype(int)
    return m[["plan_id", "plan_name", "subscribers"]]


def p_q05():
    b = set(tickets.loc[tickets.category == "billing", "subscriber_id"])
    r = set(tickets.loc[tickets.category == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r),
                          "n_intersect": len(b & r), "n_billing_only": len(b - r)}])


def p_q07():
    d = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                         ascending=[True, False, True]).copy()
    g = d.groupby("city")
    d["row_num"] = g.cumcount() + 1
    d["rnk"] = g["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g["monthly_charges_inr"].transform("mean").round(2)
    d = d[d.row_num <= 3]
    return d[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk",
              "city_avg_charges_inr"]]


def p_q08():
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = g.shift(1)
    u["avg3"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    o = u[u.month == "2026-10"].copy()
    o["usage_oct_gb"] = o["data_gb"]
    o["usage_sep_gb"] = o["prev"]
    o["usage_change_pct"] = (100.0 * (o["data_gb"] - o["prev"]) / o["prev"]).round(2)
    o["usage_3m_avg_gb"] = o["avg3"].round(2)
    return o[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


def d_q07():
    return duckdb.sql("""
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
               ROUND(city_avg, 2) AS city_avg_charges_inr
        FROM (SELECT city, subscriber_id, monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
                RANK()       OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg
              FROM subs)
        WHERE row_num <= 3""").df()


def sql_df(name):
    return pd.read_csv("outputs/sql_%s.csv" % name)


def timed(fn, repeats=3):
    best = 1e9
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return round(best, 4)


rec = [
    compare("q02", "pandas", sql_df("q02_plan_summary"), p_q02(), ["plan_id"]),
    compare("q03", "pandas", sql_df("q03_plan_leftjoin"), p_q03(), ["plan_id"]),
    compare("q05", "pandas", sql_df("q05_set_operations"), p_q05(), ["n_union_all"]),
    compare("q07", "pandas", sql_df("q07_top_per_city"), p_q07(), ["city", "row_num"]),
    compare("q08", "pandas", sql_df("q08_usage_trend"), p_q08(), ["subscriber_id"]),
    compare("q07", "duckdb", sql_df("q07_top_per_city"), d_q07(), ["city", "row_num"]),
]
pd.DataFrame(rec, columns=["query", "engine", "rows_sql", "rows_other", "match"]) \
    .to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

# q01 without LIMIT/OFFSET
unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+", "", SQL["q01_filter"], flags=re.I)
n = len(pd.read_sql_query(unpaged, con))
open("outputs/q01_unpaged_rows.txt", "w").write("%d\n" % n)

# timings (informational)
timing = []
for q, fn_p, name in [("q07", p_q07, "q07_top_per_city"), ("q08", p_q08, "q08_usage_trend")]:
    timing.append(("sqlite", q, timed(lambda: pd.read_sql_query(SQL[name], con))))
    timing.append(("pandas", q, timed(fn_p)))
timing.append(("duckdb", "q07", timed(d_q07)))
timing.append(("duckdb", "q08", timed(lambda: duckdb.sql("""
    SELECT subscriber_id, usage_oct_gb, usage_sep_gb, usage_change_pct, usage_3m_avg_gb FROM (
      SELECT subscriber_id, month, data_gb AS usage_oct_gb,
             LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
             ROUND(100.0 * (data_gb - LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month))
                   / LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month), 2) AS usage_change_pct,
             ROUND(AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS usage_3m_avg_gb
      FROM usage) WHERE month = '2026-10'""").df())))
pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)

# the feature table that Part D trains on
shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
print(pd.read_csv("outputs/sql_pandas_reconciliation.csv"))