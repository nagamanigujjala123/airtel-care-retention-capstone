"""Part C: statistical evidence on Part A's clean tickets.

Run from the project root:
    python outputs/part_c_stats.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

def _find_root():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.dirname(script_dir),  # <root>/outputs/part_c_stats.py -> <root>
        os.getcwd(),
        os.path.join(os.path.dirname(script_dir), "airtel-care-retention-capstone"),
    ]
    for base in candidates:
        if os.path.exists(os.path.join(base, "data", "clean", "tickets.csv")):
            return base
    return os.path.dirname(script_dir)


ROOT = _find_root()
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)
METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

tickets = pd.read_csv(os.path.join(DATA, "clean", "tickets.csv"))
closed = tickets[tickets["resolution_hours"].notna()].copy()      # 3,492 closed tickets
closed["created_at"] = pd.to_datetime(closed["created_at"])
hrs = closed["resolution_hours"].astype(float)
values = hrs.to_numpy()                                           # row order of tickets.csv
pop_mean = hrs.mean()
pop_sd = hrs.std(ddof=0)

# ---- Task 1: descriptives and outliers --------------------------------------------------
q1, q3 = hrs.quantile(0.25), hrs.quantile(0.75)
iqr = q3 - q1
pd.DataFrame({"metric": ["n", "mean", "median", "std_sample", "std_population", "skew", "q1", "q3"],
              "value": [len(hrs), pop_mean, hrs.median(), hrs.std(ddof=1), pop_sd, hrs.skew(), q1, q3]}
             ).to_csv(os.path.join(OUT, "descriptives.csv"), index=False)

rows = [("IQR", k, int((hrs > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
z = (hrs - pop_mean) / pop_sd
rows.append(("z-score", 3, int((z.abs() > 3).sum())))
pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv(os.path.join(OUT, "outliers.csv"), index=False)

# ---- Task 2: sampling and CLT -----------------------------------------------------------
pop_share = closed["city"].value_counts(normalize=True)


def tvd(sample):
    share = sample["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0.0)
    return 0.5 * float((share - pop_share).abs().sum())


n_target = 400
alloc = closed["city"].value_counts(normalize=True) * n_target
counts = alloc.astype(int)
remainder = n_target - int(counts.sum())
for city in (alloc - counts).nlargest(remainder).index:
    counts[city] += 1
stratified = pd.concat(
    [grp.sample(n=int(counts[name]), random_state=7) for name, grp in closed.groupby("city")]
)

samples = {
    "srs": closed.sample(n_target, random_state=7),
    "stratified": stratified,
    "convenience": closed.sort_values(["city", "ticket_id"]).head(n_target),
}
pd.DataFrame([{"method": m, "n": len(s), "mean_error": abs(s["resolution_hours"].mean() - pop_mean),
               "city_tvd": tvd(s)} for m, s in samples.items()]).to_csv(os.path.join(OUT, "sampling.csv"), index=False)

rng = np.random.default_rng(42)
means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
emp_sd = float(means.std(ddof=1))
theo_se = float(pop_sd / np.sqrt(50))
with open(os.path.join(OUT, "clt.json"), "w") as f:
    json.dump({"empirical_sd_of_means": emp_sd, "theoretical_se": theo_se, "ratio": emp_sd / theo_se,
               "skew_of_means": float(pd.Series(means).skew()), "skew_of_population": float(hrs.skew())}, f, indent=2)

# ---- Task 3: five hypothesis tests ------------------------------------------------------
def decision(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


tests = []
# T1 one-sample, H0 mean = 24
n = len(hrs)
t1 = (pop_mean - 24) / (hrs.std(ddof=1) / np.sqrt(n))
p1 = 2 * stats.t.sf(abs(t1), n - 1)
tests.append(("T1", "one-sample t: mean resolution = 24 h", t1, n - 1, p1))

# T2 weekday vs weekend, Welch SE with n1+n2-2 df (deliberate simplification)
wk = hrs[closed["created_at"].dt.day_of_week < 5]
we = hrs[closed["created_at"].dt.day_of_week >= 5]
n1, n2 = len(wk), len(we)
t2 = (wk.mean() - we.mean()) / np.sqrt(wk.var(ddof=1) / n1 + we.var(ddof=1) / n2)
df2 = n1 + n2 - 2
tests.append(("T2", "weekday vs weekend mean resolution", t2, df2, 2 * stats.t.sf(abs(t2), df2)))

# T3 paired, agents before - after
ag = pd.read_csv(os.path.join(DATA, "agents.csv"))
d = (ag["hours_before"] - ag["hours_after"]).to_numpy()
t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
tests.append(("T3", "paired t: agent hours before - after = 0", t3, len(d) - 1, 2 * stats.t.sf(abs(t3), len(d) - 1)))

# T4 one-way ANOVA across metro cities (df column = between-groups df)
metro = closed[closed["city"].isin(METRO)]
groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METRO]
f4, p4 = stats.f_oneway(*groups)
tests.append(("T4", "ANOVA: equal mean resolution across 4 metro cities", f4, len(METRO) - 1, p4))

# T5 chi-square, city x channel
chi2, p5, dof5, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
tests.append(("T5", "chi-square: channel mix independent of city", chi2, dof5, p5))

pd.DataFrame([(a, b, float(c), int(dd), float(p), decision(p)) for a, b, c, dd, p in tests],
             columns=["test_id", "description", "statistic", "df", "p_value", "decision"]
             ).to_csv(os.path.join(OUT, "hypothesis_tests.csv"), index=False)

# ---- Task 4: confidence intervals and error rates ---------------------------------------
ci = []
for c in METRO:
    x = metro.loc[metro["city"] == c, "resolution_hours"]
    m, se, k = x.mean(), x.std(ddof=1) / np.sqrt(len(x)), stats.t.ppf(0.975, len(x) - 1)
    ci.append((c, len(x), m, m - k * se, m + k * se))
pd.DataFrame(ci, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(os.path.join(OUT, "confidence_intervals.csv"), index=False)

err = []
for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    pop = values - values.mean() + true_mean
    g = np.random.default_rng(11)                                  # fresh generator per scenario
    crit = stats.t.ppf(0.975, size - 1)
    rejects = 0
    for _ in range(2000):
        s = g.choice(pop, size=size, replace=True)
        t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
        rejects += abs(t) > crit
    err.append((true_mean, size, rejects / 2000))
pd.DataFrame(err, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(os.path.join(OUT, "error_rates.csv"), index=False)
print("part C done")
