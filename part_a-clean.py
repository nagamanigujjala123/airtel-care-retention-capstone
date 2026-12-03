"""Part A: audit, validate, clean. Run after part_a_ingest.py: python part_a_clean.py"""
import hashlib
import json
import os
import random
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, dedupe
from schema_check import SCHEMA, validate_record, MISSING

OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
            "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
            "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
               "agent_id", "resolution_hours", "text"]


def read_raw():
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def miss(s):
    return s.str.strip().isin(MISSING)


# ---------- audit ----------
def audit(raw, plans):
    num = lambda c: pd.to_numeric(raw[c].str.strip(), errors="coerce")
    ten, chg, total = num("tenure_months"), num("monthly_charges_inr"), num("total_billed_inr")
    comparable = ten.between(1, 72) & (chg > 0)
    plan_ok = set(plans.plan_id)
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", raw.drop_duplicates().subscriber_id.duplicated().sum()),
        ("missing_tenure_months", miss(raw.tenure_months).sum()),
        ("missing_monthly_charges_inr", miss(raw.monthly_charges_inr).sum()),
        ("missing_support_calls_30d", miss(raw.support_calls_30d).sum()),
        ("missing_plan_id", miss(raw.plan_id).sum()),
        ("contract_distinct_raw", raw.contract.nunique()),
        ("city_distinct_raw", raw.city.nunique()),
        ("tenure_out_of_range", (ten.notna() & ~ten.between(1, 72)).sum()),
        ("monthly_charges_not_positive", (chg <= 0).sum()),
        ("billing_total_mismatch", (comparable & (total != ten * chg)).sum()),
        ("unparseable_signup_date", pd.to_datetime(raw.signup_date, errors="coerce").isna().sum()),
        ("unknown_plan_id", ((raw.plan_id.str.strip() != "") & ~raw.plan_id.isin(plan_ok)).sum()),
    ]
    out = pd.DataFrame(checks, columns=["check", "value"])
    out["value"] = out["value"].astype(int)
    out.to_csv("outputs/audit_report.csv", index=False)
    return out


# ---------- clean subscribers (pure: works on a copy) ----------
def clean_subscribers(raw, plans):
    df = raw.copy()
    log = {}
    df = df.apply(lambda c: c.str.strip().str.replace(r"\s+", " ", regex=True))
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].mask(df[c].isin(MISSING), pd.NA)
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()

    n0 = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_dropped"] = n0 - len(df)
    n1 = len(df)
    df = (df.assign(_pos=np.arange(len(df)))
            .sort_values(["subscriber_id", "last_updated", "_pos"])
            .drop_duplicates("subscriber_id", keep="last").drop(columns="_pos"))
    log["stale_key_duplicates_dropped"] = n1 - len(df)

    no_plan = df.plan_id.isna()
    bad_plan = ~no_plan & ~df.plan_id.isin(plans.plan_id)
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.subscriber_id[no_plan], "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.subscriber_id[bad_plan], "reason": "unknown_plan_id"})])
    df = df[~(no_plan | bad_plan)]
    log["rejected_subscribers"] = int(no_plan.sum() + bad_plan.sum())

    ten = pd.to_numeric(df.tenure_months, errors="coerce")
    ten = ten.where(ten.between(1, 72))
    chg = pd.to_numeric(df.monthly_charges_inr, errors="coerce")
    chg = chg.where(chg > 0)
    calls = pd.to_numeric(df.support_calls_30d, errors="coerce")
    t_imp, c_imp, s_imp = ten.isna(), chg.isna(), calls.isna()
    log.update(imputed_tenure_months=int(t_imp.sum()), imputed_monthly_charges_inr=int(c_imp.sum()),
               imputed_support_calls_30d=int(s_imp.sum()))
    ten = ten.fillna(ten.median()).round().astype(int)
    calls = calls.fillna(calls.median()).round().astype(int)
    chg = chg.fillna(chg.groupby(df.plan_id).transform("median"))      # median of the same plan

    sd = pd.to_datetime(df.signup_date, errors="coerce")
    total = pd.to_numeric(df.total_billed_inr, errors="coerce")
    mismatch = ~t_imp & ~c_imp & (total != ten * chg)
    log["billing_mismatch_flagged"] = int(mismatch.sum())
    log["signup_date_invalid_flagged"] = int(sd.isna().sum())

    out = pd.DataFrame({
        "subscriber_id": df.subscriber_id, "name": df.name, "phone": df.phone, "city": df.city,
        "plan_id": df.plan_id, "contract": df.contract, "tenure_months": ten, "monthly_charges_inr": chg,
        "support_calls_30d": calls, "autopay": df.autopay, "signup_date": sd.dt.strftime("%Y-%m-%d").fillna(""),
        "cancellation_reason": df.cancellation_reason,
        "retention_offer_declined": pd.to_numeric(df.retention_offer_declined).astype(int),
        "churned": pd.to_numeric(df.churned).astype(int),
        "tenure_months_imputed": t_imp, "monthly_charges_inr_imputed": c_imp,
        "support_calls_30d_imputed": s_imp, "billing_mismatch": mismatch, "signup_date_invalid": sd.isna()})
    out = out[OUT_COLS].sort_values("subscriber_id").reset_index(drop=True)
    return out, rejected, log


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------- validation report ----------
def validate_frame(df, stage):
    counts, bad_rows = Counter(), 0
    for rec in df.to_dict("records"):
        v = validate_record(rec, SCHEMA)
        bad_rows += bool(v)
        counts.update(v)
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# ---------- imputation experiment ----------
def imputation_experiment(subs):
    known = subs[~subs.monthly_charges_inr_imputed].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hide = rng.sample(range(len(known)), 200)
    truth = known.loc[hide, "monthly_charges_inr"]
    visible = known.drop(index=hide)
    plan_med = visible.groupby("plan_id").monthly_charges_inr.median()
    guesses = {"global_mean": pd.Series(visible.monthly_charges_inr.mean(), index=truth.index),
               "global_median": pd.Series(visible.monthly_charges_inr.median(), index=truth.index),
               "plan_median": known.loc[hide, "plan_id"].map(plan_med)}
    res = pd.DataFrame({"strategy": list(guesses), "mae_inr": [round((truth - g).abs().mean(), 2) for g in guesses.values()]})
    res.to_csv("outputs/imputation_experiment.csv", index=False)
    return res


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    plans = pd.read_csv("data/plans.csv")
    raw = read_raw()
    audit(raw, plans)

    hashes = []
    for _ in range(2):                                                   # two separate full runs
        subs, rej_subs, log = clean_subscribers(raw, plans)
        subs.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(sha256("data/clean/subscribers.csv"))
    assert hashes[0] == hashes[1], "cleaning is not repeatable"

    rows = validate_frame(raw, "raw")
    clean_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    rows += validate_frame(clean_str, "clean")
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv("outputs/validation_report.csv", index=False)

    keep = set(subs.subscriber_id)
    api_rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(dedupe(api_rows))
    orphan_t = ~tickets.subscriber_id.isin(keep)
    rej_t = pd.DataFrame({"entity": "ticket", "record_id": tickets.ticket_id[orphan_t], "reason": "orphan_subscriber"})
    tickets = tickets[~orphan_t].copy()
    tickets["created_at"] = pd.to_datetime(tickets.created_at).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id")[TICKET_COLS]
    tickets.to_csv("data/clean/tickets.csv", index=False)

    usage = pd.read_csv("data/monthly_usage.csv")
    orphan_u = ~usage.subscriber_id.isin(keep)
    rej_u = pd.DataFrame({"entity": "monthly_usage",
                          "record_id": usage.subscriber_id[orphan_u] + "|" + usage.month[orphan_u],
                          "reason": "orphan_subscriber"})
    usage[~orphan_u].to_csv("data/clean/monthly_usage.csv", index=False)

    pd.concat([rej_subs, rej_t, rej_u]).to_csv("outputs/rejected_rows.csv", index=False)
    log.update(subscribers_out=len(subs), tickets_out=len(tickets), usage_rows_out=int((~orphan_u).sum()),
               rejected_tickets=int(orphan_t.sum()), rejected_usage_rows=int(orphan_u.sum()),
               sha256_run1=hashes[0], sha256_run2=hashes[1])
    keys = ["exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers",
            "imputed_tenure_months", "imputed_monthly_charges_inr", "imputed_support_calls_30d",
            "billing_mismatch_flagged", "signup_date_invalid_flagged", "subscribers_out", "tickets_out",
            "usage_rows_out", "rejected_tickets", "rejected_usage_rows", "sha256_run1", "sha256_run2"]
    json.dump({k: log[k] for k in keys}, open("outputs/clean_log.json", "w"), indent=2)
    print(imputation_experiment(subs))


if __name__ == "__main__":
    main()