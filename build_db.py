"""Part B: build data/care.db from the clean files and prove the constraints work."""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
SUB_SQL = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
           "monthly_charges_inr, autopay, retention_offer_declined, churned{extra}) "
           "VALUES (?, ?, ?, ?, ?, ?, 12, 299, 0, 0, 0{ph})")


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")           # needed on every connection
    return con


def load(con):
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    drop = [c for c in subs.columns if c.endswith("_imputed")] + ["billing_mismatch", "signup_date_invalid"]
    subs = subs.drop(columns=drop)
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)     # Yes -> 1, No -> 0
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    for name, df in [("plans", plans), ("agents", agents), ("subscribers", subs),
                     ("tickets", tickets), ("monthly_usage", usage)]:   # parents before children
        df.to_sql(name, con, if_exists="append", index=False)
    con.commit()


def counts(con):
    rows = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0])
            for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]]
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(rows)


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    sub = lambda sid, plan, phone, name="Test User": (
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, autopay, retention_offer_declined, churned) "
        "VALUES (?, ?, ?, 'Delhi', ?, 'one-year', 12, 299, 0, 0, 0)", (sid, name, phone, plan))
    tests = {
        "fk_unknown_plan": sub("S9001", "P99", "0000000001"),
        "pk_duplicate": sub("S0001", "P01", "0000000002"),
        "unique_phone": sub("S9003", "P01", existing_phone),
        "not_null_name": sub("S9004", "P01", "0000000004", name=None),
        "fk_unknown_subscriber": (
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, "
            "agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', '2026-08-02T10:00:00', 'billing', "
            "'app', 'Low', 'Delhi', 'A01', 5.0, 'test')", ()),
    }
    results = []
    for name, (sql, params) in tests.items():
        try:
            con.execute(sql, params)
            results.append((name, "false", ""))
        except sqlite3.IntegrityError as e:
            results.append((name, "true", str(e)))
        finally:
            con.rollback()
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9005', 'Test User', '0000000005', 'Delhi', 'P01', 'one-year', 12, 299, 0, 0, 0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9005'").fetchone()
    results.append(("defaults", "false", "country=%s;support_calls_30d=%s" % (country, calls)))
    con.rollback()
    pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)
    print(pd.DataFrame(results, columns=["test", "raised", "message"]))


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())
    load(con)
    counts(con)
    constraint_tests(con)
    con.close()


if __name__ == "__main__":
    main()