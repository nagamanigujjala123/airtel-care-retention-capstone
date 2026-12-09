"""Part B: run every named query in queries.sql and save each result under outputs/."""
import os
import re
import sqlite3

import pandas as pd

DB = "data/care.db"
QUERIES = "queries.sql"
OUT_DIR = "outputs"
NAME_RE = re.compile(r"(?m)^--\s*name:\s*(\S+)\s*$")


def read_queries(path=QUERIES):
    """Return {name: sql} for each '-- name: ...' block in the file."""
    text = open(path, encoding="utf-8").read()
    marks = list(NAME_RE.finditer(text))
    queries = {}
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        sql = text[mark.end():end].strip()
        if sql.endswith(";"):
            sql = sql[:-1].rstrip()
        queries[mark.group(1)] = sql
    return queries


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    con = sqlite3.connect(DB)
    try:
        for name, sql in read_queries().items():
            df = pd.read_sql_query(sql, con)
            path = os.path.join(OUT_DIR, "sql_%s.csv" % name)
            df.to_csv(path, index=False)
            print("%s: %d rows -> %s" % (name, len(df), path))
    finally:
        con.close()


if __name__ == "__main__":
    main()
