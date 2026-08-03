"""
Build a SQLite database from the Home Credit Default Risk CSVs.

Usage:
    py -3.13 build_db.py                    # loads application_train only
    py -3.13 build_db.py application_train bureau ...
    py -3.13 build_db.py --all              # loads every CSV in the folder

Creates home_credit.db next to this script.
"""

import os
import sys
import sqlite3
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "home_credit.db")

# Columns worth indexing per table (only created if the column exists).
INDEX_COLS = {
    "application_train": [
        "TARGET", "CODE_GENDER", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
        "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY", "REGION_RATING_CLIENT",
    ],
}


def sqlite_type(series: pd.Series) -> str:
    """Map a pandas column to a SQLite storage class."""
    if series.dtype == object or isinstance(series.dtype, pd.StringDtype):
        return "TEXT"
    if pd.api.types.is_bool_dtype(series):
        return "INTEGER"
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    # Float column: still INTEGER if every present value is whole and none are null.
    if not series.isna().any():
        vals = series.to_numpy(dtype="float64", na_value=np.nan)
        if np.all(np.equal(np.mod(vals, 1), 0)):
            return "INTEGER"
    return "REAL"


def load_table(conn: sqlite3.Connection, csv_path: str, table: str) -> int:
    print(f"  reading {os.path.basename(csv_path)} ...", flush=True)
    df = pd.read_csv(csv_path, low_memory=False)

    types = {c: sqlite_type(df[c]) for c in df.columns}
    cols_ddl = ",\n    ".join(f'"{c}" {t}' for c, t in types.items())
    pk = "\n" if "SK_ID_CURR" not in df.columns else ',\n    PRIMARY KEY ("SK_ID_CURR")\n'
    if table not in ("application_train", "application_test"):
        pk = "\n"  # only the application tables have SK_ID_CURR as a true PK

    conn.execute(f'DROP TABLE IF EXISTS "{table}"')
    conn.execute(f'CREATE TABLE "{table}" (\n    {cols_ddl}{pk})')

    # Cast whole-number float columns down to nullable Int64 so they store as INTEGER.
    for c, t in types.items():
        if t == "INTEGER" and pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("Int64")

    df = df.astype(object).where(pd.notna(df), None)
    placeholders = ",".join("?" * len(df.columns))
    quoted = ",".join(f'"{c}"' for c in df.columns)
    conn.executemany(
        f'INSERT INTO "{table}" ({quoted}) VALUES ({placeholders})',
        df.itertuples(index=False, name=None),
    )
    conn.commit()

    for col in INDEX_COLS.get(table, []):
        if col in df.columns:
            conn.execute(
                f'CREATE INDEX IF NOT EXISTS "idx_{table}_{col}" ON "{table}" ("{col}")'
            )
    conn.commit()
    return len(df)


def create_views(conn: sqlite3.Connection) -> None:
    """Convenience view with human-readable derived fields."""
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "application_train" not in tables:
        return
    conn.execute("DROP VIEW IF EXISTS v_application")
    conn.execute("""
        CREATE VIEW v_application AS
        SELECT
            a.*,
            ROUND(-DAYS_BIRTH / 365.25, 1)                        AS AGE_YEARS,
            CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL
                 ELSE ROUND(-DAYS_EMPLOYED / 365.25, 1) END       AS YEARS_EMPLOYED,
            CASE WHEN DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END    AS EMPLOYED_ANOMALY,
            ROUND(-DAYS_REGISTRATION / 365.25, 1)                 AS YEARS_REGISTERED,
            CASE WHEN AMT_INCOME_TOTAL > 0
                 THEN ROUND(AMT_CREDIT  * 1.0 / AMT_INCOME_TOTAL, 3) END AS CREDIT_INCOME_RATIO,
            CASE WHEN AMT_INCOME_TOTAL > 0
                 THEN ROUND(AMT_ANNUITY * 1.0 / AMT_INCOME_TOTAL, 3) END AS ANNUITY_INCOME_RATIO,
            CASE WHEN AMT_ANNUITY > 0
                 THEN ROUND(AMT_CREDIT  * 1.0 / AMT_ANNUITY, 1) END      AS CREDIT_TERM_MONTHS,
            CASE WHEN CNT_FAM_MEMBERS > 0
                 THEN ROUND(AMT_INCOME_TOTAL / CNT_FAM_MEMBERS, 0) END   AS INCOME_PER_PERSON
        FROM application_train a
    """)
    conn.commit()
    print("  created view: v_application")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if "--all" in sys.argv:
        tables = sorted(
            f[:-4] for f in os.listdir(HERE)
            if f.endswith(".csv") and f != "HomeCredit_columns_description.csv"
        )
    else:
        tables = args or ["application_train"]

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")

    for t in tables:
        csv_path = os.path.join(HERE, f"{t}.csv")
        if not os.path.exists(csv_path):
            print(f"  !! missing {csv_path}, skipping")
            continue
        n = load_table(conn, csv_path, t)
        print(f"  loaded {t}: {n:,} rows")

    create_views(conn)
    conn.execute("ANALYZE")
    conn.commit()
    conn.close()
    size_mb = os.path.getsize(DB_PATH) / 1024 / 1024
    print(f"\nDone -> {DB_PATH}  ({size_mb:,.1f} MB)")


if __name__ == "__main__":
    main()
