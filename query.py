"""
Read-only SQL connection tool for home_credit.db.

Usage:
    py -3.13 query.py "SELECT COUNT(*) FROM application_train"
    py -3.13 query.py -f myquery.sql
    echo "SELECT 1" | py -3.13 query.py
    py -3.13 query.py --schema                 # column list + types
    py -3.13 query.py --tables                 # tables/views + row counts

Options:
    --csv        output as CSV instead of an aligned table
    --maxcol N   truncate cell display at N chars (default 40)

The connection opens in read-only mode, so a query can never modify the data.
"""

import os
import sys
import csv
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "home_credit.db")


def connect() -> sqlite3.Connection:
    if not os.path.exists(DB_PATH):
        sys.exit(f"Database not found: {DB_PATH}\nRun:  py -3.13 build_db.py")
    uri = "file:" + DB_PATH.replace("\\", "/") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.create_function("SQRT", 1, lambda x: None if x is None else x ** 0.5)
    return conn


def fmt(v, maxcol: int) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        s = f"{v:,.4f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else f"{v:g}"
    elif isinstance(v, int):
        s = f"{v:,}"
    else:
        s = str(v)
    return s if len(s) <= maxcol else s[: maxcol - 1] + "…"


def print_table(cols, rows, maxcol: int) -> None:
    if not rows:
        print("(no rows)")
        return
    cells = [[fmt(v, maxcol) for v in r] for r in rows]
    widths = [
        max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)
    ]
    line = "-+-".join("-" * w for w in widths)
    print(" | ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print(line)
    for row in cells:
        print(" | ".join(c.ljust(w) for c, w in zip(row, widths)))
    print(f"\n({len(rows)} row{'s' if len(rows) != 1 else ''})")


def show_tables(conn) -> None:
    q = ("SELECT type, name FROM sqlite_master "
         "WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY type, name")
    for kind, name in conn.execute(q).fetchall():
        n = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        ncols = len(conn.execute(f'PRAGMA table_info("{name}")').fetchall())
        print(f"{kind:5s}  {name:22s}  {n:>9,} rows  {ncols:>3} cols")


def show_schema(conn, table: str = "application_train") -> None:
    print(f"-- {table}")
    for cid, name, ctype, *_ in conn.execute(f'PRAGMA table_info("{table}")'):
        print(f"{cid:4d}  {name:32s} {ctype}")


def main() -> None:
    argv = sys.argv[1:]
    as_csv = "--csv" in argv
    maxcol = 40
    if "--maxcol" in argv:
        maxcol = int(argv[argv.index("--maxcol") + 1])
    argv = [a for a in argv if a not in ("--csv",)]

    conn = connect()

    if "--tables" in argv:
        show_tables(conn)
        return
    if "--schema" in argv:
        i = argv.index("--schema")
        table = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("-") \
            else "application_train"
        show_schema(conn, table)
        return

    if "-f" in argv:
        with open(argv[argv.index("-f") + 1], encoding="utf-8") as fh:
            sql = fh.read()
    else:
        positional = [a for a in argv if not a.startswith("-") and a != str(maxcol)]
        sql = positional[0] if positional else sys.stdin.read()

    sql = sql.strip().rstrip(";")
    if not sql:
        sys.exit("No SQL provided.")

    try:
        cur = conn.execute(sql)
    except sqlite3.Error as e:
        sys.exit(f"SQL error: {e}")

    cols = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchall()

    if as_csv:
        w = csv.writer(sys.stdout, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)
    else:
        print_table(cols, rows, maxcol)


if __name__ == "__main__":
    main()
