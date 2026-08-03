"""
Single-customer profile viewer for home_credit.db.

A SELECT * on one applicant returns 130 columns in one unreadable line. This
prints the same record vertically, grouped, with the DAYS_* columns converted
and each key figure placed against the population.

Usage:
    py -3.13 customer.py 100002              # readable profile
    py -3.13 customer.py 100002 --compare    # add population percentiles
    py -3.13 customer.py 100002 --all        # every non-null column
    py -3.13 customer.py --find "income > 500000 AND TARGET = 1"
    py -3.13 customer.py --random 5          # 5 random IDs to explore
"""

import os
import sys
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "home_credit.db")

# Fields worth a percentile against the full population.
RANKED = [
    ("AMT_INCOME_TOTAL", "Annual income"),
    ("AMT_CREDIT", "Loan amount"),
    ("AMT_ANNUITY", "Annuity"),
    ("AGE_YEARS", "Age"),
    ("YEARS_EMPLOYED", "Years employed"),
    ("CREDIT_INCOME_RATIO", "Credit / income"),
    ("EXT_SOURCE_1", "External score 1"),
    ("EXT_SOURCE_2", "External score 2"),
    ("EXT_SOURCE_3", "External score 3"),
]

C = {
    "dim": "\033[90m", "red": "\033[31m", "grn": "\033[32m",
    "yel": "\033[33m", "cyn": "\033[36m", "bold": "\033[1m", "off": "\033[0m",
}


def connect():
    if not os.path.exists(DB_PATH):
        sys.exit(f"Database not found: {DB_PATH}\nRun:  py -3.13 build_db.py")
    uri = "file:" + DB_PATH.replace("\\", "/") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def money(v):
    return "—" if v is None else f"{v:,.0f}"


def num(v, dp=2):
    return "—" if v is None else f"{v:,.{dp}f}"


def yn(v):
    return {"Y": "yes", "N": "no", 1: "yes", 0: "no"}.get(v, "—" if v is None else str(v))


def row(k, v, note=""):
    note = f"  {C['dim']}{note}{C['off']}" if note else ""
    print(f"  {k:<24} {v}{note}")


def head(t):
    print(f"\n{C['bold']}{t}{C['off']}")
    print(f"  {C['dim']}{'-' * (len(t) + 2)}{C['off']}")


def percentile(conn, col, val):
    """Share of the population strictly below this value, as a percentage."""
    if val is None:
        return None
    q = (f'SELECT SUM(CASE WHEN "{col}" < ? THEN 1 ELSE 0 END) * 100.0 '
         f'/ COUNT("{col}") FROM v_application WHERE "{col}" IS NOT NULL')
    r = conn.execute(q, (val,)).fetchone()[0]
    return None if r is None else round(r, 1)


def profile(conn, sk_id, compare=False, show_all=False):
    r = conn.execute("SELECT * FROM v_application WHERE SK_ID_CURR = ?", (sk_id,)).fetchone()
    if r is None:
        sys.exit(f"No applicant with SK_ID_CURR = {sk_id}. "
                 f"Try:  py -3.13 customer.py --random 5")

    defaulted = r["TARGET"] == 1
    tag = (f"{C['red']}DEFAULTED{C['off']}" if defaulted
           else f"{C['grn']}REPAID{C['off']}")

    print(f"\n{C['bold']}APPLICANT {sk_id}{C['off']}   {tag}"
          f"   {C['dim']}TARGET = {r['TARGET']}{C['off']}")

    head("Person")
    row("Gender", r["CODE_GENDER"])
    row("Age", f"{num(r['AGE_YEARS'], 1)} years", f"DAYS_BIRTH = {r['DAYS_BIRTH']:,}")
    row("Family status", r["NAME_FAMILY_STATUS"])
    row("Children", r["CNT_CHILDREN"])
    row("Family size", num(r["CNT_FAM_MEMBERS"], 0))
    row("Education", r["NAME_EDUCATION_TYPE"])
    row("Housing", r["NAME_HOUSING_TYPE"])
    row("Accompanied by", r["NAME_TYPE_SUITE"] or "—")

    head("Work")
    row("Income type", r["NAME_INCOME_TYPE"])
    row("Occupation", r["OCCUPATION_TYPE"] or f"{C['dim']}not recorded{C['off']}")
    row("Organization", r["ORGANIZATION_TYPE"])
    if r["EMPLOYED_ANOMALY"]:
        row("Employed", f"{C['yel']}n/a — sentinel 365243{C['off']}",
            "pensioner / unemployed placeholder")
    else:
        row("Employed", f"{num(r['YEARS_EMPLOYED'], 1)} years",
            f"DAYS_EMPLOYED = {r['DAYS_EMPLOYED']:,}")

    head("Loan")
    row("Contract", r["NAME_CONTRACT_TYPE"])
    row("Annual income", money(r["AMT_INCOME_TOTAL"]))
    row("Credit amount", money(r["AMT_CREDIT"]))
    row("Annuity", money(r["AMT_ANNUITY"]))
    row("Goods price", money(r["AMT_GOODS_PRICE"]))
    row("Credit / income", num(r["CREDIT_INCOME_RATIO"], 2), "× annual income")
    row("Annuity / income", num(r["ANNUITY_INCOME_RATIO"], 3), "share of income")
    row("Implied term", f"{num(r['CREDIT_TERM_MONTHS'], 1)} months",
        "AMT_CREDIT / AMT_ANNUITY")
    row("Income per person", money(r["INCOME_PER_PERSON"]))

    head("External scores")
    print(f"  {C['dim']}Population means: defaulted 0.39-0.41, repaid 0.51-0.52{C['off']}")
    for i in (1, 2, 3):
        v = r[f"EXT_SOURCE_{i}"]
        if v is None:
            row(f"EXT_SOURCE_{i}", f"{C['dim']}missing{C['off']}")
        else:
            flag = f"{C['red']}low{C['off']}" if v < 0.45 else (
                f"{C['grn']}high{C['off']}" if v > 0.55 else "mid")
            row(f"EXT_SOURCE_{i}", num(v, 4), flag)

    head("Assets")
    row("Owns car", yn(r["FLAG_OWN_CAR"]),
        f"age {num(r['OWN_CAR_AGE'], 0)} yrs" if r["OWN_CAR_AGE"] is not None else "")
    row("Owns realty", yn(r["FLAG_OWN_REALTY"]))

    head("Region & contact")
    row("Region rating", f"{r['REGION_RATING_CLIENT']}  (1 best, 3 worst)")
    row("Lives ≠ works city", yn(r["REG_CITY_NOT_WORK_CITY"]))
    row("Has work phone", yn(r["FLAG_WORK_PHONE"]))
    row("Has email", yn(r["FLAG_EMAIL"]))
    if r["DAYS_LAST_PHONE_CHANGE"] is not None:
        row("Phone changed", f"{-r['DAYS_LAST_PHONE_CHANGE'] / 365.25:,.1f} years ago")

    head("Risk signals")
    row("Social circle defaults", f"{num(r['DEF_30_CNT_SOCIAL_CIRCLE'], 0)} of "
                                  f"{num(r['OBS_30_CNT_SOCIAL_CIRCLE'], 0)} observed",
        "30-day window")
    row("Bureau enquiries (yr)", num(r["AMT_REQ_CREDIT_BUREAU_YEAR"], 0))
    docs = sum(1 for k in r.keys() if k.startswith("FLAG_DOCUMENT_") and r[k] == 1)
    row("Documents supplied", docs)

    if compare:
        head("Against the population")
        print(f"  {C['dim']}percentile = share of applicants below this value{C['off']}")
        for col, lab in RANKED:
            v = r[col]
            if v is None:
                row(lab, f"{C['dim']}missing{C['off']}")
                continue
            p = percentile(conn, col, v)
            bar = "█" * int((p or 0) / 5) + "░" * (20 - int((p or 0) / 5))
            row(lab, f"{num(v, 2):>12}  {C['cyn']}{bar}{C['off']} {p}%")

    if show_all:
        head("All non-null columns")
        for k in r.keys():
            if r[k] is not None:
                print(f"  {k:<32} {r[k]}")
    print()


def find(conn, where, limit=20):
    sql = ("SELECT SK_ID_CURR, TARGET, CODE_GENDER, AGE_YEARS, AMT_INCOME_TOTAL, "
           "AMT_CREDIT, OCCUPATION_TYPE FROM v_application WHERE " + where +
           f" LIMIT {limit}")
    print(f"\n{C['cyn']}{sql}{C['off']}\n")
    try:
        rows = conn.execute(sql).fetchall()
    except sqlite3.Error as e:
        sys.exit(f"SQL error: {e}")
    if not rows:
        print("(no matches)\n")
        return
    print(f"  {'ID':<9}{'OUT':<5}{'SEX':<5}{'AGE':<7}{'INCOME':<12}{'CREDIT':<13}OCCUPATION")
    print(f"  {C['dim']}{'-' * 74}{C['off']}")
    for r in rows:
        out = f"{C['red']}def{C['off']}" if r["TARGET"] else f"{C['grn']}ok {C['off']}"
        print(f"  {r['SK_ID_CURR']:<9}{out}  {r['CODE_GENDER']:<5}"
              f"{num(r['AGE_YEARS'], 1):<7}{money(r['AMT_INCOME_TOTAL']):<12}"
              f"{money(r['AMT_CREDIT']):<13}{r['OCCUPATION_TYPE'] or '—'}")
    print(f"\n  ({len(rows)} shown)\n")


def main():
    argv = sys.argv[1:]
    if not argv:
        sys.exit(__doc__)

    conn = connect()

    if "--random" in argv:
        i = argv.index("--random")
        n = int(argv[i + 1]) if i + 1 < len(argv) and argv[i + 1].isdigit() else 5
        rows = conn.execute(
            "SELECT SK_ID_CURR, TARGET FROM application_train "
            "ORDER BY SK_ID_CURR * 2654435761 % 1000003 LIMIT ?", (n,)).fetchall()
        print()
        for r in rows:
            mark = f"{C['red']}defaulted{C['off']}" if r["TARGET"] else f"{C['grn']}repaid{C['off']}"
            print(f"  {r['SK_ID_CURR']}   {mark}")
        print()
        return

    if "--find" in argv:
        i = argv.index("--find")
        if i + 1 >= len(argv):
            sys.exit('Usage: --find "AMT_INCOME_TOTAL > 500000 AND TARGET = 1"')
        find(conn, argv[i + 1])
        return

    ids = [a for a in argv if a.isdigit()]
    if not ids:
        sys.exit("Give an SK_ID_CURR, e.g.  py -3.13 customer.py 100002")
    profile(conn, int(ids[0]), compare="--compare" in argv, show_all="--all" in argv)


if __name__ == "__main__":
    main()
