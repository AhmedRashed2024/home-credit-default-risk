"""
MCP server for the Home Credit Default Risk project.

Exposes the database, the column dictionary and the applicant profile over the
Model Context Protocol, so any MCP client -- Claude Desktop, Claude Code, an SDK
agent -- can query 307,511 loan applications without ever seeing the CSVs.

    py -3.13 mcp_server.py                 # stdio; this is what a client launches
    py -3.13 -m mcp dev mcp_server.py      # Inspector, for poking at it by hand

Every guard is imported, never reimplemented: nl2sql.py owns the read-only
connection, clean_sql() and the schema card; agent.py owns the dictionary search
and the AST calculator; customer.py owns the population percentiles.

The client is itself a language model, so the primary path is run_sql plus the
schema resource -- it writes its own SQL. ask_database (a second model
translating English) is registered only when GROQ_API_KEY is set, and everything
else works with no key at all.
"""

import os
import re
import sys
import logging
import sqlite3
import functools
import contextlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl2sql    # noqa: E402  (path must be set first)
import agent     # noqa: E402
import customer  # noqa: E402

from mcp.server import MCPServer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_MD = os.path.join(HERE, "tool_calling_prompt.md")
DOCS_CSV = os.path.join(HERE, "HomeCredit_columns_description.csv")

MAX_ROWS_CAP = 200     # a 307k-row answer is a context wipe, not a result
MAX_COLS = 25          # SELECT * on application_train is 122 columns of noise
MAX_CELL = 60

# stderr, always. stdout belongs to the JSON-RPC wire.
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("home-credit-mcp")

nl2sql.load_env()

server = MCPServer(
    name="home-credit",
    title="Home Credit Default Risk",
    version="1.0.0",
    instructions=(
        "Read-only access to the Kaggle Home Credit Default Risk dataset: 307,511 "
        "loan applications in SQLite, plus the 220-field column dictionary.\n\n"
        "Write your own SQL and run it with run_sql -- read describe_schema or the "
        "homecredit://schema resource first. TARGET is the default flag (1 = payment "
        "difficulties). Read homecredit://traps before interpreting any result: "
        "DAYS_* columns are negative day offsets, DAYS_EMPLOYED = 365243 is a "
        "sentinel, and the data holds no interest rate, loan term, payment history "
        "or names."
    ),
)


# ------------------------------------------------------------------ plumbing
_conn = None


def get_conn() -> sqlite3.Connection:
    """One read-only connection, reused. check_same_thread=False: the SDK runs
    sync tools on a worker thread, which is not the one that opened this."""
    global _conn
    if _conn is None:
        if not os.path.exists(nl2sql.DB_PATH):
            raise FileNotFoundError(
                "Database not found. Build it first:  py -3.13 build_db.py")
        uri = "file:" + nl2sql.DB_PATH.replace("\\", "/") + "?mode=ro"
        _conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
    return _conn


_KEY_RE = re.compile(r"gsk_[A-Za-z0-9]+")


def scrub(text: str) -> str:
    """Strip anything a tool result has no business carrying: absolute paths and
    API keys. Both leak through library error messages, not through our own."""
    for form in (HERE, HERE.replace("\\", "/")):
        text = text.replace(form, ".")
    return _KEY_RE.sub("gsk_***", text)


def tool_guard(fn):
    """Turn every failure into a readable tool result.

    Two hazards, both from reusing the CLI modules:
      * their guards signal refusal with sys.exit(), which raises SystemExit --
        uncaught, that kills the server rather than the call;
      * a stray print() would land on the wire. The 2.x stdio transport already
        diverts fd 1 to stderr while serving, but the redirect keeps this correct
        under an older SDK too.

    functools.wraps is load-bearing, not cosmetic: it sets __wrapped__, which is
    what makes inspect.signature see the real parameters. Without it the SDK
    publishes every tool as taking (*args, **kwargs).
    """
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return scrub(fn(*a, **kw))
        except SystemExit as e:
            return scrub(f"REFUSED: {e}")
        except FileNotFoundError as e:
            return scrub(str(e))
        except sqlite3.Error as e:
            return scrub(f"SQL ERROR: {e}")
        except Exception as e:                       # never surface a traceback
            log.exception("tool %s failed", fn.__name__)
            return scrub(f"ERROR: {type(e).__name__}: {e}")
    return wrapped


def table_text(cols, rows, max_rows: int) -> str:
    """Pipe-separated, cells truncated, both caps stated rather than silent."""
    note = ""
    if len(cols) > MAX_COLS:
        note = (f"\n[{len(cols)} columns returned, showing the first {MAX_COLS}. "
                f"Name the columns you want instead of SELECT *.]")
        cols = cols[:MAX_COLS]
        rows = [r[:MAX_COLS] for r in rows]

    def cell(v):
        s = nl2sql.fmt(v)
        return s if len(s) <= MAX_CELL else s[:MAX_CELL - 1] + "…"

    out = [" | ".join(cols)]
    for r in rows[:max_rows]:
        out.append(" | ".join(cell(v) for v in r))
    if len(rows) > max_rows:
        out.append(f"... {len(rows) - max_rows:,} more rows (max_rows = {max_rows})")
    return "\n".join(out) + note


def columns_of(table: str) -> list[str]:
    return [r[1] for r in get_conn().execute(f'PRAGMA table_info("{table}")')]


def objects() -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in get_conn().execute(
        "SELECT type, name FROM sqlite_master WHERE type IN ('table','view') "
        "AND name NOT LIKE 'sqlite_%' ORDER BY type, name")]


# ---------------------------------------------------------------- tools: SQL
@server.tool()
@tool_guard
def run_sql(sql: str, max_rows: int = 40) -> str:
    """Run one read-only SELECT against the Home Credit database and return the rows.

    SELECT or WITH...SELECT only; anything else is refused. Read describe_schema
    first. Prefer the v_application view -- it adds AGE_YEARS, YEARS_EMPLOYED and
    the ratio columns, so you never hand-convert a DAYS_* offset. Name the columns
    you want; SELECT * on application_train is 122 columns wide.
    """
    max_rows = max(1, min(int(max_rows), MAX_ROWS_CAP))
    clean = nl2sql.clean_sql(sql)          # fails closed on writes and on ';'
    cur = get_conn().execute(clean)
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = [tuple(r) for r in cur.fetchall()]
    if not rows:
        return f"No rows.\nSQL executed:\n{clean}"
    return (f"SQL executed:\n{clean}\n\n{table_text(cols, rows, max_rows)}\n\n"
            f"({len(rows):,} row{'s' if len(rows) != 1 else ''} matched)")


@server.tool()
@tool_guard
def describe_schema(table: str = "application_train") -> str:
    """Columns, types and the distinct values of the categorical columns.

    For application_train this also lists the derived columns that v_application
    adds. Call it before writing SQL -- guessing a column name returns a plausible
    wrong answer, not an error.
    """
    names = [n for _, n in objects()]
    if table not in names:
        return (f"No table or view named {table!r}. This database holds: "
                + ", ".join(f"{n} ({k})" for k, n in objects()))

    if table == "application_train":
        return nl2sql.build_schema_card(get_conn())     # cached to .schema_cache.json

    n = get_conn().execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    lines = [f"{table} ({n:,} rows)", "COLUMNS:"]
    for _, name, ctype, *_ in get_conn().execute(f'PRAGMA table_info("{table}")'):
        lines.append(f"  {name} {ctype}")
    if table == "v_application":
        lines.append(nl2sql.DERIVED_NOTE)
    return "\n".join(lines)


@server.tool()
@tool_guard
def default_rate_by(column: str, min_group_size: int = 500) -> str:
    """Default rate and applicant count broken down by one column, largest first.

    The most-asked question, precomputed with the small-sample guard already
    applied. Groups below min_group_size are hidden and counted, so a 40%-default
    group of nine people never reads as a finding.
    """
    valid = columns_of("v_application")
    if column not in valid:
        near = [c for c in valid if column.lower() in c.lower()][:8]
        return (f"No column named {column!r}. "
                + (f"Did you mean: {', '.join(near)}? " if near else "")
                + "Call describe_schema for the full list.")

    floor = max(0, int(min_group_size))
    cur = get_conn().execute(
        f'SELECT "{column}" AS category, COUNT(*) AS applicants, '
        f'ROUND(100.0*AVG(TARGET), 2) AS default_rate_pct '
        f'FROM v_application GROUP BY 1 HAVING COUNT(*) >= ? '
        f'ORDER BY default_rate_pct DESC', (floor,))
    rows = [tuple(r) for r in cur.fetchall()]
    if not rows:
        return f"No groups of {column!r} reach {floor:,} applicants."

    overall = get_conn().execute(
        "SELECT ROUND(100.0*AVG(TARGET), 2) FROM application_train").fetchone()[0]
    shown = sum(r[1] for r in rows)
    total = get_conn().execute("SELECT COUNT(*) FROM application_train").fetchone()[0]
    rows = [(("(not recorded)" if c is None else c), n, p) for c, n, p in rows]

    return (f"Default rate by {column}, groups of {floor:,}+ applicants:\n\n"
            + table_text(["category", "applicants", "default_rate_pct"], rows, MAX_ROWS_CAP)
            + f"\n\nOverall rate {overall}% across {total:,} applications. "
              f"{total - shown:,} applicants sit in groups too small to show.")


# --------------------------------------------------------- tools: dictionary
@server.tool()
@tool_guard
def lookup_column(query: str) -> str:
    """Definition of a Home Credit column (EXT_SOURCE_1, DAYS_EMPLOYED, AMT_ANNUITY...).

    Searches the 220-entry Kaggle data dictionary and nothing else. It holds no
    information about people, companies or any general subject.
    """
    return agent.search_documents(query)


@server.tool()
@tool_guard
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression on values you already have.

    Literal numbers only, e.g. "(482300 - 415900) / 415900 * 100". Never for
    aggregation the database can do itself.
    """
    return agent.calculator(expression)


# ----------------------------------------------------------- tools: applicant
def _profile(sk_id: int, compare: bool) -> str:
    conn = get_conn()
    r = conn.execute("SELECT * FROM v_application WHERE SK_ID_CURR = ?",
                     (sk_id,)).fetchone()
    if r is None:
        lo, hi = conn.execute(
            "SELECT MIN(SK_ID_CURR), MAX(SK_ID_CURR) FROM application_train").fetchone()
        return (f"No applicant with SK_ID_CURR = {sk_id}. Training IDs run "
                f"{lo:,}-{hi:,} and are not contiguous.")

    money, num, yn = customer.money, customer.num, customer.yn
    out = [f"APPLICANT {sk_id} — {'DEFAULTED' if r['TARGET'] == 1 else 'REPAID'} "
           f"(TARGET = {r['TARGET']})"]

    def sect(title, pairs):
        out.append(f"\n{title}")
        for k, v in pairs:
            out.append(f"  {k:<24} {v}")

    sect("Person", [
        ("Gender", r["CODE_GENDER"]),
        ("Age", f"{num(r['AGE_YEARS'], 1)} years"),
        ("Family status", r["NAME_FAMILY_STATUS"]),
        ("Children", r["CNT_CHILDREN"]),
        ("Family size", num(r["CNT_FAM_MEMBERS"], 0)),
        ("Education", r["NAME_EDUCATION_TYPE"]),
        ("Housing", r["NAME_HOUSING_TYPE"]),
    ])

    employed = ("n/a — DAYS_EMPLOYED holds the 365243 sentinel (pensioner or "
                "unemployed, not an employment length)"
                if r["EMPLOYED_ANOMALY"] else f"{num(r['YEARS_EMPLOYED'], 1)} years")
    sect("Work", [
        ("Income type", r["NAME_INCOME_TYPE"]),
        ("Occupation", r["OCCUPATION_TYPE"] or "not recorded"),
        ("Organization", r["ORGANIZATION_TYPE"]),
        ("Employed", employed),
    ])

    sect("Loan", [
        ("Contract", r["NAME_CONTRACT_TYPE"]),
        ("Annual income", money(r["AMT_INCOME_TOTAL"])),
        ("Credit amount", money(r["AMT_CREDIT"])),
        ("Annuity", money(r["AMT_ANNUITY"])),
        ("Goods price", money(r["AMT_GOODS_PRICE"])),
        ("Credit / income", "—" if r["CREDIT_INCOME_RATIO"] is None
         else f"{num(r['CREDIT_INCOME_RATIO'], 2)}× annual income"),
        ("Annuity / income", num(r["ANNUITY_INCOME_RATIO"], 3)),
        ("Income per person", money(r["INCOME_PER_PERSON"])),
    ])

    ext = []
    for i in (1, 2, 3):
        v = r[f"EXT_SOURCE_{i}"]
        ext.append((f"EXT_SOURCE_{i}", "missing" if v is None else
                    f"{num(v, 4)}  ({'low' if v < 0.45 else 'high' if v > 0.55 else 'mid'})"))
    sect("External scores  [population means: defaulted 0.39-0.41, repaid 0.51-0.52]", ext)

    sect("Risk signals", [
        ("Owns car", yn(r["FLAG_OWN_CAR"])),
        ("Owns realty", yn(r["FLAG_OWN_REALTY"])),
        ("Region rating", f"{r['REGION_RATING_CLIENT']} (1 best, 3 worst)"),
        ("Social circle defaults", f"{num(r['DEF_30_CNT_SOCIAL_CIRCLE'], 0)} of "
                                   f"{num(r['OBS_30_CNT_SOCIAL_CIRCLE'], 0)} observed"),
        ("Bureau enquiries (yr)", num(r["AMT_REQ_CREDIT_BUREAU_YEAR"], 0)),
        ("Documents supplied", sum(1 for k in r.keys()
                                   if k.startswith("FLAG_DOCUMENT_") and r[k] == 1)),
    ])

    if compare:
        out.append("\nAgainst the population")
        for col, lab in customer.RANKED:
            v = r[col]
            if v is None:
                out.append(f"  {lab:<24} missing")
                continue
            p = customer.percentile(conn, col, v)
            # Spelled out both ways on purpose: given "5.1% of applicants below",
            # a model reliably reports it as "lower than 5.1% of applicants".
            out.append(f"  {lab:<24} {num(v, 2):>14}   percentile {p} "
                       f"— {round(100 - p, 1)}% of applicants rank higher")

    return "\n".join(out)


@server.tool()
@tool_guard
def applicant_profile(sk_id: int, compare: bool = False) -> str:
    """One applicant's record, grouped and readable, with the known outcome.

    SELECT * returns 130 unreadable columns; this returns the fields that matter,
    with DAYS_* offsets converted and the employment sentinel flagged. Set
    compare=True to place each key figure against the full population.
    """
    return _profile(int(sk_id), bool(compare))


# ------------------------------------------------- tool: NL->SQL (key-gated)
@tool_guard
def ask_database(question: str) -> str:
    """Ask the loan database a question in plain English; a model writes the SQL.

    A fallback for clients that cannot write SQL themselves. Prefer describe_schema
    plus run_sql -- one fewer model between the question and the rows.
    """
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return ("Not configured: GROQ_API_KEY is unset, so English-to-SQL is "
                "unavailable. Use describe_schema and run_sql instead.")

    # This tool runs a second model inside the server. Left on its own default it
    # would quietly use a different one from the client's -- and on Groq's free
    # tier each model meters its own daily budget, so "I picked llama" would still
    # spend the gpt-oss quota. The client sets this when it launches us.
    model = os.environ.get("HOMECREDIT_NL2SQL_MODEL") or nl2sql.DEFAULT_MODEL

    card = nl2sql.build_schema_card(get_conn())
    raw = nl2sql.groq_chat(
        [{"role": "system", "content": nl2sql.SYSTEM_PROMPT + "\n\nSCHEMA:\n" + card},
         {"role": "user", "content": question}],
        model, key)

    refusal = nl2sql.CANNOT_ANSWER.match(raw)
    if refusal:
        return f"CANNOT ANSWER from this data: {refusal.group(1).strip()}"

    clean = nl2sql.clean_sql(raw)
    cur = get_conn().execute(clean)
    cols = [d[0] for d in cur.description]
    rows = [tuple(r) for r in cur.fetchall()]
    if not rows:
        return f"No rows.\nSQL executed:\n{clean}"
    return f"SQL executed:\n{clean}\n\n{table_text(cols, rows, 40)}"


# An unusable tool in the list only dilutes routing, so register it only when the
# key is actually there. The tool still answers cleanly if the key vanishes later.
if os.environ.get("GROQ_API_KEY"):
    server.add_tool(ask_database)
    log.info("ask_database registered (GROQ_API_KEY present)")
else:
    log.info("ask_database not registered: GROQ_API_KEY unset. "
             "Every other tool works without it.")


# ------------------------------------------------------------------ resources
@server.resource("homecredit://schema", mime_type="text/plain",
                 description="Columns, types and categorical values of application_train.")
def res_schema() -> str:
    return nl2sql.build_schema_card(get_conn())


@server.resource("homecredit://schema/derived", mime_type="text/plain",
                 description="The derived columns v_application adds, and the SQL that defines them.")
def res_derived() -> str:
    ddl = get_conn().execute(
        "SELECT sql FROM sqlite_master WHERE name = 'v_application'").fetchone()
    # Read the definition off the database rather than restating it here, so the
    # formulas cannot drift from what actually runs.
    return nl2sql.DERIVED_NOTE + "\n\nView definition:\n" + (ddl[0] if ddl else "(missing)")


@server.resource("homecredit://dictionary", mime_type="text/plain",
                 description="All 220 Kaggle column definitions, table by table.")
def res_dictionary() -> str:
    lines = []
    for d in agent._load_docs():      # latin-1 decoding already handled there
        special = f"  [{d['Special']}]" if d.get("Special") else ""
        lines.append(f"{d['Table']}.{d['Row']}: {d['Description']}{special}")
    return "\n".join(lines)


@server.resource("homecredit://traps", mime_type="text/plain",
                 description="Dataset traps: sentinels, negative day offsets, and what this data cannot answer.")
def res_traps() -> str:
    """Part 3 of tool_calling_prompt.md, read at runtime.

    That file stays the single source of truth for these rules -- copying the text
    here is how the two drift apart.
    """
    md = open(PROMPT_MD, encoding="utf-8").read()
    part3 = md.split("## Part 3", 1)
    blocks = re.findall(r"```text\n(.*?)```", part3[-1], re.DOTALL)
    if not blocks:
        return "tool_calling_prompt.md has no Part 3 text block."
    return blocks[0].strip()


# -------------------------------------------------------------------- prompt
@server.prompt(title="Risk brief for one applicant")
def risk_brief(sk_id: int) -> str:
    """Profile one applicant, place them against the population, name the drivers."""
    return (
        f"Write a credit-risk brief on applicant {sk_id}.\n\n"
        f"1. Call applicant_profile({sk_id}, compare=True).\n"
        f"2. Read the homecredit://traps resource before interpreting anything.\n"
        f"3. Use run_sql to compare them against the default rate of their own "
        f"education, occupation and age band -- one query, not three, and include "
        f"COUNT(*) beside every rate.\n"
        f"4. Look up any column you cite with lookup_column rather than assuming "
        f"what it measures.\n\n"
        f"Lead with the outcome the data records and the two or three figures that "
        f"most separate this applicant from the population. State plainly that "
        f"TARGET is a recorded outcome, not a prediction. Close with what this "
        f"dataset cannot tell you about them: no interest rate, no loan term, no "
        f"payment history, no credit score."
    )


if __name__ == "__main__":
    if not os.path.exists(nl2sql.DB_PATH):
        log.error("home_credit.db not found. Build it first:  py -3.13 build_db.py")
    server.run()
