"""
Groq-powered natural-language -> SQL tool for home_credit.db.

The LLM only ever sees the SCHEMA (column names, types, and the distinct values of
categorical columns). Your actual row data stays on this machine and is executed
locally against a read-only SQLite connection -- unless you pass --explain, which
sends the (usually aggregated) result rows back to Groq for a written summary.

Setup:
    setx GROQ_API_KEY "gsk_..."          # or put it in a .env file next to this script

Usage:
    py -3.13 nl2sql.py "do people who own cars default less?"
    py -3.13 nl2sql.py --explain "which occupations are riskiest?"
    py -3.13 nl2sql.py                   # interactive REPL
    py -3.13 nl2sql.py --sql-only "..."  # print the SQL, don't run it
    py -3.13 nl2sql.py --model llama-3.3-70b-versatile "..."
"""

import os
import re
import ssl
import sys
import json
import time
import sqlite3
import http.client
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "home_credit.db")
CACHE_PATH = os.path.join(HERE, ".schema_cache.json")
ENV_PATH = os.path.join(HERE, ".env")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"

# Categorical columns whose distinct values are worth showing the model, so it
# writes 'Cash loans' instead of guessing 'cash_loan'.
# Only the columns people actually group by. Each one's distinct values cost
# tokens on every single query, and the free tier meters 8,000 per minute --
# the building-attribute columns (FONDKAPREMONT, WALLSMATERIAL, HOUSETYPE...)
# were never queried and are dropped.
CATEGORICAL = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

DERIVED_NOTE = """
The view `v_application` contains every application_train column PLUS these
pre-computed helpers -- prefer it so you never hand-convert DAYS_* columns:
  AGE_YEARS            -- -DAYS_BIRTH/365.25
  YEARS_EMPLOYED       -- -DAYS_EMPLOYED/365.25, NULL for the 365243 sentinel
  EMPLOYED_ANOMALY     -- 1 when DAYS_EMPLOYED = 365243 (pensioner/unemployed placeholder)
  YEARS_REGISTERED, CREDIT_INCOME_RATIO, ANNUITY_INCOME_RATIO,
  CREDIT_TERM_MONTHS, INCOME_PER_PERSON
"""

SYSTEM_PROMPT = """You are a SQLite expert working with the Kaggle Home Credit Default Risk dataset.

Translate the user's question into ONE valid SQLite SELECT query.

RULES:
- Output ONLY the SQL. No prose, no markdown fences, no trailing semicolon commentary.
- Read-only: SELECT or WITH...SELECT only. Never INSERT/UPDATE/DELETE/DROP/ATTACH/PRAGMA.
- TARGET is the default flag: 1 = payment difficulties, 0 = repaid.
  Express default rate as ROUND(100.0*AVG(TARGET), 2) and always alias it clearly.
- Always include COUNT(*) alongside any rate, so small-sample groups are visible.
- Add a HAVING COUNT(*) >= 100 guard when grouping by a high-cardinality column,
  unless the user explicitly asks to see rare groups.
- DAYS_* columns are negative day offsets. Use v_application's AGE_YEARS /
  YEARS_EMPLOYED instead of dividing by hand.
- DAYS_EMPLOYED = 365243 is a sentinel, not real data. Exclude or flag it when
  the question is about employment length.
- LIMIT results to 20 rows unless the question implies otherwise or it is an aggregate.
- Use clear snake_case column aliases in the output.

SINGLE-APPLICANT QUESTIONS:
When the question is about one specific applicant (an SK_ID_CURR is given, or the
question says "this customer"), the rules above about COUNT(*) and HAVING do not
apply -- a one-row answer is correct.
- NEVER write SELECT *. The table has 130 columns and the output is unreadable.
  Select only the columns the question actually asks about, up to roughly 12.
- If the question is open-ended ("tell me about applicant X"), select this set:
  SK_ID_CURR, TARGET, CODE_GENDER, AGE_YEARS, NAME_FAMILY_STATUS,
  NAME_EDUCATION_TYPE, OCCUPATION_TYPE, YEARS_EMPLOYED, AMT_INCOME_TOTAL,
  AMT_CREDIT, CREDIT_INCOME_RATIO, EXT_SOURCE_2
- To compare one applicant against the population, use a scalar subquery rather
  than a join, e.g. (SELECT AVG(AMT_CREDIT) FROM v_application) AS population_avg.

REFUSING IS BETTER THAN GUESSING:
If the question cannot be answered from the columns listed in the schema, do NOT
invent a proxy metric. Reply with exactly one line and nothing else:
    -- CANNOT ANSWER: <what is missing, and what column would be needed>

In particular this dataset has NO interest rate, NO loan term in months, NO payment
history, NO profit/revenue, NO default date, and NO repayment outcome beyond the
binary TARGET flag. Deriving "interest" from AMT_CREDIT and AMT_ANNUITY is circular
(AMT_CREDIT / AMT_ANNUITY is the only term proxy that exists, so multiplying it back
by AMT_ANNUITY just returns AMT_CREDIT). Refuse instead.
"""

CANNOT_ANSWER = re.compile(r"^\s*--\s*CANNOT ANSWER\s*:?\s*(.*)", re.IGNORECASE)


def load_env() -> None:
    """Read KEY=VALUE lines from a local .env without overwriting real env vars."""
    if not os.path.exists(ENV_PATH):
        return
    with open(ENV_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def connect() -> sqlite3.Connection:
    if not os.path.exists(DB_PATH):
        sys.exit(f"Database not found: {DB_PATH}\nRun:  py -3.13 build_db.py")
    uri = "file:" + DB_PATH.replace("\\", "/") + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def build_schema_card(conn: sqlite3.Connection) -> str:
    """Column list + distinct categorical values. Cached to disk after first run."""
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as fh:
            return json.load(fh)["card"]

    lines = ["TABLE application_train (307,511 rows, 122 columns)", "COLUMNS:"]
    for _, name, ctype, *_ in conn.execute('PRAGMA table_info("application_train")'):
        lines.append(f"  {name} {ctype}")

    lines.append("\nDISTINCT VALUES for categorical columns:")
    for col in CATEGORICAL:
        try:
            rows = conn.execute(
                f'SELECT "{col}", COUNT(*) c FROM application_train '
                f'GROUP BY 1 ORDER BY c DESC LIMIT 25'
            ).fetchall()
        except sqlite3.Error:
            continue
        # Values only -- the per-value counts were never used by the model and
        # roughly doubled the size of this block.
        vals = ", ".join("NULL" if v is None else repr(v) for v, _ in rows)
        lines.append(f"  {col}: {vals}")

    lines.append(DERIVED_NOTE)
    card = "\n".join(lines)
    with open(CACHE_PATH, "w", encoding="utf-8") as fh:
        json.dump({"card": card}, fh)
    return card


# Groq reserves max_completion_tokens against the per-minute token budget whether
# the model uses them or not. At 2048 each call booked ~2k of the free tier's 8k
# before writing a single word, so three calls exhausted the minute. Real answers
# here are a SQL query or a few sentences -- 900 is ample.
MAX_COMPLETION_TOKENS = 900

# Longest we will sit on a retry. Beyond this the wait is not a blip, and the
# caller is better off being told why.
MAX_RETRY_WAIT = 65


def rate_limit_message(body: str) -> str:
    """Pull Groq's own explanation out of a 429 body.

    Worth surfacing verbatim: it distinguishes the per-minute bucket (wait a
    moment) from the daily one (wait ten minutes, or switch model -- each model
    meters its own TPD), which "HTTP 429" does not.
    """
    try:
        msg = json.loads(body).get("error", {}).get("message", "")
    except (json.JSONDecodeError, AttributeError):
        msg = ""
    return "Groq rate limit. " + (msg or body[:300])


def groq_chat(messages: list, model: str, api_key: str, temperature: float = 0.0,
              attempts: int = 4, tools: list = None, raw_message: bool = False,
              max_tokens: int = MAX_COMPLETION_TOKENS):
    """POST to Groq, retrying transient failures with exponential backoff.

    Groq sits behind Cloudflare, which drops connections under concurrent load --
    surfacing as RemoteDisconnected or an SSL EOF rather than a clean HTTP error.
    Those are retried; auth and bad-request errors are not.

    Pass `tools` to enable tool calling, and `raw_message=True` to get the whole
    assistant message back instead of its text. Both are needed together: when the
    model decides to call a tool, `content` is null and the payload lives in
    `tool_calls`, so the default str return would blow up on .strip().
    """
    req_body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if tools:
        req_body["tools"] = tools
        req_body["tool_choice"] = "auto"
    payload = json.dumps(req_body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Cloudflare rejects the default "Python-urllib/3.x" signature (error 1010).
        "User-Agent": "home-credit-nl2sql/1.0",
        "Accept": "application/json",
    }

    last, wait_override = "", None
    for i in range(attempts):
        if i:
            # Honour Retry-After when the server sends it. Groq's free tier meters
            # tokens per minute, so a 429 can need far longer than exponential
            # backoff would give -- 2+4+8s expires long before the bucket refills.
            delay = wait_override if wait_override is not None else 2 ** i
            print(f"  [retry {i}/{attempts - 1} in {delay:.0f}s: {last}]",
                  file=sys.stderr)
            time.sleep(delay)
            wait_override = None
        try:
            req = urllib.request.Request(GROQ_URL, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read())
            msg = body["choices"][0]["message"]
            return msg if raw_message else (msg.get("content") or "").strip()
        except urllib.error.HTTPError as e:
            body_text = e.read().decode("utf-8", "replace")
            detail = body_text[:300]
            # 429 = rate limit, 5xx = server side. Both are worth retrying.
            if e.code == 429 or e.code >= 500:
                last = f"HTTP {e.code}"
                ra = e.headers.get("retry-after")
                asked = None
                if ra:
                    try:
                        asked = float(ra) + 1
                    except ValueError:
                        asked = None

                # A daily-quota 429 asks for minutes and sets x-should-retry: false.
                # Spinning through the attempts anyway just buries the API's own
                # explanation under "unreachable" three minutes later.
                if e.code == 429 and (e.headers.get("x-should-retry") == "false"
                                      or (asked or 0) > MAX_RETRY_WAIT):
                    sys.exit(rate_limit_message(body_text))

                if asked is not None:
                    wait_override = min(asked, MAX_RETRY_WAIT)
                elif e.code == 429:
                    wait_override = min(20 * (i + 1), MAX_RETRY_WAIT)
                continue

            # Llama models sometimes emit a malformed tool call that Groq rejects
            # with 400 tool_use_failed. The intent is recoverable -- rebuild it.
            if e.code == 400 and tools:
                # Parse the WHOLE body, not the 300-char display slice: the
                # failed_generation payload pushes it past that every time, so
                # slicing first made this branch unreachable and every malformed
                # tool call died as a generic 400.
                try:
                    err = json.loads(body_text).get("error", {})
                except json.JSONDecodeError:
                    err = {}
                if err.get("code") == "tool_use_failed":
                    salvaged = recover_tool_call(err.get("failed_generation", ""))
                    if salvaged:
                        print("  [recovered a malformed tool call]", file=sys.stderr)
                        return salvaged if raw_message else ""
                    sys.exit("The model produced a tool call this API could not "
                             "parse, and it could not be recovered. Try "
                             "--model openai/gpt-oss-120b, which handles tool "
                             "calling reliably.")

            sys.exit(f"Groq API error {e.code}: {detail}")
        except (urllib.error.URLError, http.client.HTTPException,
                ConnectionError, TimeoutError, ssl.SSLError) as e:
            last = f"{type(e).__name__}: {e}"[:120]
            continue

    sys.exit(f"Groq unreachable after {attempts} attempts. Last error: {last}")


def recover_tool_call(failed_generation: str):
    """Rebuild a tool call that Groq's parser rejected.

    Llama models sometimes emit the legacy text form instead of JSON tool_calls:
        <function=web_lookup>{"query": "Umm Kulthum"}}
        <function=default_rate_by{"column": "NAME_EDUCATION_TYPE"}</function>
    Both shapes appear -- the second drops the '>' after the name -- so the angle
    bracket is optional here. Groq returns 400 tool_use_failed with the string in
    `failed_generation`. The intent is unambiguous, so parse it back into a proper
    tool_calls message rather than failing the whole turn. Returns None if it
    cannot be salvaged.
    """
    if not failed_generation:
        return None
    m = re.search(r"<function=([\w-]+)>?\s*(\{.*)", failed_generation, re.DOTALL)
    if not m:
        return None
    name, blob = m.group(1), m.group(2).strip()

    args = None
    # Trailing braces are often unbalanced -- retry while shortening from the end.
    for end in range(len(blob), 0, -1):
        if blob[end - 1] != "}":
            continue
        try:
            args = json.loads(blob[:end])
            break
        except json.JSONDecodeError:
            continue
    if args is None:
        return None

    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": f"call_recovered_{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }


FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|TRUNCATE)\b",
    re.IGNORECASE,
)


def clean_sql(raw: str) -> str:
    """Strip markdown fences / stray prose and verify the statement is read-only.

    Fails closed: the forbidden-keyword scan runs on the WHOLE candidate before any
    prose prefix is trimmed, so "ATTACH ...; SELECT 1" is rejected outright rather
    than silently truncated down to its harmless-looking tail.
    """
    text = raw.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    text = text.strip().rstrip(";").strip()

    if FORBIDDEN.search(text):
        sys.exit(f"Refusing to run non-read-only SQL:\n{text}")
    if ";" in text:
        sys.exit(f"Refusing to run multiple statements:\n{text}")

    # Drop any leading prose the model added before the actual statement.
    m = re.search(r"\b(WITH|SELECT)\b", text, re.IGNORECASE)
    if not m:
        sys.exit(f"Model did not return a SELECT statement:\n{raw}")
    return text[m.start():].strip()


def fmt(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:,.4f}".rstrip("0").rstrip(".")
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def print_table(cols, rows) -> None:
    if not rows:
        print("(no rows)")
        return
    cells = [[fmt(v) for v in r] for r in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(cols)]
    print(" | ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("-+-".join("-" * w for w in widths))
    for r in cells:
        print(" | ".join(c.ljust(w) for c, w in zip(r, widths)))
    print(f"\n({len(rows)} row{'s' if len(rows) != 1 else ''})")


def rows_as_text(cols, rows, limit: int = 40) -> str:
    out = [" | ".join(cols)]
    for r in rows[:limit]:
        out.append(" | ".join(fmt(v) for v in r))
    if len(rows) > limit:
        out.append(f"... {len(rows) - limit} more rows")
    return "\n".join(out)


def answer(question: str, conn, card: str, model: str, key: str,
           explain: bool, sql_only: bool, retries: int = 1) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\nSCHEMA:\n" + card},
        {"role": "user", "content": question},
    ]
    raw = groq_chat(messages, model, key)

    refusal = CANNOT_ANSWER.match(raw)
    if refusal:
        print(f"\n\033[31mCannot answer from application_train.\033[0m\n"
              f"{refusal.group(1).strip()}\n")
        return

    sql = clean_sql(raw)

    for attempt in range(retries + 1):
        print(f"\n\033[36m{sql}\033[0m\n")
        if sql_only:
            return
        try:
            cur = conn.execute(sql)
            break
        except sqlite3.Error as e:
            if attempt >= retries:
                sys.exit(f"SQL error: {e}")
            print(f"SQL error: {e}\nAsking {model} to repair it...\n")
            messages += [
                {"role": "assistant", "content": sql},
                {"role": "user",
                 "content": f"That query failed with SQLite error: {e}. "
                            f"Return a corrected query. SQL only."},
            ]
            sql = clean_sql(groq_chat(messages, model, key))

    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    print_table(cols, rows)

    if explain and rows:
        summary = groq_chat([
            {"role": "system",
             "content": "You are a credit-risk analyst. In 2-4 sentences, state what "
                        "this result shows. Lead with the finding. Flag small samples "
                        "or confounders. No preamble."},
            {"role": "user",
             "content": f"Question: {question}\n\nSQL:\n{sql}\n\n"
                        f"Result:\n{rows_as_text(cols, rows)}"},
        ], model, key, temperature=0.3)
        print(f"\n\033[33m{summary}\033[0m")


def main() -> None:
    load_env()
    argv = sys.argv[1:]
    explain = "--explain" in argv
    sql_only = "--sql-only" in argv
    model = DEFAULT_MODEL
    if "--model" in argv:
        model = argv[argv.index("--model") + 1]
        argv.remove(model)
    argv = [a for a in argv if not a.startswith("--")]

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set.\n"
                 'Set it with:  setx GROQ_API_KEY "gsk_..."\n'
                 f"or create {ENV_PATH} containing:  GROQ_API_KEY=gsk_...")

    conn = connect()
    card = build_schema_card(conn)

    if argv:
        answer(" ".join(argv), conn, card, model, key, explain, sql_only)
        return

    print(f"Home Credit NL->SQL  (model: {model})   Ctrl-C or 'exit' to quit")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q.lower() in ("exit", "quit", ""):
            return
        try:
            answer(q, conn, card, model, key, explain, sql_only)
        except SystemExit as e:
            print(e)


if __name__ == "__main__":
    main()
