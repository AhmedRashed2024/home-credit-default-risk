"""
Tool-calling agent for the Home Credit project.

The system prompt and tool schemas are read from tool_calling_prompt.md at
runtime, so that file is the single source of truth -- edit the markdown and the
agent's behaviour changes without touching this code.

    py -3.13 agent.py "what does EXT_SOURCE_1 mean?"
    py -3.13 agent.py "which occupations default most?"
    py -3.13 agent.py "what does TARGET measure, and what is the overall rate?"
    py -3.13 agent.py --trace "..."     # show each tool call and result
    py -3.13 agent.py                   # interactive

Tools:
    search_documents  HomeCredit_columns_description.csv (220 field definitions)
    sql_database      home_credit.db, read-only, via the nl2sql guards
    calculator        arithmetic, AST-evaluated (never eval())
    weather           registered but has no provider configured
"""

import os
import re
import ast
import ssl
import sys
import csv
import json
import sqlite3
import operator
import urllib.parse
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl2sql  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_MD = os.path.join(HERE, "tool_calling_prompt.md")
DOCS_CSV = os.path.join(HERE, "HomeCredit_columns_description.csv")
DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 6

C = {"dim": "\033[90m", "cyn": "\033[36m", "yel": "\033[33m",
     "grn": "\033[32m", "red": "\033[31m", "bold": "\033[1m", "off": "\033[0m"}


# ------------------------------------------------------------ prompt loading
def load_prompt():
    """Pull the fenced blocks out of tool_calling_prompt.md.

    ```text blocks concatenate into the system prompt (Part 1 + Part 3);
    the ```json block is the tools array (Part 2).
    """
    if not os.path.exists(PROMPT_MD):
        sys.exit(f"Prompt file not found: {PROMPT_MD}")
    md = open(PROMPT_MD, encoding="utf-8").read()
    blocks = re.findall(r"```(\w+)\n(.*?)```", md, re.DOTALL)

    texts = [b.strip() for lang, b in blocks if lang == "text"]
    jsons = [b for lang, b in blocks if lang == "json"]
    if not texts or not jsons:
        sys.exit("tool_calling_prompt.md must contain at least one ```text block "
                 "and one ```json block.")
    try:
        tools = json.loads(jsons[0])
    except json.JSONDecodeError as e:
        sys.exit(f"Tool schema JSON in tool_calling_prompt.md is invalid: {e}")
    return "\n\n".join(texts), tools


# ------------------------------------------------------------ tool: documents
_docs_cache = None


def _load_docs():
    global _docs_cache
    if _docs_cache is None:
        # The Kaggle file is latin-1, not utf-8 -- it fails to decode otherwise.
        with open(DOCS_CSV, newline="", encoding="latin-1") as f:
            rows = list(csv.DictReader(f))
        _docs_cache = [r for r in rows if r.get("Row")]
    return _docs_cache


def search_documents(query: str) -> str:
    docs = _load_docs()
    terms = [t for t in re.findall(r"[A-Za-z_]{2,}", query.lower())
             if t not in {"the", "what", "does", "mean", "is", "of", "for", "and",
                          "how", "column", "field", "in", "a", "an", "to"}]
    if not terms:
        return "No searchable terms in the query."

    scored = []
    for d in docs:
        name = (d.get("Row") or "").lower()
        desc = (d.get("Description") or "").lower()
        score = 0
        for t in terms:
            if t == name:
                score += 20
            elif t in name:
                score += 8
            if t in desc:
                score += 2
        if score:
            scored.append((score, d))

    if not scored:
        return (f"No definition found for: {query}. The dictionary covers "
                f"{len(docs)} fields across the seven Kaggle tables.")

    scored.sort(key=lambda x: -x[0])
    out = []
    for _, d in scored[:6]:
        special = f"  [{d['Special']}]" if d.get("Special") else ""
        out.append(f"{d['Row']} (in {d['Table']}): {d['Description']}{special}")
    return "\n".join(out)


# ------------------------------------------------------------ tool: database
def sql_database(query: str) -> str:
    """Natural language in, result rows out. Reuses the nl2sql guards.

    The calling model often passes SQL rather than prose despite the schema
    asking for a plain request. When it does, skip the generation round-trip and
    validate what it sent -- clean_sql still gates it, so this is no less safe,
    and it halves the API calls on a rate-limited key.
    """
    if re.match(r"^\s*(SELECT|WITH)\b", query, re.IGNORECASE):
        try:
            sql = nl2sql.clean_sql(query)
        except SystemExit as e:
            return f"REJECTED: {e}"
    else:
        card = nl2sql.build_schema_card(nl2sql.connect())
        messages = [
            {"role": "system", "content": nl2sql.SYSTEM_PROMPT + "\n\nSCHEMA:\n" + card},
            {"role": "user", "content": query},
        ]
        key = os.environ.get("GROQ_API_KEY")
        raw = nl2sql.groq_chat(messages, DEFAULT_MODEL, key)

        refusal = nl2sql.CANNOT_ANSWER.match(raw)
        if refusal:
            return f"CANNOT ANSWER: {refusal.group(1).strip()}"

        try:
            sql = nl2sql.clean_sql(raw)
        except SystemExit as e:
            return f"REJECTED: {e}"

    conn = nl2sql.connect()
    try:
        cur = conn.execute(sql)
    except sqlite3.Error as e:
        return f"SQL ERROR: {e}\nQuery was:\n{sql}"

    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    if not rows:
        return f"No rows returned.\nQuery was:\n{sql}"

    lines = [f"SQL executed:\n{sql}", "", " | ".join(cols)]
    for r in rows[:40]:
        lines.append(" | ".join("NULL" if v is None else str(v) for v in r))
    if len(rows) > 40:
        lines.append(f"... {len(rows) - 40} more rows")
    return "\n".join(lines)


# ------------------------------------------------------------ tool: calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _ev(node):
    """Evaluate an AST arithmetic node. Never uses eval()."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"non-numeric constant: {node.value!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.left), _ev(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        val = _ev(tree.body)
    except ZeroDivisionError:
        return "ERROR: division by zero"
    except Exception as e:
        return f"ERROR: cannot evaluate {expression!r} -- {e}"
    if isinstance(val, float):
        return f"{expression} = {val:,.6f}".rstrip("0").rstrip(".")
    return f"{expression} = {val:,}"


# ------------------------------------------------------------ tool: weather
WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog", 51: "light drizzle",
    53: "moderate drizzle", 55: "dense drizzle", 61: "slight rain",
    63: "moderate rain", 65: "heavy rain", 71: "slight snow",
    73: "moderate snow", 75: "heavy snow", 80: "rain showers",
    81: "moderate rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail",
}


def _ssl_context():
    """Prefer certifi's CA bundle.

    This machine's default trust store contains an expired root, which makes
    Wikipedia fail with CERTIFICATE_VERIFY_FAILED while other hosts still work.
    certifi ships a current bundle. Verification stays ON either way -- the
    fallback is the system store, never an unverified context.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return None


_SSL_CTX = _ssl_context()


def _get_json(url: str):
    req = urllib.request.Request(url, headers={
        "User-Agent": "home-credit-agent/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20, context=_SSL_CTX) as r:
        return json.loads(r.read())


def weather(city: str) -> str:
    """Current conditions via Open-Meteo. Free, no API key, no registration."""
    if not city.strip():
        return "ERROR: no city given."
    try:
        geo = _get_json(
            "https://geocoding-api.open-meteo.com/v1/search?count=1&language=en"
            "&format=json&name=" + urllib.parse.quote(city))
        hits = geo.get("results") or []
        if not hits:
            return f"ERROR: no place found matching {city!r}."
        p = hits[0]
        lat, lon = p["latitude"], p["longitude"]
        place = ", ".join(x for x in (p.get("name"), p.get("admin1"),
                                      p.get("country")) if x)

        w = _get_json(
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,apparent_temperature,relative_humidity_2m,"
            "wind_speed_10m,weather_code&timezone=auto")
        c = w["current"]
        desc = WMO.get(c.get("weather_code"), "unknown conditions")
        return (f"{place}: {c['temperature_2m']}°C (feels like "
                f"{c['apparent_temperature']}°C), {desc}, humidity "
                f"{c['relative_humidity_2m']}%, wind {c['wind_speed_10m']} km/h. "
                f"Observed {c.get('time', '')} local time.")
    except urllib.error.URLError as e:
        return f"ERROR: could not reach the weather service ({e.reason})."
    except Exception as e:
        return f"ERROR: weather lookup failed -- {e}"


# ------------------------------------------------------------ tool: web lookup
def web_lookup(query: str) -> str:
    """Look a subject up on Wikipedia. Free, keyless, no registration.

    Only covers subjects with an encyclopaedia article -- notable people, places,
    events, organisations, concepts. Private individuals will not be found, and
    returning nothing for them is the correct result, not a failure.
    """
    if not query.strip():
        return "ERROR: empty query."
    api = "https://en.wikipedia.org/w/api.php"
    try:
        hits = _get_json(
            f"{api}?action=query&list=search&format=json&srlimit=5&srsearch="
            + urllib.parse.quote(query))
        results = hits.get("query", {}).get("search", [])

        # Wikipedia's search is fuzzy: "Amr Rashed" happily returns "Mishari bin
        # Rashid Alafasy". Keep only articles whose TITLE actually contains at
        # least half the query terms, otherwise a nonexistent subject comes back
        # looking like a confident answer.
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
        if terms:
            need = max(1, (len(terms) + 1) // 2)
            results = [r for r in results
                       if sum(t in r["title"].lower() for t in terms) >= need]

        if not results:
            return (f"No encyclopaedia article found for {query!r}. Private "
                    f"individuals, local businesses and very recent events are "
                    f"not covered. Tell the user nothing was found -- do not "
                    f"substitute a similar-sounding subject.")

        out = []
        for r in results[:2]:
            title = r["title"]
            try:
                s = _get_json("https://en.wikipedia.org/api/rest_v1/page/summary/"
                              + urllib.parse.quote(title.replace(" ", "_")))
                extract = s.get("extract") or ""
            except Exception:
                extract = re.sub(r"<[^>]+>", "", r.get("snippet", ""))
            if extract:
                out.append(f"{title}: {extract}")
        if not out:
            return f"Found article titles for {query!r} but no readable summary."
        return "\n\n".join(out)
    except urllib.error.URLError as e:
        return f"ERROR: could not reach Wikipedia ({e.reason})."
    except Exception as e:
        return f"ERROR: lookup failed -- {e}"


# ------------------------------------------------------------ tool: crypto
def crypto_price(coin: str, currency: str = "usd") -> str:
    """Live crypto price via CoinGecko. Free, keyless."""
    coin, currency = coin.strip(), (currency or "usd").strip().lower()
    if not coin:
        return "ERROR: no coin given."
    try:
        # Resolve "btc" / "bitcoin" / "Ethereum" to CoinGecko's internal id.
        found = _get_json("https://api.coingecko.com/api/v3/search?query="
                          + urllib.parse.quote(coin))
        coins = found.get("coins") or []
        if not coins:
            return f"ERROR: no cryptocurrency matching {coin!r}."
        c = coins[0]
        cid, name, sym = c["id"], c["name"], c["symbol"].upper()

        d = _get_json(
            f"https://api.coingecko.com/api/v3/simple/price?ids={cid}"
            f"&vs_currencies={urllib.parse.quote(currency)}&include_24hr_change=true"
            f"&include_last_updated_at=true")
        row = d.get(cid)
        if not row or currency not in row:
            return (f"ERROR: no price for {name} in {currency.upper()}. "
                    f"Check the currency code.")
        price = row[currency]
        chg = row.get(f"{currency}_24h_change")
        move = f", {chg:+.2f}% over 24h" if chg is not None else ""
        return f"{name} ({sym}) = {price:,} {currency.upper()}{move}. Live from CoinGecko."
    except urllib.error.HTTPError as e:
        if e.code == 429:
            return "ERROR: CoinGecko rate limit hit. Try again shortly."
        return f"ERROR: CoinGecko returned HTTP {e.code}."
    except urllib.error.URLError as e:
        return f"ERROR: could not reach CoinGecko ({e.reason})."
    except Exception as e:
        return f"ERROR: crypto lookup failed -- {e}"


# ------------------------------------------------------------ tool: FX
def exchange_rate(base: str, target: str) -> str:
    """Live fiat exchange rate via open.er-api.com. Free, keyless."""
    base = (base or "USD").strip().upper()
    target = (target or "").strip().upper()
    if not target:
        return "ERROR: no target currency given."
    try:
        d = _get_json(f"https://open.er-api.com/v6/latest/{urllib.parse.quote(base)}")
        if d.get("result") != "success":
            return f"ERROR: unknown base currency {base!r}."
        rates = d.get("rates", {})
        if target not in rates:
            return f"ERROR: unknown target currency {target!r}."
        r = rates[target]
        return (f"1 {base} = {r:,.4f} {target}. "
                f"Updated {d.get('time_last_update_utc', 'recently')}.")
    except urllib.error.URLError as e:
        return f"ERROR: could not reach the exchange-rate service ({e.reason})."
    except Exception as e:
        return f"ERROR: exchange-rate lookup failed -- {e}"


TOOLS = {
    "crypto_price": lambda a: crypto_price(a.get("coin", ""),
                                           a.get("currency", "usd")),
    "exchange_rate": lambda a: exchange_rate(a.get("base", "USD"),
                                             a.get("target", "")),
    "search_documents": lambda a: search_documents(a.get("query", "")),
    "sql_database": lambda a: sql_database(a.get("query", "")),
    "calculator": lambda a: calculator(a.get("expression", "")),
    "weather": lambda a: weather(a.get("city", "")),
    "web_lookup": lambda a: web_lookup(a.get("query", "")),
}


# ------------------------------------------------------------ the agent loop
def run(question, system_prompt, schemas, model, key, trace=False, on_tool=None):
    """Drive the tool-calling loop.

    on_tool(name, args, result) fires after each tool returns, so a UI can render
    calls progressively instead of waiting for the final answer.
    """
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question}]

    for step in range(MAX_STEPS):
        msg = nl2sql.groq_chat(messages, model, key,
                               tools=schemas, raw_message=True)
        calls = msg.get("tool_calls") or []

        if not calls:
            return (msg.get("content") or "").strip()

        messages.append(msg)
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}

            if trace:
                shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
                print(f"{C['yel']}  → {name}({shown}){C['off']}")

            fn = TOOLS.get(name)
            result = fn(args) if fn else f"ERROR: no such tool {name!r}"

            if trace:
                head = result if len(result) < 400 else result[:400] + " …"
                print(f"{C['dim']}{head}{C['off']}\n")
            if on_tool:
                on_tool(name, args, result)

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "name": name,
                "content": result,
            })

    return (f"Stopped after {MAX_STEPS} tool-calling rounds without a final "
            f"answer. The question may need to be narrowed.")


def main():
    nl2sql.load_env()
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set. Put it in .env beside this script.")

    argv = sys.argv[1:]
    trace = "--trace" in argv
    model = DEFAULT_MODEL
    if "--model" in argv:
        model = argv[argv.index("--model") + 1]
        argv.remove(model)
    argv = [a for a in argv if not a.startswith("--")]

    system_prompt, schemas = load_prompt()
    names = ", ".join(t["function"]["name"] for t in schemas)

    if argv:
        print(run(" ".join(argv), system_prompt, schemas, model, key, trace))
        return

    print(f"{C['bold']}Home Credit agent{C['off']}  ({model})")
    print(f"{C['dim']}tools: {names}   ·   'exit' to quit{C['off']}")
    while True:
        try:
            q = input(f"\n{C['cyn']}>{C['off']} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q.lower() in ("exit", "quit", ""):
            return
        try:
            print("\n" + run(q, system_prompt, schemas, model, key, trace))
        except SystemExit as e:
            print(f"{C['red']}{e}{C['off']}")


if __name__ == "__main__":
    main()
