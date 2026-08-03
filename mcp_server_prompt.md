# Build an MCP server for this project

Paste this into a coding agent working in `C:\Users\Amr\Downloads\home-credit-default-risk`.

---

## Task

Write `mcp_server.py` — a Model Context Protocol server over **stdio** that exposes this
project's Home Credit tooling to any MCP client (Claude Desktop, Claude Code, an SDK
agent). Today those capabilities are locked inside CLI scripts and a Streamlit app; after
this they should be callable by a model that never sees the CSVs.

Use the official Python SDK (`pip install "mcp[cli]"`). Check which major version you get:
`mcp` 2.x replaces `FastMCP` with `from mcp.server import MCPServer` — same decorator shape
(`@server.tool()`, `@server.resource(uri)`, `@server.prompt()`), different import.

**Reuse, do not reimplement.** `nl2sql.py` already holds the schema card builder, the
read-only connection, the SQL guard and the Groq client. `agent.py` already holds the
document search and the AST calculator. `customer.py` already holds the applicant profile
and percentile logic. Import them. Any validation logic that ends up written twice is a bug.

---

## What already exists

| File | What to take from it |
|---|---|
| `nl2sql.py` | `connect()` (read-only URI), `build_schema_card()`, `clean_sql()`, `groq_chat()`, `SYSTEM_PROMPT`, `CANNOT_ANSWER`, `load_env()` |
| `agent.py` | `search_documents()`, `calculator()`, `TOOLS` shape |
| `customer.py` | `profile()` field grouping, `RANKED`, `percentile()` |
| `build_db.py` | `v_application` view definition — the derived columns |
| `tool_calling_prompt.md` | Tool-description voice, and the Home Credit traps block |
| `home_credit.db` | 208 MB SQLite, `application_train` (307,511 rows) + `v_application` |
| `.env` | `GROQ_API_KEY` — loaded by `nl2sql.load_env()` |

---

## Tools to expose

Design note that drives the whole shape: **the MCP client is already an LLM.** It can write
SQL itself if you hand it the schema. So the primary path is `run_sql` + a schema resource,
not a second model translating English into SQL. Keep `ask_database` only as a convenience
for weak clients — and make everything except that one tool work with **no API key at all**.

1. **`run_sql(sql: str, max_rows: int = 40)`**
   Execute a read-only SELECT. Pass it through `nl2sql.clean_sql()` before execution — that
   is the gate, and it fails closed on `ATTACH ...; SELECT 1`. Return the SQL that ran, the
   column header, up to `max_rows` rows, and an explicit `... N more rows` line. Never
   `SELECT *` silently — if the result is wider than ~25 columns, say so and truncate.

2. **`describe_schema(table: str = "application_train")`**
   Column names, types, distinct values for the categorical columns, and the `DERIVED_NOTE`
   block. Reuse `build_schema_card()` and its `.schema_cache.json`.

3. **`lookup_column(query: str)`**
   The 220-row data dictionary. Wrap `agent.search_documents()`. The CSV is **latin-1**, not
   utf-8 — `agent.py` already handles that.

4. **`applicant_profile(sk_id: int, compare: bool = False)`**
   One applicant from `v_application`, grouped and readable, ANSI codes stripped. With
   `compare=True`, add the population percentiles from `customer.RANKED`. Flag
   `EMPLOYED_ANOMALY` in the output — a model reading `YEARS_EMPLOYED = 1000.7` will
   otherwise report it as fact.

5. **`default_rate_by(column: str, min_group_size: int = 500)`**
   The single most-asked question, precomputed and safe: count, default rate, HAVING guard.
   Validate `column` against `PRAGMA table_info` — never interpolate a caller string into
   SQL unchecked.

6. **`calculator(expression: str)`**
   Wrap `agent.calculator()`. AST-evaluated, never `eval()`.

**Do not port** `weather`, `crypto_price`, `exchange_rate` or `web_lookup`. Those exist in
`agent.py` to demonstrate routing; an MCP client has its own web access and they only
dilute tool selection.

**Optional, key-gated:** `ask_database(question: str)` — the `nl2sql` NL→SQL round trip.
Register it only when `GROQ_API_KEY` is present; return a clear "not configured" message
rather than crashing when it is not.

---

## Resources

- `homecredit://schema` — the schema card.
- `homecredit://schema/derived` — the `v_application` derived columns and their formulas.
- `homecredit://dictionary` — the full column dictionary as text.
- `homecredit://traps` — the Home Credit rules block from Part 3 of `tool_calling_prompt.md`.
  Read it from that file at runtime, do not copy the text; that file is the single source of
  truth and must stay so.

Add one prompt, `risk_brief(sk_id)`: profile the applicant, place them against the
population, name the drivers, state what the data cannot say.

---

## Hard rules

- **Never write to stdout.** stdio transport *is* stdout — one stray `print()` corrupts the
  JSON-RPC stream and the server dies with an unhelpful parse error. All logging goes to
  `stderr` via the `logging` module. Audit anything imported from `nl2sql.py` /
  `customer.py` for prints on the paths you call.
- **The guards signal failure with `sys.exit()`**, which raises `SystemExit`. Catch it in
  every tool and return the message as a tool result. An uncaught one kills the server, not
  the call. `app.py` already does exactly this — copy that pattern.
- Read-only everywhere: the `?mode=ro` URI *and* `clean_sql()`. Belt and braces, both stay.
- Tool descriptions are prompt text — the client routes on them. Precise and short. Say what
  the tool does *not* cover: no interest rate, no loan term, no payment history, no names.
- Cap every result. A 307k-row answer is a context wipe, not a result.
- Never echo `GROQ_API_KEY`, the `.env` contents, or absolute paths in tool output.
- Open the connection once and reuse it; set `check_same_thread=False`.
- `home_credit.db` must exist. If it does not, every tool returns
  `Database not found. Run: py -3.13 build_db.py` — not a traceback.

---

## Registration

Write the config the user needs into `README_MCP.md`. For Claude Code, a project `.mcp.json`:

```json
{
  "mcpServers": {
    "home-credit": {
      "command": "py",
      "args": ["-3.13", "mcp_server.py"],
      "cwd": "C:/Users/Amr/Downloads/home-credit-default-risk"
    }
  }
}
```

For Claude Desktop the same block goes in `%APPDATA%\Claude\claude_desktop_config.json`.
`GROQ_API_KEY` is picked up from `.env` by `nl2sql.load_env()` — do not put the key in either
config file.

---

## Verify before reporting done

Run these and paste the actual output. "Should work" is not a result.

1. `py -3.13 -c "import mcp_server"` — imports clean, prints nothing to stdout.
2. `py -3.13 -m mcp dev mcp_server.py` — the Inspector lists every tool and resource.
   Needs Node. Without it, drive the server from a script with `stdio_client` +
   `ClientSession` — a real subprocess over real stdio, which tests more anyway.
3. In the Inspector: `run_sql("SELECT COUNT(*) FROM application_train")` → **307,511**.
4. `run_sql("DROP TABLE application_train")` → refused by `clean_sql`, server still alive.
5. `run_sql("ATTACH DATABASE 'x' AS y; SELECT 1")` → refused, not truncated to `SELECT 1`.
6. `applicant_profile(100002)` → returns; `TARGET = 1`, defaulted.
7. `lookup_column("EXT_SOURCE_1")` → the normalised-external-score definition.
8. `default_rate_by("NAME_EDUCATION_TYPE")` → Lower secondary highest at 10.93%, then
   Secondary 8.94%, Incomplete higher 8.48%, Higher education 5.36%; overall 8.07%.
9. `default_rate_by("TARGET; DROP TABLE x")` → rejected as an unknown column.
10. With `GROQ_API_KEY` unset: every tool except `ask_database` still works.

---

## Out of scope

Do not touch `app.py`, `agent.py`, `nl2sql.py`, `customer.py`, `query.py` or
`tool_calling_prompt.md` beyond what is strictly required to import them — and if you must
change one, say which line and why. Do not rebuild the database. Do not add a write path,
an HTTP transport, or auth. One new file, plus `README_MCP.md` and `.mcp.json`.
