# Home Credit MCP server

`mcp_server.py` puts this project's tooling behind the Model Context Protocol, so any
MCP client — Claude Desktop, Claude Code, an SDK agent — can query 307,511 loan
applications without ever touching the CSVs.

Read-only throughout: the SQLite connection opens with `?mode=ro` **and** every statement
goes through `nl2sql.clean_sql()` first.

---

## Install

```bash
py -3.13 -m pip install "mcp[cli]"
```

The database must exist. If it doesn't:

```bash
py -3.13 build_db.py
```

Nothing else is needed — six of the seven tools run with no API key at all.

## Register

**Claude Code** — `.mcp.json` in this folder already does it. Restart Claude Code in this
directory and approve the server when prompted.

**Claude Desktop** — add the same block to `%APPDATA%\Claude\claude_desktop_config.json`:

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

No key goes in either file. `GROQ_API_KEY` is read from `.env` by `nl2sql.load_env()`, and
`.env` stays gitignored.

---

## What it exposes

### Tools

| Tool | Does |
|---|---|
| `run_sql(sql, max_rows=40)` | Runs one read-only SELECT. Writes, `PRAGMA` and stacked statements are refused. Caps at 200 rows and 25 columns, and says so rather than truncating silently. |
| `describe_schema(table="application_train")` | Columns, types, distinct categorical values, derived columns. Cached in `.schema_cache.json`. |
| `default_rate_by(column, min_group_size=500)` | Default rate + count per group, small groups hidden **and counted**. Column validated against `PRAGMA table_info` — it is never interpolated raw. |
| `applicant_profile(sk_id, compare=False)` | One applicant, grouped and readable, `DAYS_*` converted, employment sentinel flagged. `compare=True` adds population percentiles. |
| `lookup_column(query)` | The 220-entry Kaggle data dictionary. |
| `calculator(expression)` | AST-evaluated arithmetic, never `eval()`. |
| `ask_database(question)` | English → SQL via Groq. **Registered only when `GROQ_API_KEY` is set.** |

### Resources

`homecredit://schema` · `homecredit://schema/derived` · `homecredit://dictionary` ·
`homecredit://traps`

`schema/derived` reads the `v_application` DDL out of `sqlite_master`, and `traps` reads
Part 3 of `tool_calling_prompt.md` at runtime — neither restates anything, so neither can
drift from what actually runs.

### Prompt

`risk_brief(sk_id)` — profile an applicant, place them against the population, name the
drivers, and state what the dataset cannot say about them.

---

## Design notes

**The client is already a language model.** So the primary path is `describe_schema` +
`run_sql` — it writes its own SQL. `ask_database` puts a second model between the question
and the rows; it exists for clients that can't, and is left unregistered when there's no
key, because an unusable tool in the list only dilutes routing.

**Every guard is imported, not reimplemented.** `nl2sql.py` owns the connection, `clean_sql`
and the schema card; `agent.py` owns the dictionary search and the calculator; `customer.py`
owns the percentiles. Validation logic written twice is validation logic that disagrees with
itself.

**`SystemExit` is caught per call.** The CLI modules signal refusal with `sys.exit()`. Left
uncaught that kills the server, not the call — so `tool_guard` turns it into a `REFUSED:`
result. Same wrapper scrubs absolute paths and `gsk_` keys out of anything a library error
message drags in.

**stdout stays clean.** It is the JSON-RPC wire. Logging goes to stderr, and each tool runs
under `redirect_stdout(sys.stderr)`. (The 2.x stdio transport already diverts fd 1 to stderr
while serving; the redirect keeps this correct on 1.x too.)

**API note:** built against `mcp` 2.0.0, where `FastMCP` is superseded by
`mcp.server.MCPServer`. Same decorator shape (`@server.tool()`, `@server.resource()`,
`@server.prompt()`).

---

## Verified

Driven end-to-end through a real MCP client over stdio — subprocess, JSON-RPC, the actual
transport. Observed results:

| Check | Result |
|---|---|
| `import mcp_server` | clean; **0 bytes** on stdout |
| tool / resource / prompt listing | 7 tools, 4 resources, 1 prompt, correct parameter schemas |
| `run_sql("SELECT COUNT(*) FROM application_train")` | **307,511** |
| `run_sql("DROP TABLE application_train")` | `REFUSED: Refusing to run non-read-only SQL` |
| `run_sql("ATTACH DATABASE 'x' AS y; SELECT 1")` | refused whole — *not* truncated to its harmless tail |
| query after two refusals | server still alive |
| `SELECT *` | width cap fires at 25 of 122 columns, stated in the result |
| `applicant_profile(100002, compare=True)` | DEFAULTED, TARGET = 1; all three EXT_SOURCE flagged low (1st, 13th, 4th percentile) |
| `applicant_profile(999999999)` | "No applicant… IDs run 100,002–456,255" |
| `default_rate_by("NAME_EDUCATION_TYPE")` | Lower secondary **10.93%** > Secondary 8.94% > Incomplete higher 8.48% > Higher education 5.36%, against 8.07% overall |
| `default_rate_by("TARGET; DROP TABLE x")` | rejected as an unknown column |
| `calculator("__import__('os').system(...)")` | `unsupported expression element: Call` |
| `describe_schema("bureau")` | names what the database actually holds |
| `GROQ_API_KEY` empty | `ask_database` absent from the list; the other six tools all work |
| `ask_database("how many applicants own a car?")` | 104,587 car owners, 7.24% default rate |

The Inspector (`py -3.13 -m mcp dev mcp_server.py`) needs Node/`npx` and was not used —
the stdio client above exercises the same path more thoroughly.

---

## In the Streamlit app

`mcp_client.py` is the other half: it launches `mcp_server.py` as a subprocess and asks it
what it can do. The **MCP** tab in `app.py` is that client. Where the Agent tab reads its
tools from `tool_calling_prompt.md`, this tab discovers them over the wire — tool list,
schemas, the system prompt (the server's own `instructions`) and the dataset traps (its
`homecredit://traps` resource) all arrive from the server. Add a tool to the server and it
appears in the tab with no change to `app.py`.

```bash
py -3.13 -m streamlit run app.py
```

Also usable from the terminal:

```bash
py -3.13 mcp_client.py --tools
py -3.13 mcp_client.py "which education level defaults most, and how does applicant 100002 compare?"
py -3.13 mcp_client.py --model llama-3.3-70b-versatile "break the default rate down by occupation"
```

One subprocess per question. It costs about a second and survives Streamlit's reruns,
which a connection held across script reruns does not.

### Free-tier budget

The tool schemas and system prompt cost **~1.8k tokens on every call**, and each tool
result joins the history for the next one — so a two-step answer is ~5k tokens. Groq's free
tier caps **200,000 tokens per day per model**, and each model has its own bucket: when
`openai/gpt-oss-120b` is spent, switching the selector to `llama-3.3-70b-versatile` works
immediately. The tab says so when it hits the limit.

### Changes outside the MCP files

Three fixes in `nl2sql.py`, all provoked by driving it from this tab:

1. **`groq_chat` buried rate-limit errors.** A daily-quota 429 sends `retry-after: 606` and
   `x-should-retry: false`; the old code clamped the wait to 65s, burned four attempts over
   three minutes and reported `Groq unreachable`. It now stops immediately and surfaces the
   API's own message — which names the limit, the usage and the wait. New helper:
   `rate_limit_message()`.
2. **The `tool_use_failed` recovery was unreachable.** It parsed the 300-char *display*
   slice of the error body, and `failed_generation` always pushes the body past that, so
   `json.loads` failed and every malformed tool call died as a generic 400. It now parses
   the whole body.
3. **`recover_tool_call` missed one shape.** Llama emits both `<function=name>{...}` and
   `<function=name{...}`; the regex required the `>`. The bracket is now optional.

Together these are why llama can complete a tool call here at all — it emitted the second
malformed shape on the first question.

## Not exposed, deliberately

`weather`, `crypto_price`, `exchange_rate` and `web_lookup` stay in `agent.py`. They're
there to demonstrate tool routing; an MCP client has its own web access, and porting them
would only compete with the tools that matter.

The database holds no interest rate, loan term, payment history, credit score, names or
addresses. The server's `instructions` say so, so a client asks a different question
instead of inventing a proxy.
