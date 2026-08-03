"""
MCP client for the Home Credit server -- the other half of mcp_server.py.

Where agent.py reads its tools from tool_calling_prompt.md, this discovers them
over the wire: it launches mcp_server.py as a subprocess, asks what it can do,
and hands that list to the model. Add a tool to the server and it appears here
with no change to this file.

    py -3.13 mcp_client.py "which occupations default most?"
    py -3.13 mcp_client.py --tools

The system prompt is the server's own `instructions` plus its homecredit://traps
resource. The server states how it should be used; the client does not restate it.

Streamlit is synchronous and the MCP SDK is not, so each question opens one stdio
session, runs the whole tool-calling loop inside it, and closes. One subprocess
per question costs about a second and survives Streamlit's reruns, which a
long-lived connection across script reruns does not.
"""

import os
import sys
import json
import asyncio
import functools

import anyio
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.stdio import get_default_environment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl2sql  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "mcp_server.py")
DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 6

ANSWERING = """
ANSWERING
Lead with the answer, then the detail. Give units and the period covered. Flag small
samples and confounders. Never state a tool-sourced number without calling the tool --
a plausible guess is a failure. Conceptual questions ("why is accuracy a bad metric
here?") need no tool; answer them directly. Never mention tool mechanics: say "the
database shows", not "I called run_sql".
"""


def params(model: str = None) -> StdioServerParameters:
    # sys.executable, not "py": under Streamlit the launcher may not resolve, and
    # the server must run on the same interpreter that has mcp installed.
    env = get_default_environment()
    if model:
        # ask_database runs its own model inside the server; pass ours down so one
        # choice governs the whole stack instead of two models being in play.
        env["HOMECREDIT_NL2SQL_MODEL"] = model
    return StdioServerParameters(command=sys.executable, args=[SERVER], cwd=HERE,
                                 env=env)


def _attr(obj, *names):
    """Field names moved between SDK 1.x and 2.x (inputSchema -> input_schema)."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def tool_params(t) -> list:
    """Parameter names of an MCP tool, whichever SDK spelling it uses."""
    return list((_attr(t, "input_schema", "inputSchema") or {}).get("properties", {}))


def as_groq_schemas(tools) -> list:
    """MCP tool definitions -> the `tools` array Groq expects."""
    return [{
        "type": "function",
        "function": {
            "name": t.name,
            "description": (t.description or "").strip(),
            "parameters": _attr(t, "input_schema", "inputSchema") or
                          {"type": "object", "properties": {}},
        },
    } for t in tools]


def result_text(result) -> str:
    parts = [b.text for b in result.content if hasattr(b, "text")]
    return "\n".join(parts) if parts else "(no content)"


async def _session_prompt(s) -> tuple[str, list]:
    """Initialize, then build the system prompt out of what the server publishes."""
    init = await s.initialize()
    tools = (await s.list_tools()).tools

    blocks = [(init.instructions or "").strip()]
    try:
        traps = await s.read_resource("homecredit://traps")
        blocks.append(traps.contents[0].text.strip())
    except Exception:
        pass                                  # the server is usable without it
    blocks.append(ANSWERING.strip())
    return "\n\n".join(b for b in blocks if b), tools


async def _run(question: str, model: str, key: str, on_tool=None) -> str:
    async with stdio_client(params(model)) as (r, w):
        async with ClientSession(r, w) as s:
            system_prompt, tools = await _session_prompt(s)
            schemas = as_groq_schemas(tools)

            messages = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": question}]

            for _ in range(MAX_STEPS):
                # groq_chat blocks on urllib; off-thread so the stdio reader keeps
                # draining the subprocess while we wait on the API.
                msg = await anyio.to_thread.run_sync(functools.partial(
                    nl2sql.groq_chat, messages, model, key,
                    tools=schemas, raw_message=True))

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
                    try:
                        text = result_text(await s.call_tool(name, args))
                    except Exception as e:
                        text = f"ERROR calling {name}: {e}"
                    if on_tool:
                        on_tool(name, args, text)
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "name": name, "content": text})

            return (f"Stopped after {MAX_STEPS} tool-calling rounds without a final "
                    f"answer. The question may need to be narrowed.")


async def _list() -> tuple[str, str, list, list, list]:
    async with stdio_client(params()) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            info = _attr(init, "server_info", "serverInfo")
            tools = (await s.list_tools()).tools
            res = (await s.list_resources()).resources
            prompts = (await s.list_prompts()).prompts
            return (info.name, info.version, tools,
                    [str(x.uri) for x in res], [p.name for p in prompts])


# ------------------------------------------------------------- sync wrappers
def first_cause(eg: BaseException) -> str:
    """Flatten a nested exception group down to the failure that actually matters.

    anyio wraps everything raised inside a task group -- so nl2sql's sys.exit()
    surfaces as BaseExceptionGroup(BaseExceptionGroup(SystemExit)) and the
    `except SystemExit` that every other module in this project relies on never
    fires. Unwrap it back to one line.
    """
    while isinstance(eg, BaseExceptionGroup) and eg.exceptions:
        eg = eg.exceptions[0]
    return str(eg) or type(eg).__name__


def _sync(coro):
    """Run one coroutine, re-raising any failure as a plain SystemExit."""
    try:
        return asyncio.run(coro)
    except BaseExceptionGroup as eg:
        raise SystemExit(first_cause(eg)) from None


def run(question: str, model: str = DEFAULT_MODEL, key: str = None, on_tool=None) -> str:
    """Answer one question through the MCP server. Blocking; safe to call from Streamlit."""
    nl2sql.load_env()
    key = key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY is not set. Put it in .env beside this script.")
    return _sync(_run(question, model, key, on_tool))


def describe() -> tuple[str, str, list, list, list]:
    """(name, version, tools, resource_uris, prompt_names) from a live handshake."""
    return _sync(_list())


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = DEFAULT_MODEL
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
        argv = [a for a in argv if a != model]

    if "--tools" in sys.argv or not argv:
        name, version, tools, res, prompts = describe()
        print(f"{name} v{version}\n")
        for t in tools:
            print(f"  {t.name}({', '.join(tool_params(t))})")
            print(f"      {(t.description or '').strip().splitlines()[0]}")
        print("\nresources: " + ", ".join(res))
        print("prompts:   " + ", ".join(prompts))
        if not argv:
            return

    def trace(name, args, text):
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
        head = text if len(text) < 400 else text[:400] + " …"
        print(f"\n\033[33m  → {name}({shown})\033[0m\n\033[90m{head}\033[0m")

    print("\n" + run(" ".join(argv), model, on_tool=trace))


if __name__ == "__main__":
    main()
