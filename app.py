"""
Streamlit front end for the Home Credit Default Risk pipeline.

    py -3.13 -m streamlit run app.py

Reuses the guardrails from nl2sql.py rather than reimplementing them, so the SQL
validation logic lives in exactly one place. Those helpers signal failure with
sys.exit(), which raises SystemExit -- caught here and shown as an error instead
of killing the script run.
"""

import os
import sys
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl2sql      # noqa: E402  (path must be set first)
import agent       # noqa: E402
import mcp_client  # noqa: E402

DB_PATH = nl2sql.DB_PATH
MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "qwen/qwen3.6-27b"]

BLUE, BRASS, RED, GREEN, GREY = "#1F4E79", "#9A6B18", "#A33726", "#226B4E", "#5A6472"

st.set_page_config(page_title="Home Credit Explorer", page_icon="🗄️", layout="wide")

st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 1400px; }
  code, pre, .stCode { font-size: 0.82rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.45rem; }
  h1 { letter-spacing: -0.02em; }
  .stTabs [data-baseweb="tab"] { font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data layer
@st.cache_resource
def get_conn():
    if not os.path.exists(DB_PATH):
        st.error(f"Database not found at {DB_PATH}. Run:  py -3.13 build_db.py")
        st.stop()
    uri = "file:" + DB_PATH.replace("\\", "/") + "?mode=ro"
    # check_same_thread=False: Streamlit reruns can land on a different thread.
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


@st.cache_data(show_spinner=False)
def run_sql(sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, get_conn())


@st.cache_data(show_spinner=False)
def schema_card() -> str:
    return nl2sql.build_schema_card(get_conn())


@st.cache_data(show_spinner=False)
def headline():
    return run_sql("""
        SELECT COUNT(*) n,
               SUM(TARGET) d,
               ROUND(100.0*AVG(TARGET), 2) rate,
               ROUND(AVG(AMT_CREDIT), 0) avg_credit
        FROM application_train
    """).iloc[0]


def api_key():
    nl2sql.load_env()
    return os.environ.get("GROQ_API_KEY")


def bar(df, dim, val, title, color=BLUE, fmt=".2f"):
    """Horizontal bar chart with value labels."""
    base = alt.Chart(df).encode(
        y=alt.Y(f"{dim}:N", sort="-x", title=None,
                axis=alt.Axis(labelLimit=260, labelFontSize=12)),
        x=alt.X(f"{val}:Q", title=title, axis=alt.Axis(grid=True)),
    )
    return (base.mark_bar(color=color, height=17, cornerRadiusEnd=2)
            + base.mark_text(align="left", dx=4, fontSize=11, color=GREY)
                  .encode(text=alt.Text(f"{val}:Q", format=fmt))
            ).properties(height=max(150, 30 * len(df)))


# ---------------------------------------------------------------- header
st.title("Home Credit Default Risk")
st.caption("307,511 loan applications · ask in English, look up an applicant, or write SQL")

h = headline()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Applications", f"{int(h.n):,}")
c2.metric("Defaulted", f"{int(h.d):,}")
c3.metric("Default rate", f"{h.rate}%")
c4.metric("Avg loan", f"{int(h.avg_credit):,}")
st.divider()

tab_agent, tab_mcp, tab_ask, tab_cust, tab_explore, tab_sql = st.tabs(
    ["Agent", "MCP", "Ask in English", "Applicant lookup", "Explore", "SQL console"])


# ================================================================ AGENT
with tab_agent:
    st.caption("Routes your question to the right tool — the data dictionary, the "
               "database, or a calculator — and calls nothing when it doesn't need to.")

    # mtime is part of the cache key, so editing tool_calling_prompt.md
    # invalidates it automatically instead of serving a stale prompt.
    @st.cache_data(show_spinner=False)
    def agent_prompt(mtime: float):
        return agent.load_prompt()

    try:
        sys_prompt, schemas = agent_prompt(os.path.getmtime(agent.PROMPT_MD))
    except SystemExit as e:
        st.error(str(e))
        st.stop()

    tool_names = [t["function"]["name"] for t in schemas]
    st.caption("Tools: " + " · ".join(f"`{n}`" for n in tool_names))

    ga, gb = st.columns([4, 1])
    aq = ga.text_input("Question", key="agent_q", label_visibility="collapsed",
                       placeholder="what does EXT_SOURCE_1 mean, and how does it "
                                   "differ between defaulters and repayers?")
    amodel = gb.selectbox("Model", MODELS, key="agent_model",
                          label_visibility="collapsed")
    ago = st.button("Run", type="primary", key="agent_go")

    st.caption("Try: *what does DAYS_EMPLOYED mean?* · *which occupations default "
               "most?* · *why is accuracy a bad metric here?* (should call nothing)")

    if ago and aq:
        key = api_key()
        if not key:
            st.error("GROQ_API_KEY not set. Add it to a .env file beside this script.")
            st.stop()

        steps = st.container()
        calls = []

        def on_tool(name, args, result):
            calls.append(name)
            with steps:
                shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
                label = shown if len(shown) < 90 else shown[:90] + "…"
                failed = result.startswith(("ERROR", "REJECTED", "SQL ERROR",
                                            "CANNOT ANSWER"))
                icon = "⚠️" if failed else "🔧"
                with st.expander(f"{icon} **{name}** — {label}",
                                 expanded=failed):
                    st.code(result, language="sql" if name == "sql_database" else "text")

        try:
            with st.spinner("Deciding which tools are needed…"):
                answer_text = agent.run(aq, sys_prompt, schemas, amodel, key,
                                        on_tool=on_tool)
            if not calls:
                steps.info("No tool was needed — answered directly.")
            st.markdown(answer_text)
        except SystemExit as e:
            st.error(str(e))


# ================================================================ MCP
with tab_mcp:
    st.caption("The Agent tab reads its tools from a local file. This tab is one layer "
               "out: it is an **MCP client**. It launches `mcp_server.py` as a "
               "subprocess and asks what it can do — tool list, schemas, system prompt "
               "and the dataset traps all arrive over the wire. Add a tool to the "
               "server and it appears here with no change to this file.")

    # Keyed on the server's mtime, so editing mcp_server.py re-handshakes instead
    # of serving a stale tool list.
    @st.cache_data(show_spinner=False)
    def mcp_handshake(mtime: float):
        name, version, tools, res, prompts = mcp_client.describe()
        return (name, version, res, prompts,
                [(t.name, mcp_client.tool_params(t),
                  (t.description or "").strip().splitlines()[0]) for t in tools])

    try:
        with st.spinner("Handshaking with the MCP server…"):
            srv, ver, resources, prompts, mcp_tools = mcp_handshake(
                os.path.getmtime(mcp_client.SERVER))
    except SystemExit as e:
        st.error(f"Could not start the MCP server: {e}")
        st.stop()

    st.caption(f"Connected to **{srv}** v{ver} · "
               + " · ".join(f"`{n}`" for n, _, _ in mcp_tools))
    with st.expander(f"{len(mcp_tools)} tools, {len(resources)} resources, "
                     f"{len(prompts)} prompt — as the server describes them"):
        for n, params, desc in mcp_tools:
            st.markdown(f"**`{n}({', '.join(params)})`** — {desc}")
        st.caption("Resources: " + " · ".join(f"`{u}`" for u in resources)
                   + "   ·   Prompts: " + " · ".join(f"`{p}`" for p in prompts))

    ma, mb = st.columns([4, 1])
    mq = ma.text_input("Question", key="mcp_q", label_visibility="collapsed",
                       placeholder="which education level defaults most, and how does "
                                   "applicant 100002 compare?")
    mmodel = mb.selectbox("Model", MODELS, key="mcp_model",
                          label_visibility="collapsed")
    mgo = st.button("Run", type="primary", key="mcp_go")

    st.caption("Try: *break the default rate down by occupation* · *profile applicant "
               "100002 against the population* · *what does EXT_SOURCE_2 measure?* · "
               "*what interest rate did defaulters pay?* (should refuse)")

    if mgo and mq:
        steps = st.container()
        calls = []

        def on_mcp_tool(name, args, result):
            calls.append(name)
            with steps:
                shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
                label = shown if len(shown) < 90 else shown[:90] + "…"
                failed = result.startswith(("ERROR", "REFUSED", "SQL ERROR",
                                            "CANNOT ANSWER", "Not configured"))
                with st.expander(f"{'⚠️' if failed else '🔌'} **{name}** — {label}",
                                 expanded=failed):
                    st.code(result, language="sql" if name in ("run_sql", "ask_database")
                            else "text")

        try:
            with st.spinner("Asking the MCP server…"):
                answer_text = mcp_client.run(mq, mmodel, on_tool=on_mcp_tool)
            if not calls:
                steps.info("No tool was needed — answered directly.")
            st.markdown(answer_text)
        except SystemExit as e:
            msg = str(e)
            st.error(msg)
            if "rate limit" in msg.lower():
                # Each model meters its own daily budget, so the selector is the
                # fastest way out -- faster than waiting out the window.
                st.info("On Groq's free tier every model has its own **daily** token "
                        "budget. Pick a different model above — it draws on a "
                        "separate bucket — or wait out the window named in the "
                        "message. Note the tool schemas and system prompt cost about "
                        "1.8k tokens on every call, so a multi-step answer is not cheap.")


# ================================================================ ASK
with tab_ask:
    key = api_key()
    if not key:
        st.warning("GROQ_API_KEY not set. Add it to a .env file beside this script.")

    left, right = st.columns([3, 1])
    question = left.text_input(
        "Question",
        placeholder="which occupations have the highest default rate?",
        label_visibility="collapsed",
    )
    model = right.selectbox("Model", MODELS, label_visibility="collapsed")

    o1, o2, _ = st.columns([1, 1, 3])
    explain = o1.checkbox("Explain result", value=True)
    go = o2.button("Ask", type="primary", width="stretch")

    st.caption("Try: *default rate by education* · *do car owners default less?* · "
               "*compare young renters to older homeowners*")

    if go and question and key:
        messages = [
            {"role": "system", "content": nl2sql.SYSTEM_PROMPT + "\n\nSCHEMA:\n" + schema_card()},
            {"role": "user", "content": question},
        ]
        try:
            with st.spinner(f"{model} is writing the SQL…"):
                raw = nl2sql.groq_chat(messages, model, key)

            refusal = nl2sql.CANNOT_ANSWER.match(raw)
            if refusal:
                st.error("**Cannot answer from application_train.**\n\n"
                         + refusal.group(1).strip())
                st.stop()

            sql = nl2sql.clean_sql(raw)
            st.code(sql, language="sql")

            try:
                df = run_sql(sql)
            except Exception as e:                       # let the model repair it
                st.warning(f"SQL failed: {e}\n\nAsking {model} to correct it…")
                messages += [
                    {"role": "assistant", "content": sql},
                    {"role": "user", "content": f"That query failed with SQLite error: {e}. "
                                                f"Return a corrected query. SQL only."},
                ]
                sql = nl2sql.clean_sql(nl2sql.groq_chat(messages, model, key))
                st.code(sql, language="sql")
                df = run_sql(sql)

            st.dataframe(df, width="stretch", hide_index=True)

            # Chart it when the shape is obviously chartable.
            nums = df.select_dtypes("number").columns.tolist()
            cats = [c for c in df.columns if c not in nums]
            if len(df) > 1 and len(df) <= 40 and cats and nums:
                metric = next((c for c in nums if "rate" in c.lower() or "pct" in c.lower()),
                              nums[-1])
                st.altair_chart(bar(df, cats[0], metric, metric.replace("_", " ")),
                                width="stretch")

            if explain and len(df):
                with st.spinner("Interpreting…"):
                    summary = nl2sql.groq_chat([
                        {"role": "system", "content":
                            "You are a credit-risk analyst. In 2-4 sentences, state what this "
                            "result shows. Lead with the finding. Flag small samples or "
                            "confounders. No preamble."},
                        {"role": "user", "content":
                            f"Question: {question}\n\nSQL:\n{sql}\n\n"
                            f"Result:\n{df.head(40).to_string(index=False)}"},
                    ], model, key, temperature=0.3)
                st.info(summary)

            st.caption("Read the SQL before trusting the number — a wrong column choice "
                       "returns a plausible answer, not an error.")

        except SystemExit as e:      # nl2sql guards signal refusal via sys.exit
            st.error(str(e))


# ================================================================ APPLICANT
with tab_cust:
    a, b, c = st.columns([1, 1, 2])
    sk = a.number_input("SK_ID_CURR", min_value=100001, max_value=456255,
                        value=100002, step=1)
    if b.button("Random applicant", width="stretch"):
        sk = int(run_sql("SELECT SK_ID_CURR FROM application_train "
                         "ORDER BY SK_ID_CURR * 2654435761 % 1000003 LIMIT 1").iloc[0, 0])
        st.session_state["sk"] = sk
    sk = st.session_state.get("sk", sk)

    rows = run_sql(f"SELECT * FROM v_application WHERE SK_ID_CURR = {int(sk)}")
    if rows.empty:
        st.warning(f"No applicant with SK_ID_CURR = {int(sk)}")
    else:
        r = rows.iloc[0]
        defaulted = r.TARGET == 1
        st.markdown(
            f"### Applicant {int(r.SK_ID_CURR)} &nbsp; "
            f"<span style='color:{RED if defaulted else GREEN};font-weight:600'>"
            f"{'DEFAULTED' if defaulted else 'REPAID'}</span>",
            unsafe_allow_html=True)

        m = st.columns(5)
        m[0].metric("Age", f"{r.AGE_YEARS:.0f}")
        m[1].metric("Income", f"{r.AMT_INCOME_TOTAL:,.0f}")
        m[2].metric("Loan", f"{r.AMT_CREDIT:,.0f}")
        m[3].metric("Credit / income", f"{r.CREDIT_INCOME_RATIO:.2f}×"
                    if pd.notna(r.CREDIT_INCOME_RATIO) else "—")
        emp = "n/a" if r.EMPLOYED_ANOMALY == 1 else (
            f"{r.YEARS_EMPLOYED:.1f}y" if pd.notna(r.YEARS_EMPLOYED) else "—")
        m[4].metric("Employed", emp)

        # Every Value column is stringified: mixing int and str in one object
        # column makes Arrow serialization fail when Streamlit renders it.
        def kv(pairs):
            return pd.DataFrame({"Field": [k for k, _ in pairs],
                                 "Value": [str(v) for _, v in pairs]})

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Person**")
            st.dataframe(kv([
                ("Gender", r.CODE_GENDER),
                ("Family status", r.NAME_FAMILY_STATUS),
                ("Children", int(r.CNT_CHILDREN)),
                ("Family size", f"{r.CNT_FAM_MEMBERS:.0f}"
                    if pd.notna(r.CNT_FAM_MEMBERS) else "—"),
                ("Education", r.NAME_EDUCATION_TYPE),
                ("Housing", r.NAME_HOUSING_TYPE),
                ("Accompanied by", r.NAME_TYPE_SUITE or "—"),
            ]), hide_index=True, width="stretch")

            st.markdown("**Work**")
            st.dataframe(kv([
                ("Income type", r.NAME_INCOME_TYPE),
                ("Occupation", r.OCCUPATION_TYPE or "not recorded"),
                ("Organization", r.ORGANIZATION_TYPE),
            ]), hide_index=True, width="stretch")
            if r.EMPLOYED_ANOMALY == 1:
                st.caption("⚠ DAYS_EMPLOYED holds the 365243 sentinel — pensioner "
                           "or unemployed, not a real employment length.")

        with d2:
            st.markdown("**External scores**")
            ext = pd.DataFrame({
                "Score": ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"],
                "Value": [r.EXT_SOURCE_1, r.EXT_SOURCE_2, r.EXT_SOURCE_3],
            }).dropna()
            if ext.empty:
                st.caption("All three external scores are missing for this applicant.")
            else:
                st.altair_chart(
                    alt.Chart(ext).mark_bar(height=22, cornerRadiusEnd=2).encode(
                        y=alt.Y("Score:N", title=None),
                        x=alt.X("Value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
                        color=alt.condition(alt.datum.Value < 0.45,
                                            alt.value(RED), alt.value(GREEN)),
                    ).properties(height=110), width="stretch")
                st.caption("Population means — defaulted 0.39–0.41, repaid 0.51–0.52")

            st.markdown("**Risk signals**")
            st.dataframe(kv([
                ("Owns car", r.FLAG_OWN_CAR),
                ("Owns realty", r.FLAG_OWN_REALTY),
                ("Region rating", f"{int(r.REGION_RATING_CLIENT)} (1 best, 3 worst)"),
                ("Social circle defaults",
                 f"{r.DEF_30_CNT_SOCIAL_CIRCLE:.0f} of {r.OBS_30_CNT_SOCIAL_CIRCLE:.0f}"
                 if pd.notna(r.DEF_30_CNT_SOCIAL_CIRCLE) else "—"),
                ("Bureau enquiries (year)",
                 f"{r.AMT_REQ_CREDIT_BUREAU_YEAR:.0f}"
                 if pd.notna(r.AMT_REQ_CREDIT_BUREAU_YEAR) else "—"),
            ]), hide_index=True, width="stretch")

        with st.expander("Where this applicant sits in the population"):
            pct = []
            for col, lab in [
                ("AMT_INCOME_TOTAL", "Annual income"), ("AMT_CREDIT", "Loan amount"),
                ("AGE_YEARS", "Age"), ("CREDIT_INCOME_RATIO", "Credit / income"),
                ("EXT_SOURCE_2", "External score 2"),
            ]:
                v = r[col]
                if pd.isna(v):
                    continue
                p = run_sql(f"SELECT SUM(CASE WHEN \"{col}\" < {v} THEN 1 ELSE 0 END)*100.0"
                            f"/COUNT(\"{col}\") p FROM v_application "
                            f"WHERE \"{col}\" IS NOT NULL").iloc[0, 0]
                pct.append({"Measure": lab, "Percentile": round(p, 1)})
            if pct:
                pdf = pd.DataFrame(pct)
                st.altair_chart(
                    alt.Chart(pdf).mark_bar(height=20, cornerRadiusEnd=2, color=BLUE).encode(
                        y=alt.Y("Measure:N", sort=None, title=None),
                        x=alt.X("Percentile:Q", scale=alt.Scale(domain=[0, 100])),
                    ).properties(height=32 * len(pdf)), width="stretch")

        with st.expander("All non-null columns"):
            nn = rows.iloc[0].dropna()
            st.dataframe(pd.DataFrame({"Column": nn.index, "Value": nn.values.astype(str)}),
                         hide_index=True, width="stretch", height=400)


# ================================================================ EXPLORE
with tab_explore:
    DIMS = {
        "Education": "NAME_EDUCATION_TYPE",
        "Income type": "NAME_INCOME_TYPE",
        "Family status": "NAME_FAMILY_STATUS",
        "Housing type": "NAME_HOUSING_TYPE",
        "Occupation": "OCCUPATION_TYPE",
        "Organization": "ORGANIZATION_TYPE",
        "Contract type": "NAME_CONTRACT_TYPE",
        "Gender": "CODE_GENDER",
        "Owns car": "FLAG_OWN_CAR",
        "Owns realty": "FLAG_OWN_REALTY",
        "Region rating": "REGION_RATING_CLIENT",
        "Weekday applied": "WEEKDAY_APPR_PROCESS_START",
    }
    e1, e2 = st.columns([2, 1])
    pick = e1.selectbox("Break default rate down by", list(DIMS))
    floor = e2.number_input("Minimum group size", 0, 20000, 500, step=100)
    col = DIMS[pick]

    df = run_sql(f"""
        SELECT "{col}" AS category, COUNT(*) AS applicants,
               ROUND(100.0*AVG(TARGET), 2) AS default_rate_pct
        FROM application_train
        GROUP BY 1 HAVING COUNT(*) >= {int(floor)}
        ORDER BY default_rate_pct DESC
    """)
    df["category"] = df["category"].fillna("(not recorded)").astype(str)

    if df.empty:
        st.info("No groups meet that minimum size.")
    else:
        st.altair_chart(bar(df, "category", "default_rate_pct", "default rate %", BLUE),
                        width="stretch")
        st.dataframe(df, width="stretch", hide_index=True)
        st.caption(f"Groups smaller than {int(floor):,} applicants are hidden. "
                   f"Overall rate is {h.rate}%.")

    st.divider()
    st.markdown("**Default rate by age**")
    age = run_sql("""
        SELECT CASE WHEN AGE_YEARS < 25 THEN '20-24' WHEN AGE_YEARS < 30 THEN '25-29'
                    WHEN AGE_YEARS < 35 THEN '30-34' WHEN AGE_YEARS < 40 THEN '35-39'
                    WHEN AGE_YEARS < 45 THEN '40-44' WHEN AGE_YEARS < 50 THEN '45-49'
                    WHEN AGE_YEARS < 55 THEN '50-54' WHEN AGE_YEARS < 60 THEN '55-59'
                    WHEN AGE_YEARS < 65 THEN '60-64' ELSE '65+' END AS age_band,
               COUNT(*) AS applicants,
               ROUND(100.0*AVG(TARGET), 2) AS default_rate_pct
        FROM v_application GROUP BY 1 ORDER BY 1
    """)
    st.altair_chart(
        alt.Chart(age).mark_line(point=True, strokeWidth=2.5, color=BLUE).encode(
            x=alt.X("age_band:N", title="age band"),
            y=alt.Y("default_rate_pct:Q", title="default rate %"),
            tooltip=["age_band", "applicants", "default_rate_pct"],
        ).properties(height=280), width="stretch")


# ================================================================ SQL
with tab_sql:
    st.caption("Runs against a read-only connection — writes fail at the database level.")
    sql = st.text_area(
        "SQL", height=150, label_visibility="collapsed",
        value="SELECT NAME_EDUCATION_TYPE AS education,\n"
              "       COUNT(*) AS applicants,\n"
              "       ROUND(100.0*AVG(TARGET), 2) AS default_rate_pct\n"
              "FROM application_train\nGROUP BY 1\nORDER BY 3 DESC")
    if st.button("Run", type="primary"):
        try:
            out = run_sql(sql)
            st.dataframe(out, width="stretch", hide_index=True)
            st.caption(f"{len(out):,} rows")
            st.download_button("Download CSV", out.to_csv(index=False),
                               "result.csv", "text/csv")
        except Exception as e:
            st.error(f"SQL error: {e}")

    with st.expander("Schema — application_train"):
        st.dataframe(run_sql("SELECT name, type FROM pragma_table_info('application_train')"),
                     hide_index=True, width="stretch", height=380)
    with st.expander("Derived columns in v_application"):
        st.code("""AGE_YEARS              -DAYS_BIRTH / 365.25
YEARS_EMPLOYED         -DAYS_EMPLOYED / 365.25, NULL for the 365243 sentinel
EMPLOYED_ANOMALY       1 when DAYS_EMPLOYED = 365243
YEARS_REGISTERED       -DAYS_REGISTRATION / 365.25
CREDIT_INCOME_RATIO    AMT_CREDIT / AMT_INCOME_TOTAL
ANNUITY_INCOME_RATIO   AMT_ANNUITY / AMT_INCOME_TOTAL
CREDIT_TERM_MONTHS     AMT_CREDIT / AMT_ANNUITY
INCOME_PER_PERSON      AMT_INCOME_TOTAL / CNT_FAM_MEMBERS""", language="text")
