"""Streamlit UI: streaming step trace, pause/resume forms and the finished brief."""
from __future__ import annotations

import json
import uuid
from html import escape

import streamlit as st
from langgraph.types import Command

from src import config, offline
from src.graph import build_graph, pending_interrupt, run_config

st.set_page_config(page_title="Joveo Talent Market Scout", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, label, p, li {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stMarkdown p, .stMarkdown li, input, textarea, button p, label p { font-size: 13px !important; }
h1 { font-size: 18px !important; padding: 0 0 .2rem !important; }
h2, h3 { font-size: 14px !important; padding: .6rem 0 .2rem !important; }
[data-testid="stCaptionContainer"] p { font-size: 11.5px !important; }
.block-container { padding: 2.6rem 1.6rem 2rem; max-width: 1080px; }
.card { border: 1px solid #e2e8f0; border-radius: 8px; padding: .7rem .9rem; background: #fff;
  color: #0f172a; font-size: 13px; margin-bottom: .6rem; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .6rem; }
.kpis .card b { display: block; font-size: 17px; font-weight: 600; margin-top: .15rem; }
.meta { color: #64748b; font-size: 11.5px; }
table.brief { width: 100%; border-collapse: collapse; font-size: 11.5px; }
table.brief th, table.brief td { border-bottom: 1px solid #e2e8f0; padding: .45rem .6rem; text-align: left; }
.pill { border-radius: 99px; padding: 1px 8px; font-size: 11px; font-weight: 600; }
.High { background: #d1fae5; color: #065f46; } .Medium { background: #fef3c7; color: #92400e; }
.Low { background: #e2e8f0; color: #334155; }
.outlook { border-left: 3px solid; }
.Favourable-o { border-color: #059669; background: #ecfdf5; }
.Competitive-o { border-color: #d97706; background: #fffbeb; }
.Hard-o { border-color: #dc2626; background: #fef2f2; }
.pause { border: 1px solid #93c5fd; background: #eff6ff; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_graph():
    """One graph per server process, so checkpoints and the store survive reruns."""
    return build_graph()


graph = get_graph()
ss = st.session_state
ss.setdefault("user_id", uuid.uuid4().hex[:8])
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("trace", [])
ss.setdefault("query", "")


def new_thread() -> None:
    ss.thread_id, ss.trace = str(uuid.uuid4()), []


def preset(text: str) -> None:
    ss.query = text


with st.sidebar:
    st.subheader("Session")
    st.caption(f"Thread {ss.thread_id[:8]} for user {ss.user_id}")
    st.button("New session", on_click=new_thread, width="stretch")
    st.subheader("Remembered preferences")
    saved = graph.store.get(("preferences", ss.user_id), "prefs")
    saved = saved.value if saved else {}
    currencies = [""] + list(config.FX_PER_USD)
    countries = [""] + list(config.COUNTRY_CURRENCY)
    pref_currency = st.selectbox("Currency", currencies, index=currencies.index(saved.get("currency", "")),
                                 format_func=lambda v: v or "Local to the search")
    pref_country = st.selectbox("Default country", countries, index=countries.index(saved.get("country", "")),
                                format_func=lambda v: v.upper() or f"App default ({config.DEFAULT_COUNTRY})")
    if st.button("Save preferences", width="stretch"):
        value = {k: v for k, v in (("currency", pref_currency), ("country", pref_country)) if v}
        graph.store.put(("preferences", ss.user_id), "prefs", value)
        st.success("Saved for new runs in this session.")
    approve_plan = st.toggle("Review the search plan before fetching")
    st.subheader("Try an example")
    st.button("Data Analyst, Bangalore", on_click=preset, args=("Data Analyst, Bangalore",),
              width="stretch")
    st.button("Engineer, Texas", on_click=preset, args=("Engineer, Texas",), width="stretch")
    with st.expander("How the agent works"):
        st.graphviz_chart("""digraph { node [shape=box, fontsize=10, fontname=Helvetica];
          edge [fontsize=9]; intake -> clarify [label="ambiguous"]; intake -> draft_plan [label="clear"];
          clarify -> draft_plan -> review_plan -> plan_and_fetch;
          plan_and_fetch -> plan_and_fetch [label="< 5, retry"];
          plan_and_fetch -> analyze_batch [label="Send x N"]; analyze_batch -> write_brief; }""")

st.title("Talent Market Scout")
st.caption("Describe a hiring need to get a market brief backed by live job ads.")

missing = config.missing_keys()
if missing:
    st.error(f"Add {', '.join(missing)} to your .env file, then restart the app.")

with st.form("request"):
    query = st.text_input("Hiring request", key="query", placeholder="Senior Data Engineer, Pune, hybrid")
    submitted = st.form_submit_button("Scout the market", type="primary", disabled=bool(missing))


def advance(step) -> None:
    """Run until the next pause or the end, showing each node as it finishes."""
    cfg = run_config(ss.thread_id, ss.user_id)
    try:
        with st.status("Scouting", expanded=True) as status:
            for update in graph.stream(step, cfg, stream_mode="updates"):
                for node, delta in update.items():
                    if node == "__interrupt__":
                        continue
                    notes = (delta or {}).get("run_logs", [])
                    line = node.replace("_", " ").capitalize() + (f": {notes[-1]}" if notes else "")
                    ss.trace.append(line)
                    st.write(line)
            status.update(label="Step complete", state="complete")
    except Exception as exc:  # noqa: BLE001
        st.error(f"The run stopped ({type(exc).__name__}). Check your keys and model name, then retry.")
        return
    st.rerun()


if submitted and query.strip():
    new_thread()
    advance({"request": query.strip(), "approve_plan": approve_plan})

cfg = run_config(ss.thread_id, ss.user_id)
snapshot = graph.get_state(cfg)
payload = pending_interrupt(graph, cfg) if snapshot.next else None

if ss.trace:
    with st.expander("Execution trace"):
        for line in ss.trace:
            st.caption(line)

if payload and payload["type"] == "clarification":
    items = "".join(f"<li>{escape(q)}</li>" for q in payload["questions"])
    st.markdown(f'<div class="card pause"><b>Clarification required</b><ol>{items}</ol>'
                f'<span class="meta">{escape(payload["hint"])}</span></div>', unsafe_allow_html=True)
    with st.form(f"clarify-{ss.thread_id}"):
        answer = st.text_area("Your answers", placeholder="Software engineer, mid-level, Austin")
        if st.form_submit_button("Resume scout", type="primary"):
            if answer.strip():
                advance(Command(resume=answer.strip()))
            else:
                st.warning("Type an answer to continue.")
elif payload and payload["type"] == "plan_review":
    plan = payload["plan"]
    with st.form(f"plan-{ss.thread_id}"):
        st.subheader("Review the search plan")
        titles = st.text_input("Job titles, comma separated", ", ".join(plan["title_variants"]))
        location = st.text_input("Location (blank for country-wide)", plan["location"])
        days = st.number_input("Posted within days", 1, 180, plan["max_days_old"])
        if st.form_submit_button("Approve and fetch", type="primary"):
            advance(Command(resume={"title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                                    "location": location.strip(), "max_days_old": int(days)}))


def render_brief(data: dict, markdown: str) -> None:
    market, pay, rec = data["market"], data["market"]["salary"], data["recommendations"]
    median = f"{pay['currency']} {pay['median']:,}" if pay["median"] is not None else "Not disclosed"
    kpis = [("Matching ads on Adzuna", f"{market['matching_ads_reported']:,}"),
            ("Median annual pay", median), ("Pay disclosure", f"{pay['disclosed_pct']}%"),
            ("Hiring outlook", data["hiring_outlook"])]
    st.markdown('<div class="kpis">' + "".join(
        f'<div class="card"><span class="meta">{escape(k)}</span><b>{escape(v)}</b></div>'
        for k, v in kpis) + "</div>", unsafe_allow_html=True)
    st.markdown(f'<div class="card outlook {data["hiring_outlook"].split()[0]}-o"><b>{escape(data["hiring_outlook"])}'
                f'</b> {escape(data["outlook_reason"])}</div>', unsafe_allow_html=True)
    st.subheader("Summary")
    st.markdown(f'<div class="card">{escape(data["summary"])}<br><span class="meta">'
                f'{market["postings_analysed"]} postings analysed</span></div>', unsafe_allow_html=True)
    st.subheader("Insights")
    rows = "".join(f'<tr><td>{escape(i["finding"])}</td><td><span class="pill {i["confidence"]}">'
                   f'{i["confidence"]}</span></td><td>{i["supporting_postings"]}</td></tr>'
                   for i in data["insights"])
    st.markdown(f'<div class="card"><table class="brief"><tr><th>Finding</th><th>Confidence</th>'
                f'<th>Postings</th></tr>{rows}</table></div>', unsafe_allow_html=True)
    st.subheader("Job description recommendations")
    st.markdown(f'<div class="card"><b>{escape(rec["suggested_title"])}</b><br>{escape(rec["salary_band"])}<br>'
                f'<span class="meta">Lead with: {escape(", ".join(rec["top_skills"]) or "none")}</span></div>',
                unsafe_allow_html=True)
    with st.expander("Run notes"):
        st.json(data["run_notes"])
    with st.expander("Source postings"):
        st.dataframe(data["sources"], column_config={"url": st.column_config.LinkColumn("Ad")},
                     hide_index=True, width="stretch")
    left, right, _ = st.columns([1, 1, 3])
    left.download_button("Download JSON", json.dumps(data, indent=2), "brief.json", "application/json")
    right.download_button("Download Markdown", markdown, "brief.md", "text/markdown")
    st.markdown("[Jobs by Adzuna](https://www.adzuna.co.uk)")


if not snapshot.next and snapshot.values.get("final_brief_json"):
    if snapshot.values["final_brief_json"]["run_notes"]["data_source"] == offline.BANNER:
        st.warning(offline.BANNER)
    render_brief(snapshot.values["final_brief_json"], snapshot.values["final_brief_md"])
