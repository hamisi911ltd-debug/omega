import streamlit as st
import json
from io import StringIO

import pandas as pd

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

from core_logic import (
    extract_and_verify_data,
    ai_parse_document,
    stream_reasoning,
    ToolCallLog,
    detect_document_meta,
    check_ollama_health,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    layout="wide",
    page_title="Business Document Engine",
    page_icon="📊",
    initial_sidebar_state="expanded",
)

st.title("Sharp Internal Business Document Engine")
st.caption("Any document · Any language · Any format — local AI, fully offline")

# ── Session state ─────────────────────────────────────────────────────────────
DEFAULTS = {
    "chat_history":   [],
    "payload":        None,
    "human_readable": None,
    "reasoning":      None,
    "tool_log":       None,
    "doc_meta":       None,
    "doc_language":   None,
    "last_file_hash": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")

    OLLAMA_MODEL = st.selectbox(
        "LLM Model",
        ["llama3.2", "llama3", "phi3", "mistral", "gemma2", "qwen2.5"],
        index=0,
        help="Must be pulled: `ollama pull <model>`",
    )

    if st.button("Test Ollama Connection", use_container_width=True):
        with st.spinner("Checking…"):
            h = check_ollama_health(OLLAMA_MODEL)
        if h["ok"]:
            st.success(h["message"])
        else:
            st.error(h["message"])
        if h.get("pulled"):
            st.info("Pulled models:\n" + "\n".join(f"• {m}" for m in h["pulled"]))

    st.divider()
    st.markdown("**Quick start:**")
    st.code("ollama serve\nollama pull llama3.2", language="bash")
    st.divider()
    st.markdown("**Accepts:**")
    st.markdown("`txt` `csv` `json` `md` `log` `py` `js` `ts` `sql`")
    st.markdown("**Any human language** supported.")
    if not PLOTLY_AVAILABLE:
        st.divider()
        st.warning("For charts install Plotly:\n`pip install plotly`")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload any business document — transcript, CSV, JSON, code, log, email — any language",
    type=["txt", "log", "json", "md", "csv", "py", "js", "ts", "jsx", "tsx", "sql"],
    help="For unsupported extensions rename to .txt",
)

if not uploaded_file:
    st.info("Upload a document above to begin the three-phase analysis.")
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Phase 1 — Context Reasoning**\n\nLLM streams its step-by-step thinking: document type, language, metrics, anomalies, and stakeholder insights — before touching a single field.")
    c2.markdown("**Phase 2 — Structured Extraction**\n\nEvery extraction runs as a named tool call. Inputs and results are logged and displayed. Falls back to regex if Ollama is offline.")
    c3.markdown("**Phase 3 — Verified Payload**\n\nFinancial math is independently verified. Plotly waterfall + composition charts. Fully offline streaming chatbot for follow-up Q&A.")
    st.markdown("---")
    st.markdown("""
| Format | Examples | Notes |
|---|---|---|
| **Text / Transcripts** | `.txt` `.md` | Any human language |
| **CSV / Tabular** | `.csv` | Auto-previewed + auto-charted |
| **JSON** | `.json` | Natively parsed |
| **Log files** | `.log` | Events, errors, timestamps |
| **Source code** | `.py` `.js` `.sql` `.ts` | Business logic & metrics extracted |
""")
    st.stop()

# ── Processing ────────────────────────────────────────────────────────────────
raw_content = uploaded_file.read().decode("utf-8", errors="replace")
file_hash   = hash(raw_content[:4000] + uploaded_file.name)
is_new_file = st.session_state.last_file_hash != file_hash

if is_new_file:
    doc_meta = detect_document_meta(raw_content, uploaded_file.name)
    st.session_state.update({
        "doc_meta":       doc_meta,
        "last_file_hash": file_hash,
        "chat_history":   [],
        "payload":        None,
        "reasoning":      None,
        "tool_log":       None,
        "doc_language":   None,
        "human_readable": None,
    })

doc_meta = st.session_state.doc_meta

# ── Document meta badges ──────────────────────────────────────────────────────
st.markdown("---")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Format",   doc_meta["format"].upper())
m2.metric("Size",     f"{len(raw_content):,} chars")
m3.metric("Lines",    f"{raw_content.count(chr(10)):,}")
m4.metric("Language", st.session_state.doc_language or "Detecting…")

# CSV raw preview (always shown)
if doc_meta["format"] == "csv":
    with st.expander("CSV Data Preview", expanded=False):
        try:
            df_preview = pd.read_csv(StringIO(raw_content))
            st.dataframe(df_preview.head(50), use_container_width=True)
            st.caption(f"{len(df_preview):,} rows × {len(df_preview.columns)} columns")
        except Exception as e:
            st.caption(f"CSV parse error: {e}")

# ── PHASE 1: Context Reasoning ────────────────────────────────────────────────
st.markdown("---")
st.subheader("Phase 1 — Context Reasoning")

if is_new_file:
    if OLLAMA_AVAILABLE:
        try:
            with st.expander("Live LLM Reasoning Stream", expanded=True):
                full_reasoning = st.write_stream(
                    stream_reasoning(raw_content, OLLAMA_MODEL, doc_meta)
                )
            st.session_state.reasoning = full_reasoning
        except Exception as e:
            err = str(e)
            st.session_state.reasoning = None
            if "not found" in err.lower() or "pull" in err.lower():
                st.error(f"Model `{OLLAMA_MODEL}` not pulled.\nRun: `ollama pull {OLLAMA_MODEL}`")
            elif "connect" in err.lower() or "refused" in err.lower():
                st.error("Cannot reach Ollama. Run: `ollama serve`")
            else:
                st.warning(f"Reasoning phase skipped: {err}")
    else:
        st.info("Install the Ollama package for AI reasoning: `pip install ollama`")
else:
    with st.expander("Context Reasoning", expanded=False):
        if st.session_state.reasoning:
            st.markdown(st.session_state.reasoning)
        else:
            st.caption("Reasoning unavailable for this document.")

# ── PHASE 2: Structured Extraction ───────────────────────────────────────────
st.markdown("---")
st.subheader("Phase 2 — Structured Extraction")

if is_new_file:
    log = ToolCallLog()
    if OLLAMA_AVAILABLE:
        with st.spinner(f"Structured extraction via {OLLAMA_MODEL}…"):
            try:
                result = ai_parse_document(
                    raw_content, OLLAMA_MODEL, tool_log=log, doc_meta=doc_meta
                )
                st.session_state.human_readable = result["readable"]
                st.session_state.doc_language   = result.get("doc_language", "Unknown")
                st.session_state.payload        = result["payload"]
                st.success(
                    f"Extraction complete · Language: **{st.session_state.doc_language}** "
                    f"· {len(log.calls)} tool calls"
                )
            except Exception as e:
                err = str(e)
                if "not found" in err.lower() or "pull" in err.lower():
                    st.error(f"Model `{OLLAMA_MODEL}` not pulled. Run: `ollama pull {OLLAMA_MODEL}`")
                else:
                    st.warning(f"AI extraction failed ({err}) — using regex fallback.")
                st.session_state.human_readable = None
                st.session_state.doc_language   = "Unknown (regex fallback)"
                st.session_state.payload        = extract_and_verify_data(raw_content, tool_log=log)
    else:
        st.warning("Ollama not installed — regex extraction only (limited accuracy).")
        st.session_state.payload = extract_and_verify_data(raw_content, tool_log=log)
        st.session_state.doc_language = "Unknown"
    st.session_state.tool_log = log.calls

# Tool Results Panel
if st.session_state.tool_log:
    calls    = st.session_state.tool_log
    ok_cnt   = sum(1 for c in calls if c["status"] == "ok")
    warn_cnt = sum(1 for c in calls if c["status"] == "warn")
    miss_cnt = sum(1 for c in calls if c["status"] == "not_found")

    with st.expander(
        f"Tool Results — {len(calls)} calls · ✅ {ok_cnt} · ⚠️ {warn_cnt} · 🔴 {miss_cnt}",
        expanded=is_new_file,
    ):
        for call in calls:
            icon = {"ok": "✅", "warn": "⚠️", "not_found": "🔴"}.get(call["status"], "⬜")
            with st.container(border=True):
                h1, h2 = st.columns([5, 1])
                h1.markdown(f"{icon} **`{call['tool']}`**")
                h2.caption(call.get("ts", ""))
                ca, cb = st.columns(2)
                with ca:
                    st.caption("Inputs")
                    st.json(call["inputs"], expanded=False)
                with cb:
                    st.caption("Result")
                    rv = call["result"]
                    if isinstance(rv, dict):
                        st.json(rv, expanded=False)
                    else:
                        st.code(str(rv)[:300])

if st.session_state.human_readable:
    with st.expander("Document Summary (AI)", expanded=False):
        st.markdown(st.session_state.human_readable)

# ── PHASE 3: Verified Payload ─────────────────────────────────────────────────
payload = st.session_state.payload

if not payload:
    st.stop()

st.markdown("---")
st.subheader("Phase 3 — Verified Payload")

col_viz, col_chat = st.columns([1, 1])

# ── LEFT: Visualizer ──────────────────────────────────────────────────────────
with col_viz:
    st.header("Sharp System Visualizer")
    currency = payload.get("currency", "USD")
    m        = payload["metrics"]
    gross    = round(m["orders"] * m["aov"], 2)

    tab_names = ["Financial Audit", "Integration Actions", "Raw Assets"]
    if doc_meta["format"] == "csv":
        tab_names.append("CSV Explorer")
    tabs = st.tabs(tab_names)

    # ── Financial Audit ───────────────────────────────────────────────────────
    with tabs[0]:
        r1, r2, r3 = st.columns(3)
        r1.metric("Orders",         f"{m['orders']:,}")
        r2.metric("AOV",            f"{currency} {m['aov']:,.2f}")
        r3.metric("Discount Cost",  f"{currency} {m['discount_cost']:,.2f}")

        if m["math_anomaly_detected"]:
            st.error(
                f"Math anomaly detected! "
                f"Reported: {currency} {m['reported_revenue']:,.2f} · "
                f"Calculated: {currency} {m['calculated_revenue']:,.2f} · "
                f"Diff: {currency} {abs(m['calculated_revenue'] - m['reported_revenue']):,.2f}"
            )
        else:
            st.success(f"Net Revenue: **{currency} {m['calculated_revenue']:,.2f}** · Math verified ✓")

        if PLOTLY_AVAILABLE and (m["orders"] > 0 or m["aov"] > 0 or m["net_revenue"] > 0):
            # Waterfall chart
            fig_wf = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "total"],
                x=["Gross Revenue", "Discount Cost", "Net Revenue"],
                y=[gross, -m["discount_cost"], 0],
                text=[
                    f"{currency} {gross:,.2f}",
                    f"−{currency} {m['discount_cost']:,.2f}",
                    f"{currency} {m['calculated_revenue']:,.2f}",
                ],
                textposition="outside",
                increasing={"marker": {"color": "#2ecc71"}},
                decreasing={"marker": {"color": "#e74c3c"}},
                totals={"marker":    {"color": "#3498db"}},
                connector={"line":   {"color": "#555555", "width": 1.5}},
            ))
            fig_wf.update_layout(
                title_text="Revenue Waterfall",
                showlegend=False,
                height=370,
                margin=dict(l=10, r=10, t=42, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title=f"Amount ({currency})",
            )
            st.plotly_chart(fig_wf, use_container_width=True)

            # Donut composition chart (only when discount exists)
            if m["discount_cost"] > 0:
                fig_pie = go.Figure(go.Pie(
                    labels=["Net Revenue", "Discount Cost"],
                    values=[max(m["calculated_revenue"], 0), m["discount_cost"]],
                    hole=0.55,
                    marker=dict(colors=["#2ecc71", "#e74c3c"]),
                    textinfo="label+percent",
                ))
                fig_pie.update_layout(
                    title_text="Revenue Composition",
                    height=280,
                    margin=dict(l=10, r=10, t=42, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    showlegend=True,
                )
                st.plotly_chart(fig_pie, use_container_width=True)
        else:
            df_wf = pd.DataFrame({
                "Line Item": ["Gross Revenue (Orders × AOV)", "Discount Cost", "Net Revenue"],
                f"Value ({currency})": [gross, -m["discount_cost"], m["calculated_revenue"]],
            })
            st.dataframe(df_wf, use_container_width=True, hide_index=True)

    # ── Integration Actions ───────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("Shopify & Messaging Audit")
        if not payload["actions_taken"]:
            st.info("No actions detected in document.")
        for action in payload["actions_taken"]:
            if action.startswith(("MODIFIED", "SENT", "ACTION")):
                st.warning(action)
            else:
                st.info(action)

    # ── Raw Assets ────────────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("Extracted Email Copy")
        st.code(payload["extracted_copy"]["email"], language="markdown")
        st.subheader("Extracted SMS Copy")
        st.code(payload["extracted_copy"]["sms"], language="markdown")
        st.subheader("Full Structured JSON Payload")
        st.json(payload)

    # ── CSV Explorer (conditional) ────────────────────────────────────────────
    if doc_meta["format"] == "csv" and len(tabs) > 3:
        with tabs[3]:
            try:
                df_full = pd.read_csv(StringIO(raw_content))
                st.dataframe(df_full, use_container_width=True)
                st.caption(f"{len(df_full):,} rows × {len(df_full.columns)} columns")

                num_cols = df_full.select_dtypes(include="number").columns.tolist()
                if PLOTLY_AVAILABLE and num_cols:
                    chosen = st.selectbox("Chart a column", num_cols, key="csv_chart_col")
                    fig_bar = go.Figure(go.Bar(
                        x=df_full.index,
                        y=df_full[chosen],
                        name=chosen,
                        marker_color="#3498db",
                    ))
                    fig_bar.update_layout(
                        title_text=chosen,
                        height=320,
                        margin=dict(l=10, r=10, t=42, b=10),
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
            except Exception as e:
                st.caption(f"CSV visualization error: {e}")

# ── RIGHT: Chatbot ────────────────────────────────────────────────────────────
with col_chat:
    st.header("Local Presentation Chatbot")

    if not OLLAMA_AVAILABLE:
        st.error("Install Ollama: `pip install ollama` then `ollama serve`")
        st.stop()

    st.caption(f"Model: **{OLLAMA_MODEL}** · Streaming · Fully offline")

    if st.button("Generate Executive Summary", type="primary", use_container_width=True):
        sys_exec = (
            "You are a corporate report formatter. Convert the verified JSON payload "
            "into a structured executive summary with these sections:\n"
            "**Overview** | **Financial Highlights** | **Actions Taken** | **Key Takeaways**\n"
            "Use the pre-verified figures exactly — do NOT recalculate."
        )
        user_exec = f"Format this into an executive report:\n\n{json.dumps(payload, indent=2)}"

        with st.chat_message("assistant"):
            try:
                def _stream_exec():
                    for chunk in ollama.chat(
                        model=OLLAMA_MODEL,
                        messages=[
                            {"role": "system", "content": sys_exec},
                            {"role": "user",   "content": user_exec},
                        ],
                        stream=True,
                        options={"temperature": 0.4},
                    ):
                        yield chunk["message"]["content"]

                summary = st.write_stream(_stream_exec())
                st.session_state.chat_history.append({"role": "assistant", "content": summary})
            except Exception as e:
                st.error(f"Ollama error: {e}")

    st.markdown("---")
    st.subheader("Ask follow-up questions")
    st.caption("Ask in any language — the model will match your language.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about the data…")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        sys_chat = (
            "You are a business analyst assistant. "
            "The JSON below is the verified, pre-calculated business data extracted from the document. "
            "Answer the user's question using ONLY this data — do not invent numbers. "
            "If the user writes in a non-English language, reply in that same language.\n\n"
            f"{json.dumps(payload, indent=2)}"
        )
        messages_for_llm = [{"role": "system", "content": sys_chat}] + st.session_state.chat_history

        with st.chat_message("assistant"):
            try:
                def _stream_chat():
                    for chunk in ollama.chat(
                        model=OLLAMA_MODEL,
                        messages=messages_for_llm,
                        stream=True,
                        options={"temperature": 0.5},
                    ):
                        yield chunk["message"]["content"]

                reply = st.write_stream(_stream_chat())
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.error(f"Ollama error: {e}")
