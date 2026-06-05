import re
import json
import time
from io import StringIO
from typing import Optional, Generator

import pandas as pd


# ─── Tool Call Logger ─────────────────────────────────────────────────────────

class ToolCallLog:
    def __init__(self):
        self.calls = []

    def log(self, tool_name: str, inputs: dict, result, status: str = "ok"):
        self.calls.append({
            "tool":   tool_name,
            "inputs": inputs,
            "result": result,
            "status": status,
            "ts":     time.strftime("%H:%M:%S"),
        })


# ─── Ollama Health ────────────────────────────────────────────────────────────

def check_ollama_health(model: str) -> dict:
    """Test Ollama connectivity and model availability."""
    try:
        import ollama
        resp = ollama.list()
        models_raw = resp.models if hasattr(resp, "models") else resp.get("models", [])

        def _name(m):
            if hasattr(m, "model"): return m.model
            if hasattr(m, "name"):  return m.name
            return m.get("model", m.get("name", "")) if isinstance(m, dict) else ""

        pulled = [_name(m) for m in models_raw if _name(m)]
        available = any(p.split(":")[0] == model.split(":")[0] for p in pulled)

        if not pulled:
            return {"ok": False, "message": "Ollama running but no models pulled.\nRun: `ollama pull llama3.2`", "pulled": []}
        if available:
            return {"ok": True,  "message": f"Ollama connected. Model `{model}` is ready.", "pulled": pulled}
        return {"ok": False, "message": f"Model `{model}` not pulled.\nAvailable: {', '.join(pulled)}\nRun: `ollama pull {model}`", "pulled": pulled}
    except Exception as e:
        return {"ok": False, "message": f"Cannot reach Ollama: {e}\n\nMake sure `ollama serve` is running.", "pulled": []}


# ─── Document Metadata Detection ─────────────────────────────────────────────

def detect_document_meta(raw_text: str, filename: str = "") -> dict:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    code_exts = {"py", "js", "ts", "jsx", "tsx", "java", "cpp", "c", "go", "rs", "rb", "php", "swift", "kt"}

    if ext == "csv":
        fmt = "csv"
    elif ext == "json":
        fmt = "json"
    elif ext == "sql":
        fmt = "sql"
    elif ext in code_exts:
        fmt = f"code/{ext}"
    elif ext == "log":
        fmt = "log"
    elif ext == "md":
        fmt = "markdown"
    else:
        stripped = raw_text.strip()
        if stripped.startswith(("{", "[")):
            fmt = "json"
        elif stripped.count(",") > stripped.count("\n") * 1.5 and "\n" in stripped:
            fmt = "csv"
        else:
            fmt = "text"

    non_ascii = sum(1 for c in raw_text[:3000] if ord(c) > 127)
    lang_hint = "non-english" if non_ascii / max(len(raw_text[:3000]), 1) > 0.04 else "english"

    return {"format": fmt, "language_hint": lang_hint, "filename": filename}


# ─── Format Helpers ───────────────────────────────────────────────────────────

def parse_csv_preview(raw_text: str) -> str:
    try:
        df = pd.read_csv(StringIO(raw_text))
        parts = [
            f"CSV: {len(df)} rows × {len(df.columns)} columns.",
            f"Columns: {', '.join(df.columns.tolist())}",
            "",
            "First 5 rows:",
            df.head(5).to_string(index=False),
        ]
        nums = df.select_dtypes(include="number")
        if not nums.empty:
            parts += ["", "Numeric summary:", nums.describe().round(2).to_string()]
        return "\n".join(parts)
    except Exception:
        return raw_text[:5000]


def parse_json_preview(raw_text: str) -> str:
    try:
        return json.dumps(json.loads(raw_text), indent=2)[:5000]
    except Exception:
        return raw_text[:5000]


def _doc_input(raw_text: str, doc_meta: dict) -> str:
    fmt = doc_meta.get("format", "text")
    if fmt == "csv":
        return parse_csv_preview(raw_text)
    if fmt == "json":
        return parse_json_preview(raw_text)
    return raw_text[:6000]


# ─── Phase 1: Context Reasoning (streaming generator) ────────────────────────

def stream_reasoning(raw_text: str, model: str, doc_meta: dict) -> Generator[str, None, None]:
    """
    Yields reasoning text chunks for st.write_stream.
    LLM thinks through the document before any structured extraction.
    """
    import ollama

    fmt = doc_meta.get("format", "text")
    lang_note = (
        "IMPORTANT: The document may not be in English. "
        "Translate key content in your reasoning and always respond in English."
        if doc_meta.get("language_hint") == "non-english" else ""
    )

    system_prompt = (
        f"You are a senior business intelligence analyst. Document format: **{fmt}**. {lang_note}\n\n"
        "Reason through this document step-by-step BEFORE any extraction:\n\n"
        "1. **Document type & language** — What kind of document is this? What human language or format?\n"
        "2. **Business metrics** — What KPIs, financial figures, or operational data are present?\n"
        "3. **Events & actions** — What happened, was triggered, sent, or modified?\n"
        "4. **Anomalies & flags** — Any math errors, inconsistencies, or data quality issues?\n"
        "5. **Stakeholder insights** — Top 2–3 takeaways for a business decision-maker.\n\n"
        "Use **markdown** headers for each section. Be precise and analytical."
    )

    for chunk in ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Reason through this document:\n\n{_doc_input(raw_text, doc_meta)}"},
        ],
        stream=True,
        options={"temperature": 0.3},
    ):
        yield chunk["message"]["content"]


# ─── Phase 2: Structured Extraction ──────────────────────────────────────────

def _safe_json_extract(content: str) -> dict:
    content = re.sub(r"^```[a-z]*\n?", "", content.strip(), flags=re.IGNORECASE)
    content = re.sub(r"\n?```$", "", content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    match = re.search(r'\{.*\}', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Cannot parse JSON from LLM output. First 300 chars: {content[:300]}")


def ai_parse_document(
    raw_text:  str,
    model:     str                   = "llama3.2",
    tool_log:  Optional[ToolCallLog] = None,
    doc_meta:  Optional[dict]        = None,
) -> dict:
    """
    Phase 2 — Structured LLM extraction with low temperature for accuracy.
    Returns {"readable": str, "doc_language": str, "payload": dict}
    """
    import ollama

    doc_meta = doc_meta or {"format": "text"}
    fmt      = doc_meta.get("format", "text")

    fmt_notes = {
        "csv":      "This is CSV/tabular data. Sum/average numeric columns where relevant.",
        "json":     "This is a JSON data file. Traverse the structure to find business fields.",
        "sql":      "This is SQL. Look for revenue figures, transaction counts in query results or comments.",
        "log":      "This is a log file. Extract metrics from log lines; detect error events.",
        "markdown": "This is a Markdown document.",
    }
    fmt_note = fmt_notes.get(fmt, "")
    if fmt.startswith("code/"):
        lang = fmt.split("/")[1]
        fmt_note = f"This is {lang} source code. Extract business metrics from comments, string literals, and data values."
    if not fmt_note:
        fmt_note = "The document may be in ANY human language — extract business data regardless."

    system_prompt = (
        f"You are a business document parsing engine. {fmt_note}\n"
        "Extract ALL business metrics from this document regardless of its language or format.\n"
        "Return ONLY a single valid JSON object — no markdown fences, no commentary:\n"
        "{\n"
        '  "readable": "<2–4 sentence plain-English summary of the document>",\n'
        '  "document_language": "<detected human language, e.g. English/Spanish/French, or Data/Code>",\n'
        '  "currency": "<ISO currency code detected, default USD>",\n'
        '  "orders": <integer total order/transaction count, 0 if absent>,\n'
        '  "aov": <float average order value in base currency, 0.0 if absent>,\n'
        '  "discount_cost": <float total discount/promo amount, 0.0 if absent>,\n'
        '  "net_revenue": <float total net revenue or sales, 0.0 if absent>,\n'
        '  "email_body": "<extracted email copy, or empty string>",\n'
        '  "sms_body": "<extracted SMS/text copy, or empty string>",\n'
        '  "shopify_triggered": <true if Shopify was modified/updated, else false>,\n'
        '  "messaging_triggered": <true if any message/campaign was dispatched, else false>,\n'
        '  "extra_actions": ["<any other notable business events or actions>"]\n'
        "}"
    )

    t0   = time.time()
    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Parse this document:\n\n{_doc_input(raw_text, doc_meta)}"},
        ],
        options={"temperature": 0.1},
    )
    elapsed = round(time.time() - t0, 2)

    data = _safe_json_extract(resp["message"]["content"])

    if tool_log:
        tool_log.log(
            "ai_structured_extraction",
            {"model": model, "format": fmt, "doc_chars": len(raw_text), "elapsed_s": elapsed},
            {k: v for k, v in data.items() if k != "readable"},
        )

    orders_val   = int(float(data.get("orders",        0)   or 0))
    aov_val      = float(data.get("aov",           0.0) or 0.0)
    discount_val = float(data.get("discount_cost", 0.0) or 0.0)
    reported_rev = float(data.get("net_revenue",   0.0) or 0.0)
    calculated   = round((orders_val * aov_val) - discount_val, 2)
    math_error   = reported_rev > 0.01 and abs(calculated - reported_rev) > 0.01

    if tool_log:
        tool_log.log(
            "verify_financial_math",
            {"orders": orders_val, "aov": aov_val, "discount": discount_val, "reported_revenue": reported_rev},
            {"calculated_revenue": calculated, "anomaly_detected": math_error},
            "warn" if math_error else "ok",
        )

    actions = []
    if data.get("shopify_triggered"):
        actions.append("MODIFIED: Shopify coupon code / inventory was altered.")
    else:
        actions.append("NO ACTION: Shopify remains untouched.")

    if data.get("messaging_triggered"):
        actions.append("SENT: Marketing blast was actively dispatched.")
    else:
        actions.append("NO ACTION: No messaging channels were triggered.")

    for extra in data.get("extra_actions", []):
        if extra:
            actions.append(f"ACTION: {extra}")

    if tool_log:
        tool_log.log("detect_shopify_trigger",   {"source": "ai_extraction"}, bool(data.get("shopify_triggered")))
        tool_log.log("detect_messaging_trigger", {"source": "ai_extraction"}, bool(data.get("messaging_triggered")))

    return {
        "readable":     data.get("readable", "No summary generated."),
        "doc_language": data.get("document_language", "Unknown"),
        "payload": {
            "currency": data.get("currency", "USD"),
            "metrics": {
                "orders":                orders_val,
                "aov":                   aov_val,
                "discount_cost":         discount_val,
                "reported_revenue":      reported_rev,
                "calculated_revenue":    calculated,
                "math_anomaly_detected": math_error,
            },
            "actions_taken":  actions,
            "extracted_copy": {
                "email": data.get("email_body") or "Not found in document.",
                "sms":   data.get("sms_body")   or "Not found in document.",
            },
        },
    }


# ─── Regex Fallback ───────────────────────────────────────────────────────────

def extract_and_verify_data(raw_text: str, tool_log: Optional[ToolCallLog] = None) -> dict:
    """Regex + native format fallback — used when Ollama is unavailable."""

    # Native JSON array detection
    stripped = raw_text.strip()
    native_orders, native_aov = 0, 0.0
    if stripped.startswith(("[", "{")):
        try:
            data = json.loads(stripped)
            rows = data if isinstance(data, list) else [data]
            df   = pd.DataFrame(rows)
            col  = {c.lower(): c for c in df.columns}
            if "orders" in col:
                native_orders = int(df[col["orders"]].sum())
            if "aov" in col:
                native_aov = float(df[col["aov"]].mean())
            if tool_log:
                tool_log.log("native_json_parse", {"rows": len(df), "cols": list(df.columns)}, {"orders": native_orders, "aov": native_aov})
        except Exception:
            pass

    # CSV numeric column detection
    if "," in raw_text and "\n" in raw_text:
        try:
            df = pd.read_csv(StringIO(raw_text))
            col = {c.lower(): c for c in df.columns}
            if not native_orders and "orders" in col:
                native_orders = int(df[col["orders"]].sum())
            if not native_aov and "aov" in col:
                native_aov = float(df[col["aov"]].mean())
            if tool_log:
                tool_log.log("native_csv_parse", {"rows": len(df), "cols": list(df.columns)}, {"orders": native_orders, "aov": native_aov})
        except Exception:
            pass

    orders_m  = re.search(r'(?:orders|order_count|transactions)["\s:,]+(\d+)',      raw_text, re.IGNORECASE)
    aov_m     = re.search(r'(?:aov|average_order_value|avg_order)["\s:,]+([\d.]+)', raw_text, re.IGNORECASE)
    disc_m    = re.search(r'(?:discount_cost|promo_cost|discount)["\s:,]+([\d.]+)', raw_text, re.IGNORECASE)
    rev_m     = re.search(r'(?:net_revenue|revenue|total_revenue|sales)["\s:,]+([\d.]+)', raw_text, re.IGNORECASE)

    orders_val   = native_orders or (int(orders_m.group(1))   if orders_m else 0)
    aov_val      = native_aov    or (float(aov_m.group(1))    if aov_m    else 0.0)
    discount_val = float(disc_m.group(1)) if disc_m else 0.0
    reported_rev = float(rev_m.group(1))  if rev_m  else 0.0

    if tool_log:
        tool_log.log("regex_orders",   {"pattern": "orders|order_count|transactions"}, orders_val,   "ok" if (orders_m or native_orders)  else "not_found")
        tool_log.log("regex_aov",      {"pattern": "aov|average_order_value"},         aov_val,      "ok" if (aov_m or native_aov)        else "not_found")
        tool_log.log("regex_discount", {"pattern": "discount_cost|promo_cost"},        discount_val, "ok" if disc_m else "not_found")
        tool_log.log("regex_revenue",  {"pattern": "net_revenue|revenue|sales"},       reported_rev, "ok" if rev_m  else "not_found")

    calculated = round((orders_val * aov_val) - discount_val, 2)
    math_error = reported_rev > 0.01 and abs(calculated - reported_rev) > 0.01

    if tool_log:
        tool_log.log(
            "verify_financial_math",
            {"orders": orders_val, "aov": aov_val, "discount": discount_val, "reported": reported_rev},
            {"calculated": calculated, "anomaly": math_error},
            "warn" if math_error else "ok",
        )

    shopify_kws   = ["shopify.update", "shopify_modified", "activate_code"]
    messaging_kws = ["klaviyo.send", "sms.send", "dispatch_campaign", "campaign_sent"]
    shopify_hit   = any(k in raw_text.lower() for k in shopify_kws)
    messaging_hit = any(k in raw_text.lower() for k in messaging_kws)

    if tool_log:
        tool_log.log("detect_shopify",   {"keywords": shopify_kws},   shopify_hit)
        tool_log.log("detect_messaging", {"keywords": messaging_kws}, messaging_hit)

    email_m = re.search(r'(?:email_body|email_copy)["\s:]+["\'](.+?)["\']', raw_text, re.DOTALL | re.IGNORECASE)
    sms_m   = re.search(r'(?:sms_body|sms_copy)["\s:]+["\'](.+?)["\']',    raw_text, re.DOTALL | re.IGNORECASE)
    email_v = email_m.group(1).strip() if email_m else "Not found in document."
    sms_v   = sms_m.group(1).strip()   if sms_m   else "Not found in document."

    if tool_log:
        tool_log.log("regex_email", {"pattern": "email_body|email_copy"}, (email_v[:80] + "…") if len(email_v) > 80 else email_v, "ok" if email_m else "not_found")
        tool_log.log("regex_sms",   {"pattern": "sms_body|sms_copy"},    (sms_v[:80]   + "…") if len(sms_v)   > 80 else sms_v,   "ok" if sms_m   else "not_found")

    return {
        "currency": "USD",
        "metrics": {
            "orders":                orders_val,
            "aov":                   aov_val,
            "discount_cost":         discount_val,
            "reported_revenue":      reported_rev,
            "calculated_revenue":    calculated,
            "math_anomaly_detected": math_error,
        },
        "actions_taken": [
            "MODIFIED: Shopify coupon code / inventory was altered." if shopify_hit else "NO ACTION: Shopify remains untouched.",
            "SENT: Marketing blast was actively dispatched."         if messaging_hit else "NO ACTION: No messaging channels were triggered.",
        ],
        "extracted_copy": {"email": email_v, "sms": sms_v},
    }
