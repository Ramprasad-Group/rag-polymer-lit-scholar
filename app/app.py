"""
Polymer Literature Scholar — Streamlit App

Run:
    streamlit run app/app.py

Two retrieval modes (sidebar toggle):
  Graph  → hybrid GraphRAG (string + canonical KG matching + cross-encoder reranking)
  Vector → semantic VectorRAG (Qwen3-Embedding-4B + section retrieval)
"""
import re
import sys
import uuid
import logging
from pathlib import Path
from datetime import datetime

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import sett, postgres
from backend.postgres.orm import RAGQueryLog
from app.inference import answer_module

# ── constants ──────────────────────────────────────────────────────────────
CANONICAL_THRESHOLD = 0.7
MAX_TUPLES = 300
LLM_TEMPERATURE = 0.7


# ── logging ────────────────────────────────────────────────────────────────
def _init_logger() -> logging.Logger:
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    log_file = log_dir / f"app_{date_str}.log"
    i = 1
    while log_file.exists():
        log_file = log_dir / f"app_{date_str}_{i}.log"
        i += 1
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, mode="a"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("rag_app")
    logger.info("Session started")
    return logger


# ── CSS ────────────────────────────────────────────────────────────────────
_CSS = """
<style>
.response-box{background:#eef2f7;padding:1rem;border-radius:.6rem;border:1px solid #d0d0d0;margin:1rem 0}
.tuple-box{background:#f0f8f0;border-left:4px solid #4CAF50;padding:15px;margin-bottom:15px;border-radius:4px}
.context-box{background:#f9f9fb;padding:.8rem;border-left:5px solid #3b82f6;margin-bottom:1rem;border-radius:4px}
</style>
"""


# ── sidebar ────────────────────────────────────────────────────────────────
def _sidebar():
    with st.sidebar:
        st.header("Settings")
        mode = st.selectbox("Retrieval Method", ["GraphRAG", "VectorRAG"])
        method = "hybrid" if mode == "GraphRAG" else "vector"

        st.subheader("Model")
        models = ["gpt-4o-mini"] if method == "vector" else ["gpt-4o-mini", "llama3.1:70b-instruct-q4_0"]
        model = st.selectbox("LLM", models)

        changed = (st.session_state.get("method") != method
                   or st.session_state.get("model") != model)
        if changed and st.session_state.get("confirmed"):
            st.session_state.confirmed = False

        if st.button("Confirm Settings"):
            st.session_state.update(method=method, model=model, confirmed=True)
            st.rerun()

        if st.session_state.get("confirmed"):
            st.success("Settings confirmed")
        else:
            st.warning("Confirm settings before querying")

        st.markdown("---")
        if method == "hybrid":
            st.info("**GraphRAG**: retrieves entity-relation triples from the knowledge graph and generates a cited answer.")
        else:
            st.info("**VectorRAG**: semantic embedding search over paper sections using Qwen3-Embedding-4B.")

    return method, model, st.session_state.get("confirmed", False)


# ── display helpers ────────────────────────────────────────────────────────
def _text(resp, model):
    if not resp:
        return "No response"
    if "llama" in model.lower():
        if hasattr(resp, "response") and hasattr(resp.response, "json"):
            return resp.response.json().get("response", str(resp))
        return str(getattr(resp, "response", resp))
    return getattr(resp, "response", str(resp))


def _doi_link(doi):
    if not doi:
        return "DOI unavailable"
    doi = doi.strip().removeprefix("doi:").removeprefix("https://doi.org/")
    return f'<a href="https://doi.org/{doi}" target="_blank">{doi}</a>'


def _paper_info(pids):
    if not pids:
        return {}
    try:
        rows = postgres.raw_sql(f"SELECT id,doi,title FROM papers WHERE id IN ({','.join(str(p) for p in pids)})", {})
        return {r.id: {"doi": r.doi, "title": r.title} for r in rows}
    except Exception:
        return {}


def _find_cited(response_text, resp_obj):
    if not resp_obj or not hasattr(resp_obj, "citation_mapping"):
        return None
    cited = []
    for m in re.findall(r"\[([0-9, \-]+)\]", response_text):
        for part in m.split(","):
            part = part.strip()
            if "-" in part and part.replace("-", "").replace(" ", "").isdigit():
                lo, hi = part.split("-")
                cited.extend(range(int(lo), int(hi) + 1))
            elif part.isdigit():
                cited.append(int(part))
    import pandas as pd
    rows = []
    for n in set(cited):
        if n in resp_obj.citation_mapping:
            row = resp_obj.citation_mapping[n]["original_row"].copy()
            row["citation_number"] = n
            rows.append(row)
    return pd.DataFrame(rows) if rows else None


# ── tabs ───────────────────────────────────────────────────────────────────
def _tab_answer(resp, method, model, rag_id):
    label = "VectorRAG Answer" if method == "vector" else "GraphRAG Answer"
    st.markdown(f"### {label}")
    st.markdown(f'<div class="response-box">{_text(resp, model)}</div>', unsafe_allow_html=True)
    _feedback(rag_id)


def _tab_vector_context(context):
    st.markdown("### Retrieved Passages")
    if not context:
        st.warning("No context retrieved.")
        return
    for i, ctx in enumerate(context):
        label = f"Paper {getattr(ctx, 'pid', '?')}"
        try:
            r = postgres.raw_sql("SELECT doi,title FROM papers WHERE id=:p", {"p": ctx.pid})[0]
            label = f"{r.doi} — {r.title}"
        except Exception:
            pass
        st.markdown(f"""<div class="context-box"><strong>Context {i+1}</strong> — {label}<br>
        <em>{getattr(ctx,'section_name','')}</em>
        <p style="margin-top:.5rem">{getattr(ctx,'section_text','')}</p></div>""",
                    unsafe_allow_html=True)


def _tab_kg_tuples(tuples, resp, resp_text):
    st.markdown("### Cited Knowledge Graph Tuples")
    if tuples is None or len(tuples) == 0:
        st.warning("No tuples retrieved.")
        return
    cache = f"cited_{id(resp)}"
    if cache not in st.session_state:
        st.session_state[cache] = _find_cited(resp_text, resp)
    cited = st.session_state[cache]
    if cited is None or len(cited) == 0:
        st.warning("No tuples cited in the response.")
        return
    cited = cited.sort_values("citation_number")
    pinfo = _paper_info(cited["pid"].unique().tolist())
    papers: dict = {}
    for _, row in cited.iterrows():
        pid = row["pid"]
        papers.setdefault(pid, {"info": pinfo.get(pid, {}), "rows": []})
        papers[pid]["rows"].append(row)
    for pid, data in papers.items():
        doi_html = _doi_link(data["info"].get("doi"))
        title = data["info"].get("title", "")
        st.markdown(f'<div class="tuple-box"><strong>{doi_html}</strong><br><small>{title}</small>', unsafe_allow_html=True)
        for row in sorted(data["rows"], key=lambda r: r["citation_number"]):
            triple = f"{row['subject_node']} –[{row['relation']}]→ {row['object_node']}"
            st.markdown(f"""<div style="margin:6px 0;padding:8px;background:#fff;border-radius:4px;border:1px solid #e0e0e0">
            <strong>[{row['citation_number']}]</strong> {triple}<br>
            <small style="color:#666">Para {row.get('para_id','')}</small></div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def _tab_query_info(qlog, method):
    if not qlog:
        return
    st.markdown("### Query Info")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"**Method:** {qlog.get('graphrag_retrieval_method', method)}")
        st.write(f"**Keywords:** {', '.join(qlog.get('query_words', []))}")
    with c2:
        if method != "vector":
            st.write(f"**Tuples:** {qlog.get('num_kg_tuples', 0)}")
            st.write(f"**Graph nodes:** {qlog.get('num_graph_nodes', 0)}")
            st.write(f"**Graph edges:** {qlog.get('num_graph_edges', 0)}")


def _feedback(rag_id):
    st.markdown("---")
    st.markdown("#### Feedback")
    done_key = f"fb_done_{rag_id}"
    if st.session_state.get(done_key):
        st.success("Feedback saved — thank you!")
        return
    c1, c2 = st.columns([1, 2])
    with c1:
        score = st.slider("Rate (1–5)", 1, 5, 3, key=f"fb_score_{rag_id}")
    with c2:
        comments = st.text_area("Comments", height=80, key=f"fb_comments_{rag_id}")
    if st.button("Submit Feedback", key=f"fb_submit_{rag_id}"):
        try:
            db = postgres.connect("polylit")
            row = db.query(RAGQueryLog).filter(RAGQueryLog.id == rag_id).first()
            if row:
                d = dict(row.details or {})
                d.update({"feedback_score": score, "feedback_comments": comments,
                           "feedback_ts": datetime.now().isoformat()})
                row.details = d
                db.commit()
                st.session_state[done_key] = True
                st.rerun()
        except Exception as e:
            st.error(f"Could not save: {e}")


# ── db logging ─────────────────────────────────────────────────────────────
def _log_to_db(db, query, resp_text, qlog, method, model, timing):
    try:
        row = RAGQueryLog()
        row.username = "app_user"
        row.question = query
        row.base_response = (qlog or {}).get("initial_answer", "N/A") if method == "vector" else "N/A"
        row.context_enhanced_response = resp_text
        row.llm_model = model
        row.k_value = 8 if method == "vector" else 0  
        row.timing_info = timing
        row.details = {
            "session_id": st.session_state.session_id,
            "retrieval_method": method,
            "api_request_id": (qlog or {}).get("api_request_id"),
        }
        row.insert(db)
        db.commit()
        return row.id
    except Exception:
        if db:
            db.rollback()
        return None


# ── main ───────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(page_title="Polymer Literature Scholar", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)

    for k, v in [("method", "hybrid"), ("model", "gpt-4o-mini"),
                  ("confirmed", False), ("results", None)]:
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("session_id", str(uuid.uuid4()))
    st.session_state.setdefault("logger", _init_logger())

    sett.load_settings(str(ROOT / "settings.yaml"))
    postgres.load_settings()
    db = postgres.connect("polylit")

    st.title("Polymer Literature Scholar")
    with st.expander("About", expanded=False):
        st.markdown("""
        Answers questions about polymer / PHA scientific literature.
        - **GraphRAG** — queries a KG of entity-relation triples extracted from papers
        - **VectorRAG** — semantic search over paper section embeddings
        """)

    method, model, confirmed = _sidebar()
    query = st.text_area("Ask a question:", height=80)

    if st.button("Submit", type="primary"):
        if not confirmed:
            st.error("Confirm settings first.")
        elif not query.strip():
            st.warning("Enter a question.")
        else:
            logger = st.session_state.logger
            with st.spinner("Processing…"):
                try:
                    resp, timing, qlog, data = answer_module(
                        query=query, llm_model=model, retrieval_method=method,
                        llm_temperature=LLM_TEMPERATURE, threshold=CANONICAL_THRESHOLD,
                        hybrid_merge_method="score_based" if method == "hybrid" else None,
                        max_tuples=MAX_TUPLES, db_logging=True, external_logger=logger,
                    )
                    if resp is None:
                        st.error("No response — try rephrasing.")
                    else:
                        resp_text = _text(resp, model)
                        rag_id = _log_to_db(db, query, resp_text, qlog, method, model, timing)
                        st.session_state.results = dict(
                            resp=resp, resp_text=resp_text, timing=timing,
                            qlog=qlog, data=data, method=method, model=model, rag_id=rag_id,
                        )
                except Exception as e:
                    st.session_state.logger.error(str(e))
                    st.error("An error occurred.")
                    st.exception(e)

    if st.session_state.results:
        r = st.session_state.results
        if r["method"] == "vector":
            t1, t2, t3 = st.tabs(["Answer", "Retrieved Context", "Query Info"])
        else:
            t1, t2, t3 = st.tabs(["Answer", "KG References", "Query Info"])
        with t1:
            _tab_answer(r["resp"], r["method"], r["model"], r["rag_id"])
        with t2:
            if r["method"] == "vector":
                _tab_vector_context(r["data"])
            else:
                _tab_kg_tuples(r["data"], r["resp"], r["resp_text"])
        with t3:
            _tab_query_info(r["qlog"], r["method"])

    st.markdown("---")
    st.caption("Polymer Literature Scholar")


if __name__ == "__main__":
    main()
