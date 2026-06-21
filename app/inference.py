"""
Unified inference module — handles both GraphRAG and VectorRAG retrieval + answer generation.

GraphRAG flow:
  query → keyword extraction → string/canonical/hybrid KG retrieval
        → cross-encoder reranking → GPT/Ollama answer construction

VectorRAG flow:
  query → Qwen3-Embedding-4B → pgvector similarity search
        → GPT answer construction
"""
import os
import sys
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import tiktoken
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "retrieval"))

from backend import sett, postgres
from retrieval.utils import (
    GPT, setup_logging, add_rag_api_request_retrieval, add_rag_api_request_retrieval_ollama,
    initialize_nlp_models, process_query, load_canonical_embeddings,
    find_canonical_matches, get_tuples_by_canonical_entities,
)
from retrieval.graph_matching import (
    string_match_with_kg_tuples, find_common_tuples, find_flexible_common_tuples,
    intersection_first_combination, build_graph_from_tuples,
)
from retrieval.llm_utils import (
    is_ollama_model, call_ollama, answer_construction_with_gpt, answer_construction_with_ollama,
)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

sett.load_settings(str(ROOT / "settings.yaml"))
postgres.load_settings()
db = postgres.connect("polylit")

embedding_model = initialize_nlp_models(emb_model="all-MiniLM-L6-v2")
logger = logging.getLogger(__name__)


# ─── GraphRAG retrieval ────────────────────────────────────────────────────

def string_only_retrieval(query: str, model_name: str = "gpt-4o-mini") -> Optional[Dict]:
    query_words = process_query(query)
    tuple_matches = string_match_with_kg_tuples(query_words, model_name)
    if not tuple_matches:
        return None
    common = find_common_tuples(tuple_matches)
    if common is None or common.empty:
        common = find_flexible_common_tuples(tuple_matches, min_matches=2)
    if common is None or common.empty:
        all_matches = [df for df in tuple_matches.values() if not df.empty]
        if not all_matches:
            return None
        common = pd.concat(all_matches).drop_duplicates(subset=["id"])
    G = build_graph_from_tuples(common)
    return {"query": query, "query_words": query_words, "relevant_tuples": common,
            "graph": G, "scores": None, "canonical_matches": None}


def canonical_only_retrieval(query: str, model_name: str = "gpt-4o-mini",
                              threshold: float = 0.7) -> Optional[Dict]:
    query_words = process_query(query)
    canonical_embeddings = load_canonical_embeddings(model_name)
    if not canonical_embeddings:
        return None
    canonical_matches = find_canonical_matches(query_words, canonical_embeddings,
                                               embedding_model, threshold)
    if not canonical_matches:
        return None
    entity_names = [m[1] for m in canonical_matches]
    tuple_matches = get_tuples_by_canonical_entities(entity_names, model_name)
    if tuple_matches.empty:
        return None
    G = build_graph_from_tuples(tuple_matches, canonical_matches)
    return {"query": query, "query_words": query_words, "relevant_tuples": tuple_matches,
            "graph": G, "scores": None, "canonical_matches": canonical_matches}


def _score_based_combination(string_tuples, canonical_tuples, tuple_matches,
                              canonical_matches, string_weight=0.3,
                              canonical_weight=0.7, score_threshold=0.6):
    if string_tuples.empty and canonical_tuples.empty:
        return pd.DataFrame()
    all_tuples = pd.concat([df for df in [string_tuples, canonical_tuples] if not df.empty],
                            ignore_index=True).drop_duplicates(subset=["id"])

    string_scores: Dict[int, float] = {}
    if tuple_matches:
        for df in tuple_matches.values():
            for _, row in df.iterrows():
                string_scores[row["id"]] = string_scores.get(row["id"], 0) + 1

    canonical_scores: Dict[int, float] = {}
    if canonical_matches and not canonical_tuples.empty:
        entity_best = {}
        for _, canon, score in canonical_matches:
            entity_best[canon] = max(entity_best.get(canon, 0), score)
        for _, row in canonical_tuples.iterrows():
            ce = row.get("canonical_entity", "")
            if ce in entity_best:
                canonical_scores[row["id"]] = entity_best[ce]

    def normalise(d):
        if not d:
            return d
        m = max(d.values())
        return {k: v / m for k, v in d.items()} if m else d

    ns = normalise(string_scores)
    nc = normalise(canonical_scores)

    final: Dict[int, float] = {}
    for _, row in all_tuples.iterrows():
        tid = row["id"]
        final[tid] = string_weight * ns.get(tid, 0) + canonical_weight * nc.get(tid, 0)

    all_tuples["combined_score"] = all_tuples["id"].map(final).fillna(0)
    return all_tuples[all_tuples["combined_score"] > score_threshold].sort_values(
        "combined_score", ascending=False)


def hybrid_retrieval(query: str, max_tuples: int, model_name: str = "gpt-4o-mini",
                     threshold: float = 0.7, string_weight: float = 0.3,
                     canonical_weight: float = 0.7, hybrid_merge_method: str = "score_based",
                     score_threshold: float = 0.6) -> Optional[Dict]:
    query_words = process_query(query)

    str_res = string_only_retrieval(query, model_name)
    string_tuples = str_res["relevant_tuples"] if str_res else pd.DataFrame()
    tuple_matches = string_match_with_kg_tuples(query_words, model_name) if str_res else None

    can_res = canonical_only_retrieval(query, model_name, threshold)
    canonical_tuples = can_res["relevant_tuples"] if can_res else pd.DataFrame()
    canonical_matches = can_res["canonical_matches"] if can_res else []

    if hybrid_merge_method == "score_based":
        combined = _score_based_combination(string_tuples, canonical_tuples, tuple_matches,
                                             canonical_matches, string_weight, canonical_weight,
                                             score_threshold)
    elif hybrid_merge_method == "intersection_first":
        combined = intersection_first_combination(string_tuples, canonical_tuples, max_tuples)
    else:
        raise ValueError(f"Unknown hybrid_merge_method: {hybrid_merge_method}")

    if combined.empty:
        return None

    combined = combined.drop_duplicates(subset=["subject_node", "relation", "object_node"])

    # cross-encoder reranking
    try:
        rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        candidates = combined.head(4 * max_tuples)
        path_texts = [f"{r.subject_node} --> {r.relation} --> {r.object_node}"
                      for _, r in candidates.iterrows()]
        scores = rerank_model.predict([(query, t) for t in path_texts])
        mn, mx = scores.min(), scores.max()
        scores = (scores - mn) / (mx - mn) if mx > mn else np.ones_like(scores)
        candidates = candidates.copy()
        candidates["rerank_score"] = scores
        lam = 0.7
        if "combined_score" in candidates.columns:
            candidates["final_score"] = lam * candidates["rerank_score"] + (1 - lam) * candidates["combined_score"]
        else:
            candidates["final_score"] = candidates["rerank_score"]
        combined = candidates.sort_values("final_score", ascending=False).head(max_tuples)
    except Exception as e:
        logger.warning(f"Reranking failed, skipping: {e}")

    G = build_graph_from_tuples(combined, canonical_matches)
    return {
        "query": query, "query_words": query_words, "relevant_tuples": combined, "graph": G,
        "scores": combined.get("combined_score"), "canonical_matches": canonical_matches,
        "string_results": str_res, "canonical_results": can_res,
        "hybrid_merge_method": hybrid_merge_method,
        "hybrid_weights": {"string_weight": string_weight, "canonical_weight": canonical_weight},
    }


# ─── VectorRAG retrieval ───────────────────────────────────────────────────

def _vectorrag_retrieval(query: str, model_name: str = "gpt-4o-mini",
                         k: int = 8, llm_temperature: float = 0.7) -> Optional[Dict]:
    t0 = time.time()
    timing = {k2: 0 for k2 in ["total_time", "embedding_time", "context_retrieval_time",
                                 "initial_answer_time", "refinement_time"]}
    try:
        t1 = time.time()
        vec_model = SentenceTransformer("Qwen/Qwen3-Embedding-4B")
        embedding = vec_model.encode(query).tolist()
        timing["embedding_time"] = time.time() - t1

        t2 = time.time()
        context_rows = postgres.raw_sql(
            "SELECT * FROM vector_rag_embeddings ORDER BY embedding <-> :e LIMIT :k",
            {"e": str(embedding), "k": k},
        )
        if not context_rows:
            return None
        context_text = "\n".join(
            f"Context {i+1} - Section: {r.section_name}:\n{r.section_text}"
            for i, r in enumerate(context_rows)
        )
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(context_text)
        if len(tokens) > 8192:
            context_text = enc.decode(tokens[:8192])
        timing["context_retrieval_time"] = time.time() - t2

        t3 = time.time()
        gpt = GPT(model=model_name, temperature=llm_temperature)
        prompt = (
            f"Based on the following context, answer the question:\n\n"
            f"Question: {query}\n\nContext:\n{context_text}\n\n"
            "Answer specifically and directly. Cite context numbers [X] where used.\n\nAnswer:"
        )
        response = gpt.prompt(query=prompt)
        timing["refinement_time"] = time.time() - t3
        timing["total_time"] = time.time() - t0

        return {
            "query": query, "query_words": [query], "context_text": context_text,
            "retrieved_context": context_rows, "initial_answer": "N/A",
            "final_answer": response.response, "timing_info": timing,
            "retrieval_method": "vector", "llm_response": response,
        }
    except Exception as e:
        logger.error(f"VectorRAG error: {e}")
        return None


# ─── unified entry point ───────────────────────────────────────────────────

def answer_module(
    query: str,
    llm_model: str,
    retrieval_method: str = "hybrid",
    llm_temperature: float = 0.7,
    threshold: float = 0.7,
    hybrid_merge_method: str = None,
    max_tuples: int = 300,
    db_logging: bool = True,
    external_logger=None,
    description: str = "Polymer Literature Scholar",
) -> Tuple[Any, Dict, Dict, Any]:
    """
    Returns (llm_response, timing_info, query_log, relevant_data)
    relevant_data is:
      - list of context rows  (vector)
      - DataFrame of KG tuples (graph methods)
    """
    global logger
    if external_logger:
        logger = external_logger

    t0 = time.time()

    # ── retrieval ──────────────────────────────────────────────────────────
    if retrieval_method == "vector":
        kg_results = _vectorrag_retrieval(query, llm_model, k=8,
                                          llm_temperature=llm_temperature)
    elif retrieval_method == "string":
        kg_results = string_only_retrieval(query, llm_model)
    elif retrieval_method == "canonical":
        kg_results = canonical_only_retrieval(query, llm_model, threshold)
    elif retrieval_method == "hybrid":
        kg_results = hybrid_retrieval(query, max_tuples, model_name=llm_model,
                                       threshold=threshold,
                                       hybrid_merge_method=hybrid_merge_method or "score_based")
    else:
        raise ValueError(f"Unknown retrieval_method: {retrieval_method}")

    if not kg_results:
        logger.warning(f"No results for: {query}")
        return None, {"total_time": time.time() - t0}, None, None

    # ── answer construction ────────────────────────────────────────────────
    if retrieval_method == "vector":
        llm_response = kg_results["llm_response"]
        timing = kg_results["timing_info"]
    else:
        t1 = time.time()
        if is_ollama_model(llm_model):
            llm_response, formatted_prompt = answer_construction_with_ollama(
                kg_results["relevant_tuples"], query, llm_model,
                retrieval_method, temperature=llm_temperature,
            )
        else:
            llm_response = answer_construction_with_gpt(
                kg_results["relevant_tuples"], query, retrieval_method,
                llm_model, llm_temperature,
            )
            formatted_prompt = None
        timing = {
            "kg_retrieval_time": time.time() - t0 - (time.time() - t1),
            "answer_construction_time": time.time() - t1,
            "total_time": time.time() - t0,
        }

    if not llm_response:
        return None, timing, None, None

    # ── optional DB logging ────────────────────────────────────────────────
    api_request_id = None
    if db_logging:
        try:
            if retrieval_method == "vector":
                para_id = 0
                ctx = kg_results.get("retrieved_context", [])
                if ctx and hasattr(ctx[0], "para_ids") and ctx[0].para_ids:
                    para_id = ctx[0].para_ids[0]
            else:
                para_id = int(kg_results["relevant_tuples"]["para_id"].iloc[0]) \
                    if "para_id" in kg_results["relevant_tuples"].columns else 0

            details = {"retrieval_method": retrieval_method, "llm_temperature": llm_temperature}
            if retrieval_method == "hybrid":
                details["hybrid_merge_method"] = hybrid_merge_method
            if retrieval_method == "vector":
                details["embedding_model"] = "Qwen/Qwen3-Embedding-4B"

            if is_ollama_model(llm_model):
                api_request_id = add_rag_api_request_retrieval_ollama(
                    db=db, model=llm_model, query=query, para_id=para_id,
                    prompt_text=formatted_prompt, llm_response=llm_response,
                    response_time=timing["total_time"], description=description, details=details,
                )
            else:
                api_request_id = add_rag_api_request_retrieval(
                    db=db, model=llm_model, query=query, para_id=para_id,
                    llm_response=llm_response, response_time=timing["total_time"],
                    description=description, details=details,
                )
        except Exception as e:
            logger.warning(f"DB logging failed (non-fatal): {e}")

    # ── query log ──────────────────────────────────────────────────────────
    if retrieval_method == "vector":
        ctx = kg_results.get("retrieved_context", [])
        query_log = {
            "graphrag_retrieval_method": "vector",
            "query_words": kg_results.get("query_words", [query]),
            "api_request_id": api_request_id,
            "retrieved_tuple_para_ids": [pid for r in ctx
                                          if hasattr(r, "para_ids") for pid in r.para_ids],
            "embedding_ids": [r.id for r in ctx if hasattr(r, "id")],
            "initial_answer": kg_results.get("initial_answer", "N/A"),
        }
        relevant_data = ctx
    else:
        query_log = {
            "graphrag_retrieval_method": retrieval_method,
            "query_words": kg_results.get("query_words", []),
            "api_request_id": api_request_id,
            "retrieved_tuple_para_ids": kg_results["relevant_tuples"]["para_id"].unique().tolist()
                if "para_id" in kg_results["relevant_tuples"].columns else [],
            "kg_tuple_ids": kg_results["relevant_tuples"]["id"].unique().tolist(),
            "num_kg_tuples": len(kg_results["relevant_tuples"]),
            "num_graph_nodes": kg_results["graph"].number_of_nodes() if kg_results.get("graph") else 0,
            "num_graph_edges": kg_results["graph"].number_of_edges() if kg_results.get("graph") else 0,
        }
        if retrieval_method == "hybrid":
            str_r = kg_results.get("string_results")
            can_r = kg_results.get("canonical_results")
            query_log.update({
                "hybrid_merge_method": hybrid_merge_method,
                "hybrid_weights": kg_results.get("hybrid_weights"),
                "num_string_tuples": len(str_r["relevant_tuples"]) if str_r else 0,
                "num_canonical_tuples": len(can_r["relevant_tuples"]) if can_r else 0,
            })
        relevant_data = kg_results["relevant_tuples"]

    return llm_response, timing, query_log, relevant_data
