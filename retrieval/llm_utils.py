"""
Utility functions for constructing LLM responses in GraphRAG.
"""

import pandas as pd
import requests
import logging
from typing import Optional, Any, Tuple
from retrieval.utils import GPT, group_kg_tuples_by_subject
import re
from typing import Dict, Tuple
from retrieval.graph_matching import string_only_retrieval, canonical_only_retrieval, hybrid_retrieval
import time

logger = logging.getLogger(__name__)


def is_ollama_model(model_name: str) -> bool:
    """Check if the model is an Ollama model"""
    ollama_indicators = ["llama"]
    return any(indicator in model_name.lower() for indicator in ollama_indicators)

def call_ollama(prompt_text: str, ollama_model: str, temperature: float = 0.3) -> requests.Response:
    """Query Ollama's local API with a prompt"""
    ollama_model = "llama3-70b-8k" 
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": ollama_model, "prompt": prompt_text, "stream": False, "temperature": temperature, "num_ctx": 8192}
    )
    response.raise_for_status()
    return response

def prepare_kg_context(tuples_df: pd.DataFrame, retrieval_method: str) -> Tuple[str, dict, pd.DataFrame]:
    """Prepare knowledge graph context and citation mapping"""
    hop_triples = []
    grouped_tuples = group_kg_tuples_by_subject(tuples_df, retrieval_method)
    citation_mapping = {}
    
    for idx, (_, row) in enumerate(grouped_tuples.iterrows(), 1):
        subject = row['subject_node']
        relation = row['relation']
        object_node = row['object_node']
        hop_triples.append((subject, relation, object_node))
        
        citation_mapping[idx] = {
            'subject_node': subject,
            'relation': relation,
            'object_node': object_node,
            'original_row': row
        }

    kg_context = ""
    for idx, (subj, rel, obj) in enumerate(hop_triples, 1):
        kg_context += f"{idx}. {subj} {rel} {obj}\n"
        
    return kg_context, citation_mapping, grouped_tuples

def answer_construction_with_gpt(tuples_df: pd.DataFrame, query: str, retrieval_method: str, 
                               model: str, temperature: float = 0.7) -> Optional[Any]:
    """Analyze tuples using GPT by converting them to triples and generating a response."""
    if tuples_df is None or tuples_df.empty:
        logger.warning("No tuples provided for GPT analysis.")
        return None
    
    kg_context, citation_mapping, grouped_tuples = prepare_kg_context(tuples_df, retrieval_method)

    if kg_context:
        formatted_query = f"""Question: {query}

Knowledge Graph Information: 
Each line is a triple in the format:
<triple_number>. <subject> <relation> <object>
{kg_context}

Instructions: Answer using the provided triples. CITE the triple number [X] for each fact. Group similar facts if any. If no relevant information exists, say so."""

        system_prompt = "You are a materials expert. Use the provided knowledge graph tuples to answer the question. Ensure that the response answers the question and is non-repetitive and clear."

        gpt = GPT(model=model, temperature=temperature)
        response = gpt.prompt(query=formatted_query, system=system_prompt)
        
        if response:
            response.citation_mapping = citation_mapping
            response.grouped_tuples = grouped_tuples
            
        return response
    else:
        logger.warning("No relevant tuples found for GPT analysis.")
        return None

def answer_construction_with_ollama(tuples_df: pd.DataFrame, query: str, llm_model: str, 
                                  retrieval_method: str, temperature: float = 0.3) -> Tuple[Optional[Any], Optional[str]]:
    """Analyze tuples using Ollama by converting them to triples and generating a response."""
    if tuples_df is None or tuples_df.empty:
        logger.warning("No tuples provided for Ollama analysis.")
        return None, None
    
    kg_context, citation_mapping, grouped_tuples = prepare_kg_context(tuples_df, retrieval_method)

    if kg_context:
        system_prompt = "You are a materials expert. Use the provided knowledge graph tuples to answer the question."
        
        formatted_query = f"""Question: {query}

Knowledge Graph Information: 
Each line is a triple in the format:
<triple_number>. <subject> <relation> <object>
{kg_context}

Instructions: Answer using ONLY the provided triples. CITE the triple number [X] for each fact. If no relevant information exists, say so."""


        formatted_prompt = f"""<|start_header_id|>system<|end_header_id|>
{system_prompt.strip()}
<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{formatted_query.strip()}
<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
"""        
        ollama_response = call_ollama(formatted_prompt, llm_model, temperature)
        
        class OllamaResponse:
            def __init__(self, response_text, citation_mapping, grouped_tuples):
                self.response = response_text
                self.citation_mapping = citation_mapping
                self.grouped_tuples = grouped_tuples
        
        if ollama_response:
            response_obj = OllamaResponse(ollama_response, citation_mapping, grouped_tuples)
            return response_obj, formatted_prompt
        else:
            return None, None
    else:
        logger.warning("No relevant tuples found for Ollama analysis.")
        return None, None


# ============================================================================
# High-level response generation functions
# ============================================================================

def get_relevant_context(query: str, retrieval_method: str, llm_model: str, llm_temperature: float, 
                        threshold: float, max_tuples: int, hybrid_merge_method: str = None, 
                        skip_llm_response: bool = False, embedding_model=None,
                        score_threshold: float = 0.6) -> Tuple[Optional[Dict], Dict, Optional[Any]]:
    """
    Get relevant context using GraphRAG retrieval based on the configured method
    
    Args:
        query: The input query
        retrieval_method: "string", "canonical", or "hybrid"
        llm_model: Model name for both KG construction and LLM response
        threshold: Threshold for canonical matching
        max_tuples: Maximum number of tuples to return
        hybrid_merge_method: For hybrid method - "score_based" or "intersection_first"
        skip_llm_response: If True, skip LLM response generation and just return KG details
        embedding_model: Embedding model for canonical matching
        score_threshold: Threshold for score-based combination
    
    Returns:
        Tuple of (kg_results, llm_response, timing_info)
    """
    retrieval_start = time.time()
    
    if retrieval_method == "string":
        kg_results = string_only_retrieval(query, model_name=llm_model, embedding_model=embedding_model)
    elif retrieval_method == "canonical":
        kg_results = canonical_only_retrieval(query, model_name=llm_model, threshold=threshold, embedding_model=embedding_model)
    elif retrieval_method == "hybrid":
        if hybrid_merge_method is None or max_tuples is None:
            raise ValueError("hybrid_merge_method and max_tuples must be provided for hybrid retrieval")
        
        kg_results = hybrid_retrieval(
            query, max_tuples, model_name=llm_model, threshold=threshold,
            hybrid_merge_method=hybrid_merge_method, score_threshold=score_threshold,
            embedding_model=embedding_model
        )
    else:
        raise ValueError(f"Invalid retrieval_method: {retrieval_method}. Must be 'string', 'canonical', or 'hybrid'")
    
    retrieval_time = time.time() - retrieval_start
    
    if not kg_results:
        logger.warning(f"No results found for query: {query}")
        return None, None, {"retrieval_time": retrieval_time}
    
    # Skip LLM response generation if requested
    if skip_llm_response:
        logger.info(f"SKIPPING LLM RESPONSE GENERATION - KG details only")
        logger.info(f"Query: {query}")
        logger.info(f"Retrieved {len(kg_results['relevant_tuples'])} tuples.")
        
        timing_info = {
            "kg_retrieval_time": retrieval_time,
            "answer_construction_time": 0,
            "total_time": retrieval_time,
        }
        
        logger.info(f"Retrieved {len(kg_results['relevant_tuples'])} tuples, built graph with {kg_results['graph'].number_of_nodes() if kg_results['graph'] else 0} nodes")
        return kg_results, None, timing_info

    answer_start = time.time()
    llm_response = answer_construction_with_gpt(kg_results['relevant_tuples'], query, retrieval_method, llm_model, llm_temperature)
    answer_time = time.time() - answer_start
    
    if not llm_response:
        logger.warning(f"No response generated for query: {query}")
        return None, None, {"retrieval_time": retrieval_time, "answer_time": 0}
    
    timing_info = {
        "kg_retrieval_time": retrieval_time,
        "answer_construction_time": answer_time,
        "total_time": retrieval_time + answer_time,
    }
    
    logger.info(f"Retrieved {len(kg_results['relevant_tuples'])} tuples, built graph with {kg_results['graph'].number_of_nodes() if kg_results['graph'] else 0} nodes")
    
    return kg_results, llm_response, timing_info 