"""
Common utility functions for graph matching and tuple processing in GraphRAG.
"""

import pandas as pd
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional
import re
from collections import defaultdict
import logging
from utils import execute, process_query, load_canonical_embeddings, find_canonical_matches, get_tuples_by_canonical_entities
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

logger = logging.getLogger(__name__)

def string_match_with_kg_tuples(query_words: List[str], model_name: str) -> Dict[str, pd.DataFrame]:
    """
    Perform string matching with KG tuples based on the query.
    Args:
        query_words: List of words from the query
        model_name: The model name to filter by

    Returns:
        Dictionary with words as keys and matching tuples as values
    """
    kg_tuples_query = """
    SELECT 
        kget.id,
        subject_node,
        relation,
        object_node,
        reference_relation,
        reference_node,
        kget.para_id,
        kget.pid,
        kget.api_request_id
    FROM knowledge_graph_entity_tuples kget
    JOIN rag_api_requests rar ON kget.api_request_id = rar.id
    WHERE rar.model = :model_name
    """
    df = execute(kg_tuples_query, model_name=model_name)
    
    if df.empty:
        logger.warning(f"No KG tuples found for model: {model_name}")
        return None

    tuple_matches = {}
    for word in query_words:
        word_escaped = re.escape(word.lower())
        pattern = f"\\b{word_escaped}\\b"
        
        temp = df[
            (df['subject_node'].str.lower().str.contains(pattern, regex=True, na=False)) | 
            (df['object_node'].str.lower().str.contains(pattern, regex=True, na=False)) |
            (df['relation'].str.lower().str.contains(pattern, regex=True, na=False))
        ]
        tuple_matches[word] = temp
    
    return tuple_matches

def find_common_tuples(tuple_matches: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Find tuples that are common across multiple keyword matches."""
    id_sets = [set(df['id'].values) for df in tuple_matches.values()]
    common_ids = set.intersection(*id_sets)
    first_df = next(iter(tuple_matches.values()))
    common_tuples = first_df[first_df['id'].isin(common_ids)]

    if common_tuples.empty:
        return None
        
    return common_tuples

def find_flexible_common_tuples(tuple_matches: Dict[str, pd.DataFrame], min_matches: int = 2) -> pd.DataFrame:
    """Find tuples that appear in at least min_matches keyword searches"""
    if not tuple_matches:
        return pd.DataFrame()
    
    tuple_counts = defaultdict(int)
    all_tuples = {}
    
    for word, df in tuple_matches.items():
        if not df.empty:
            for _, row in df.iterrows():
                tuple_id = row['id']
                tuple_counts[tuple_id] += 1
                all_tuples[tuple_id] = row
    
    qualifying_tuple_ids = [
        tuple_id for tuple_id, count in tuple_counts.items() 
        if count >= min_matches
    ]
    
    if not qualifying_tuple_ids:
        logger.info(f"No tuples found with {min_matches}+ matches. Using top individual matches.")
        best_tuples = []
        for word, df in tuple_matches.items():
            if not df.empty:
                best_tuples.append(df.iloc[0])
        
        if best_tuples:
            return pd.DataFrame(best_tuples).drop_duplicates(subset=['id'])
        else:
            return pd.DataFrame()
    
    qualifying_rows = [all_tuples[tuple_id] for tuple_id in qualifying_tuple_ids]
    result_df = pd.DataFrame(qualifying_rows)
    
    logger.info(f"Found {len(result_df)} tuples appearing in {min_matches}+ keyword searches")
    return result_df

def get_tuples_by_iterative_canonical_intersection(canonical_matches: List[Tuple[str, str, float]], model_name: str = 'gpt-4o') -> pd.DataFrame:
    """
    Get KG tuples by iteratively intersecting canonical matches ordered by similarity scores.
    Continue until we have <50 common tuples or exhaust all matches.
    
    Args:
        canonical_matches: List of (query_word, canonical_entity, similarity_score) tuples
        model_name: Model name for filtering
    
    Returns:
        DataFrame of common tuples found through iterative intersection
    """
    if not canonical_matches:
        return pd.DataFrame()
    
    sorted_matches = sorted(canonical_matches, key=lambda x: x[2], reverse=True)
    logger.info(f"Starting iterative intersection with {len(sorted_matches)} canonical matches")
    
    common_tuples = pd.DataFrame()
    successful_entities = []
    
    for i, (query_word, canonical_entity, score) in enumerate(sorted_matches):
        logger.info(f"Iteration {i+1}: Adding canonical entity '{canonical_entity}' (score: {score:.3f})")
        
        # Get tuples for this specific canonical entity only
        current_tuples = get_tuples_by_canonical_entities([canonical_entity], model_name)
        
        if current_tuples.empty:
            logger.info(f"No tuples found for canonical entity: {canonical_entity}")
            continue
        
        if i == 0:
            common_tuples = current_tuples.copy()
            successful_entities.append(canonical_entity)
            logger.info(f"First iteration: Found {len(common_tuples)} tuples")
        else:
            if not common_tuples.empty:
                # Get tuple IDs that appear in both current and previous results
                common_ids = set(common_tuples['id'].values).intersection(set(current_tuples['id'].values))
                
                if common_ids:  # If intersection is not empty
                    common_tuples = common_tuples[common_tuples['id'].isin(common_ids)]
                    successful_entities.append(canonical_entity)
                    logger.info(f"After intersection: {len(common_tuples)} common tuples remain")
                else:
                    logger.info(f"No intersection with '{canonical_entity}', skipping this entity")
                    continue
            else:
                logger.info("No previous common tuples, skipping this entity")
                continue
        
        if len(common_tuples) < 50:
            logger.info(f"Found {len(common_tuples)} common tuples (<50), stopping iteration")
            break
    
    logger.info(f"Final result: {len(common_tuples)} tuples from intersection of entities: {successful_entities}")
    
    # Fallback: If no intersections worked, return tuples from the best single canonical entity
    if common_tuples.empty and sorted_matches:
        logger.info("No intersections found, falling back to best single canonical entity")
        best_query_word, best_canonical_entity, best_score = sorted_matches[0]
        common_tuples = get_tuples_by_canonical_entities([best_canonical_entity], model_name)
        logger.info(f"Fallback result: {len(common_tuples)} tuples from '{best_canonical_entity}' (score: {best_score:.3f})")
    
    return common_tuples

def score_based_combination(string_tuples: pd.DataFrame, canonical_tuples: pd.DataFrame, 
                           string_tuple_matches: Dict[str, pd.DataFrame], canonical_tuple_matches: List[Tuple[str, str, float]],
                           max_tuples: int, string_weight: float = 0.3, canonical_weight: float = 0.7, 
                           score_threshold: float = 0.6) -> pd.DataFrame: #0.75 for GPT
    """Score tuples based on retrieval method and combine with weighted ranking"""

    logger.info(f"Parameters: string_weight: {string_weight}, canonical_weight: {canonical_weight}, score_threshold: {score_threshold}, max_tuples: {max_tuples}")
    
    if string_tuples.empty and canonical_tuples.empty:
        return pd.DataFrame()
    
    all_tuples_list = []
    if not string_tuples.empty:
        all_tuples_list.append(string_tuples)
    if not canonical_tuples.empty:
        all_tuples_list.append(canonical_tuples)
    
    all_tuples = pd.concat(all_tuples_list, ignore_index=True)
    all_tuples = all_tuples.drop_duplicates(subset=['id'])
    
    # Score string tuples based on keyword frequency
    string_scores = {}
    if string_tuple_matches:
        for _, df in string_tuple_matches.items():
            for _, row in df.iterrows():
                tuple_id = row['id']
                if tuple_id not in string_scores:
                    string_scores[tuple_id] = 0
                string_scores[tuple_id] += 1
    
    # Score canonical tuples based on semantic similarity
    canonical_scores = {}
    if canonical_tuple_matches and not canonical_tuples.empty:
        canonical_entity_scores = {}
        for _, canonical_entity, score in canonical_tuple_matches:
            if canonical_entity not in canonical_entity_scores:
                canonical_entity_scores[canonical_entity] = score
            else:
                canonical_entity_scores[canonical_entity] = max(canonical_entity_scores[canonical_entity], score)
        
        for _, row in canonical_tuples.iterrows():
            tuple_id = row['id']
            canonical_entity = row.get('canonical_entity', '')
            if canonical_entity in canonical_entity_scores:
                canonical_scores[tuple_id] = canonical_entity_scores[canonical_entity]
    
    # Normalize scores to 0-1 range
    def normalize_scores(score_dict):
        if not score_dict:
            return {}
        max_score = max(score_dict.values())
        if max_score == 0:
            return score_dict
        return {k: v / max_score for k, v in score_dict.items()}
    
    normalized_string_scores = normalize_scores(string_scores)
    normalized_canonical_scores = normalize_scores(canonical_scores)
    
    final_scores = {}
    for _, row in all_tuples.iterrows():
        tuple_id = row['id']
        score = 0
        if tuple_id in normalized_string_scores:
            score += string_weight * normalized_string_scores[tuple_id]
        if tuple_id in normalized_canonical_scores:
            score += canonical_weight * normalized_canonical_scores[tuple_id]
        final_scores[tuple_id] = score
    
    all_tuples['combined_score'] = all_tuples['id'].map(final_scores).fillna(0)
    scored_tuples = all_tuples.sort_values('combined_score', ascending=False)
    
    filtered_tuples = scored_tuples[scored_tuples['combined_score'] > score_threshold]
    
    if len(filtered_tuples) > 0:
        logger.info(f"Selected {len(filtered_tuples)} tuples with scores ranging from {filtered_tuples['combined_score'].min():.3f} to {filtered_tuples['combined_score'].max():.3f} (threshold: {score_threshold})")
        ## Apply max_tuples limit
        # if len(filtered_tuples) > max_tuples:
        #     c = len(filtered_tuples)
        #     filtered_tuples = filtered_tuples.head(max_tuples)
        #     logger.info(f"Score-based combination: Limited {c} tuples to {max_tuples} tuples due to max_tuples limit.")
    else:
        logger.warning(f"Score-based combination: No tuples found above threshold {score_threshold}. Original range: {scored_tuples['combined_score'].min():.3f} to {scored_tuples['combined_score'].max():.3f}")
    
    return filtered_tuples

def intersection_first_combination(string_tuples: pd.DataFrame, canonical_tuples: pd.DataFrame, 
                                 max_tuples: int) -> pd.DataFrame:
    """Prioritize tuples found by both methods, then add unique ones"""

    
    if string_tuples.empty and canonical_tuples.empty:
        return pd.DataFrame()
    
    if string_tuples.empty:
        result = canonical_tuples
        logger.info(f"Intersection-first combination: Only canonical tuples available, returning {len(result)} tuples")
        return result
    
    if canonical_tuples.empty:
        result = string_tuples
        logger.info(f"Intersection-first combination: Only string tuples available, returning {len(result)} tuples")
        return result
    
    string_ids = set(string_tuples['id'])
    canonical_ids = set(canonical_tuples['id'])
    
    # High priority: tuples found by both methods
    intersection_ids = string_ids & canonical_ids
    
    # Medium priority: canonical-only (usually higher quality)
    canonical_only_ids = canonical_ids - string_ids
    
    # Lower priority: string-only
    string_only_ids = string_ids - canonical_ids
    
    logger.info(f"Intersection analysis: {len(intersection_ids)} shared, {len(canonical_only_ids)} canonical-only, {len(string_only_ids)} string-only")
    
    all_tuples = pd.concat([string_tuples, canonical_tuples], ignore_index=True)
    all_tuples = all_tuples.drop_duplicates(subset=['id'])
    
    selected_ids = []
    # First: intersection tuples (highest priority)
    selected_ids.extend(list(intersection_ids))
    
    # Second: canonical-only tuples (medium priority)
    remaining_slots = max_tuples - len(selected_ids)
    if remaining_slots > 0:
        canonical_only_list = list(canonical_only_ids)
        selected_ids.extend(canonical_only_list[:remaining_slots])
    
    # Third: string-only tuples (lower priority)
    remaining_slots = max_tuples - len(selected_ids)
    if remaining_slots > 0:
        string_only_list = list(string_only_ids)
        selected_ids.extend(string_only_list[:remaining_slots])
    
    result = all_tuples[all_tuples['id'].isin(selected_ids)]
    
    # Ensure we don't exceed max_tuples
    if len(result) > max_tuples:
        c = len(result)
        result = result.head(max_tuples)
        logger.info(f"Intersection-first combination: Limited {c} tuples to {max_tuples} tuples due to max_tuples limit.")
    
    result['priority'] = result['id'].apply(lambda x: 
        'intersection' if x in intersection_ids else 
        'canonical_only' if x in canonical_only_ids else 
        'string_only')
    
    logger.info(f"Intersection-first combination: Selected {len(result)} tuples "
                f"({len([x for x in selected_ids if x in intersection_ids])} intersection, "
                f"{len([x for x in selected_ids if x in canonical_only_ids])} canonical-only, "
                f"{len([x for x in selected_ids if x in string_only_ids])} string-only)")
    
    return result

def build_graph_from_tuples(tuples_df: pd.DataFrame, canonical_matches: Optional[List[Tuple[str, str, float]]] = None) -> nx.MultiDiGraph:
    """Build a graph from tuples and optional canonical matches"""
    G = nx.MultiDiGraph()
    
    # Add canonical entities as nodes if provided
    if canonical_matches:
        for _, canonical_entity, match_score in canonical_matches:
            G.add_node(canonical_entity, node_type='canonical', match_score=match_score)
    
    # Add edges from tuples
    for _, row in tuples_df.iterrows():
        tuple_id = row['id']
        G.add_edge(row['subject_node'], row['object_node'], 
                  relation=row['relation'], para_id=row['para_id'], 
                  tuple_id=tuple_id, edge_type='tuple')
        
        # Add canonical connections if available
        if canonical_matches and 'canonical_entity' in row and pd.notna(row['canonical_entity']):
            canonical_entity = row['canonical_entity']
            original_entity = row.get('original_entity', '')
            
            if original_entity:
                G.add_edge(canonical_entity, original_entity, 
                          relation='canonical_of', 
                          edge_type='canonical_link',
                          tuple_id=tuple_id)
    
    return G


# ============================================================================
# High-level retrieval functions
# ============================================================================

def string_only_retrieval(query: str, model_name: str = "gpt-4o", embedding_model=None) -> Optional[Dict]:
    """String-only GraphRAG retrieval using keyword matching"""
    from utils import process_query
    
    query_words = process_query(query)
    logger.info(f"Extracted query entities: {query_words}")
    
    # String matching approach
    tuple_matches = string_match_with_kg_tuples(query_words, model_name)
    if not tuple_matches:
        logger.info("No string matches found")
        return None
    
    logger.info(f"String matches per word: {[len(tuple_matches[key]) for key in tuple_matches.keys()]}")
    
    # Find tuples that match across all keywords
    common_tuples = find_common_tuples(tuple_matches)
    
    if common_tuples is None or common_tuples.empty:
        logger.info("No exact matches found across all keywords. Attempting flexible matching")
        common_tuples = find_flexible_common_tuples(tuple_matches, min_matches=2)
        
        if common_tuples is None or common_tuples.empty:
            logger.info("No flexible matches found. Using all individual matches.")
            # Collect all unique string matches as fallback
            all_matches = []
            for word, df in tuple_matches.items():
                if not df.empty:
                    all_matches.append(df)
            
            if all_matches:
                common_tuples = pd.concat(all_matches, ignore_index=True)
                common_tuples = common_tuples.drop_duplicates(subset=['id'])
            else:
                logger.info("No tuples found at all. Cancelling retrieval.")
                return None
    
    logger.info(f"Final selected tuples: {len(common_tuples)}")
    
    G = build_graph_from_tuples(common_tuples)
    logger.info(f"Built graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    return {
        'query': query,
        'query_words': query_words,
        'relevant_tuples': common_tuples,
        'graph': G,  
        'scores': None,
        'canonical_matches': None
    }


def canonical_only_retrieval(query: str, model_name: str = "gpt-4o", threshold: float = 0.7, embedding_model=None) -> Optional[Dict]:
    """Canonical-only GraphRAG retrieval using semantic embedding matching"""
    from utils import process_query, load_canonical_embeddings, find_canonical_matches, get_tuples_by_canonical_entities
    
    query_words = process_query(query)
    logger.info(f"Extracted query entities: {query_words}")
    
    canonical_embeddings = load_canonical_embeddings(model_name)
    if not canonical_embeddings:
        logger.warning("No canonical embeddings found")
        return None
    
    canonical_matches = find_canonical_matches(query_words, canonical_embeddings, embedding_model, threshold)
    if not canonical_matches:
        logger.warning("No canonical matches found")
        return None
    
    logger.info(f"Found {len(canonical_matches)} canonical matches:")
    for query_word, canonical_entity, score in canonical_matches:
        logger.info(f"       {query_word} -> {canonical_entity} ({score:.3f})")
    
    logger.info(f"Union: Retrieving tuples containing any of the {len(canonical_matches)} matched canonical entities")
    canonical_entity_names = [match[1] for match in canonical_matches]  # Extract just the canonical entity names
    tuple_matches = get_tuples_by_canonical_entities(canonical_entity_names, model_name)

    if tuple_matches.empty:
        logger.warning("No tuples found for canonical entities")
        return None
    
    logger.info(f"Canonical-matched tuples: {len(tuple_matches)}")

    G = build_graph_from_tuples(tuple_matches, canonical_matches)
    logger.info(f"Built graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    logger.info(f"Canonical nodes: {len([n for n in G.nodes(data=True) if n[1].get('node_type') == 'canonical'])}")
    
    return {
        'query': query,
        'query_words': query_words,
        'relevant_tuples': tuple_matches,
        'graph': G,
        'scores': None,
        'canonical_matches': canonical_matches
    }


def hybrid_retrieval(query: str, max_tuples: int, model_name: str = "gpt-4o", threshold: float = 0.7, 
                    string_weight: float = 0.3, canonical_weight: float = 0.7,
                    hybrid_merge_method: str = "score_based", score_threshold: float = 0.6,
                    embedding_model=None) -> Optional[Dict]:
    """
    Hybrid GraphRAG retrieval that combines string matching and canonical matching
    Args:
        query: The input query
        max_tuples: Maximum number of tuples to return
        model_name: The model to use for retrieval
        threshold: Threshold for canonical matching
        string_weight: Weight for string matching results
        canonical_weight: Weight for canonical matching results
        hybrid_merge_method: "score_based" or "intersection_first"
        score_threshold: Threshold for score-based combination
        embedding_model: Embedding model for canonical matching
    """
    
    query_words = process_query(query)
    
    # Step 1: Get string-only retrieval results
    logger.info("=== String Matching ===")
    string_results = string_only_retrieval(query, model_name, embedding_model)
    string_tuples = string_results['relevant_tuples'] if string_results else pd.DataFrame()
    tuple_matches = None
    if string_results:
        tuple_matches = string_match_with_kg_tuples(query_words, model_name)
    logger.info(f"String-matched tuples: {len(string_tuples)}")
    
    # Step 2: Get canonical-only retrieval results
    logger.info("=== Canonical Matching ===")
    canonical_results = canonical_only_retrieval(query, model_name, threshold, embedding_model)
    canonical_tuples = canonical_results['relevant_tuples'] if canonical_results else pd.DataFrame()
    canonical_matches = canonical_results['canonical_matches'] if canonical_results else []
    logger.info(f"Canonical-matched tuples: {len(canonical_tuples)}")
    
    # Step 3: Combine results using selected strategy
    logger.info(f"=== Combining Results Using {hybrid_merge_method.upper()} Strategy ===")
    
    if hybrid_merge_method == "score_based":
        combined_tuples = score_based_combination(
            string_tuples, canonical_tuples, tuple_matches, canonical_matches,
            string_weight, canonical_weight, score_threshold
        )
    elif hybrid_merge_method == "intersection_first":
        combined_tuples = intersection_first_combination(
            string_tuples, canonical_tuples, max_tuples
        )
    else:
        raise ValueError(f"Invalid hybrid_merge_method: {hybrid_merge_method}. Must be 'score_based' or 'intersection_first'")
    
    if combined_tuples.empty:
        logger.warning("No tuples found from either approach")
        return None

    # Deduplicate the combined tuples before further processing
    combined_tuples = combined_tuples.drop_duplicates(subset=['subject_node', 'relation', 'object_node'])
    logger.info(f"Final combined tuples after deduplication: {len(combined_tuples)}")

    # Optional: Path-level reranking (zero-shot cross-encoder)
    enable_path_rerank = True  # Can be made configurable
    rerank_lambda = 0.7  # Weight for rerank score vs original score
    rerank_max_candidates = 4 * max_tuples  # How many to rerank
    
    if enable_path_rerank and not combined_tuples.empty:
        try:            

            combined_tuples = combined_tuples.sort_values('combined_score', ascending=False)
   
            # Limit to top candidates before expensive cross-encoder scoring
            candidates_for_reranking = combined_tuples.head(rerank_max_candidates)
            logger.info(f"Pre-filtering: limiting {len(combined_tuples)} tuples to top {len(candidates_for_reranking)} for cross-encoder scoring")
            
            # Serialize tuples as path text (only for the subset)
            path_texts = []
            for _, row in candidates_for_reranking.iterrows():
                path_text = f"{row['subject_node']} --> {row['relation']} --> {row['object_node']}"
                path_texts.append(path_text)
            
            # Score with cross-encoder (zero-shot) - only the subset
            rerank_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            rerank_scores = rerank_model.predict([(query, path_text) for path_text in path_texts])
            
            # Normalize scores to 0-1 range for more reasonable filtering
            if len(rerank_scores) > 0:
                min_score = rerank_scores.min()
                max_score = rerank_scores.max()
                if max_score > min_score:  
                    rerank_scores = (rerank_scores - min_score) / (max_score - min_score)
                else:
                    rerank_scores = np.ones_like(rerank_scores)  # All equal if no variation
            
            candidates_for_reranking['rerank_score'] = rerank_scores
            
            if 'combined_score' in candidates_for_reranking.columns:
                candidates_for_reranking['final_score'] = (
                    rerank_lambda * candidates_for_reranking['rerank_score'] + 
                    (1 - rerank_lambda) * candidates_for_reranking['combined_score']
                )
            else:
                candidates_for_reranking['final_score'] = candidates_for_reranking['rerank_score']
            
            # Sort by final score and apply final filtering
            candidates_for_reranking = candidates_for_reranking.sort_values('final_score', ascending=False)
            
            # Stage 2: Final filtering - choose top max_tuples deterministically
            combined_tuples = candidates_for_reranking.head(max_tuples)
            
            # Optional: compute quartile stats for logging/analysis
            score_threshold = candidates_for_reranking['final_score'].quantile(0.75)
            top_quartile_count = (candidates_for_reranking['final_score'] >= score_threshold).sum()
            logger.info(f"Path reranking: picked top {max_tuples}. Top-25% threshold={score_threshold:.3f}, count_in_top25={top_quartile_count}")
            
            logger.info(f"Path reranking: scored {len(candidates_for_reranking)} tuples, kept {len(combined_tuples)} for post-filtering")
            logger.info(f"Rerank final scores range: {combined_tuples['final_score'].min():.3f} to {combined_tuples['final_score'].max():.3f}")
            
        except Exception as e:
            logger.warning(f"Path reranking failed, proceeding without: {e}")

    
    G = build_graph_from_tuples(combined_tuples, canonical_matches)
    logger.info(f"Final hybrid graph: {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    return {
        'query': query,
        'query_words': query_words,
        'relevant_tuples': combined_tuples,
        'graph': G,
        'scores': combined_tuples.get('combined_score', None) if hybrid_merge_method == "score_based" else None,
        'canonical_matches': canonical_matches,
        'string_results': string_results,
        'canonical_results': canonical_results,
        'hybrid_merge_method': hybrid_merge_method,
        'hybrid_weights': {'string_weight': string_weight, 'canonical_weight': canonical_weight}
    } 