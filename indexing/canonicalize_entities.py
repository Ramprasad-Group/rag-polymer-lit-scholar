"""
Script to cluster knowledge graph entities using a hybrid approach:
1. MiniBatchKMeans for initial clustering (scales to large datasets)
2. Agglomerative clustering within each initial cluster (for better precision)
"""
import re
import logging
import numpy as np
import os
import sys
import torch
from sklearn.cluster import MiniBatchKMeans, AgglomerativeClustering
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch.nn as nn

# Set PyTorch memory allocation settings
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:512'

# Let CUDA_VISIBLE_DEVICES control available GPUs
if torch.cuda.is_available():
    n_gpus = torch.cuda.device_count()
    if n_gpus > 0:
        # Use first available GPU as primary
        torch.cuda.set_device(0)

sys.path.append("")

from backend import postgres, sett
from backend.postgres.orm import KnowledgeGraphCanonicalEntities, KnowledgeGraphCanonicalEmbeddings
from scripts.retrieval.graph_retrieval import KnowledgeGraphRetriever
from scripts.utils import setup_logging

sett.load_settings("settings.yaml")
postgres.load_settings()
db = postgres.connect('polylit')


def is_numeric_entity(text):
    """Check if entity is primarily numeric (numbers, percentages, units)"""
    return bool(re.search(r'\d+|\d+\.\d+|%|phr|°C|tons|million|billion|year', text))


def choose_canonical_centroid(cluster_nodes, cluster_embeddings):
    """Choose canonical representative for a cluster of nodes"""
    numeric_count = sum(is_numeric_entity(n) for n in cluster_nodes)
    if numeric_count / len(cluster_nodes) > 0.6:
        return "numerical_value"

    centroid = np.mean(cluster_embeddings, axis=0)
    dists = [np.linalg.norm(e - centroid) for e in cluster_embeddings]
    return cluster_nodes[int(np.argmin(dists))]


def encode_in_batches(model, nodes, batch_size, logger):
    """Encode nodes in smaller batches with memory cleanup"""
    all_embeddings = []
    encoding_batch_size = min(256, batch_size) 
    
    for i in tqdm(range(0, len(nodes), encoding_batch_size), desc="Encoding batches"):
        batch = nodes[i:i + encoding_batch_size]
        with torch.amp.autocast('cuda'):  # Fixed deprecated autocast
            batch_embeddings = model.encode(
                batch,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
        all_embeddings.append(batch_embeddings)
        
        # Clear cache after each batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return np.vstack(all_embeddings)


def cluster_and_canonicalize(nodes, logger, model_name='all-MiniLM-L6-v2', 
                           n_initial_clusters=2000, batch_size=4096,
                           distance_threshold=0.4, cluster_id_offset=0):
    """
    Groups similar nodes using a hybrid clustering approach:
    1. MiniBatchKMeans for initial clustering (scales to large datasets)
    2. Agglomerative clustering within each initial cluster (for better precision)
    
    Args:
        nodes: List of nodes (entities or relations) to cluster
        logger: Logger instance
        model_name: SentenceTransformer model
        n_initial_clusters: Number of initial clusters for MiniBatchKMeans
        batch_size: Batch size for MiniBatchKMeans
        distance_threshold: Maximum distance for agglomerative clustering
        cluster_id_offset: Offset to add to cluster IDs

    Returns:
        canonical_map: dict mapping canonical_node -> [original_nodes]
        cluster_info: dict with clustering metadata
    """
    # Use all available CUDA devices
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        device = 'cuda'  # SentenceTransformer will handle multi-GPU internally
        logger.info(f"Found {n_gpus} GPU(s). Using GPU(s): {list(range(n_gpus))}")
        
        # Adjust batch size for multi-GPU but cap it reasonably
        if n_gpus > 1:
            batch_size = min(batch_size * n_gpus, 8192)  # Cap at 8192
            logger.info(f"Adjusted batch size for multi-GPU: {batch_size}")
    else:
        device = 'cpu'
        logger.info("No GPUs available, using CPU")
    
    # Clear GPU memory before starting
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    model = SentenceTransformer(model_name, device=device)
    
    logger.info(f"Computing embeddings for {len(nodes)} nodes on device: {device}")
    try:
        embeddings = encode_in_batches(model, nodes, batch_size, logger)
        logger.info("Embeddings computed successfully")
    except RuntimeError as e:
        if "out of memory" in str(e):
            # If OOM occurs, try with smaller batch size
            logger.warning("OOM error, retrying with smaller batch size...")
            torch.cuda.empty_cache()
            embeddings = encode_in_batches(model, nodes, batch_size // 2, logger)
            logger.info("Embeddings computed successfully with reduced batch size")
        else:
            raise e
    
    # Clear GPU memory after encoding
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Step 1: Initial clustering with MiniBatchKMeans
    logger.info(f"Running initial MiniBatchKMeans clustering with {n_initial_clusters} clusters...")
    initial_clusterer = MiniBatchKMeans(
        n_clusters=n_initial_clusters,
        batch_size=min(batch_size, 1024), 
        init='k-means++',
        max_iter=200,  # Increased from 100 to ensure better convergence
        random_state=42,
        n_init=3  # Multiple initializations to find better clusters
    )
    initial_labels = initial_clusterer.fit_predict(embeddings)
    
    # Group nodes by initial cluster
    initial_clusters = defaultdict(list)
    initial_embeddings = defaultdict(list)
    initial_indices = defaultdict(list)
    
    for idx, (node, label) in enumerate(zip(nodes, initial_labels)):
        initial_clusters[label].append(node)
        initial_embeddings[label].append(embeddings[idx])
        initial_indices[label].append(idx)
    
    logger.info(f"Initial clustering complete. Processing {len(initial_clusters)} clusters...")
    
    # Step 2: Agglomerative clustering within each initial cluster
    canonical_map = {}
    cluster_info = {}
    current_cluster_id = cluster_id_offset
    
    for initial_label in tqdm(initial_clusters.keys(), desc="Processing initial clusters"):
        cluster_nodes = initial_clusters[initial_label]
        cluster_embeddings = initial_embeddings[initial_label]
        
        if len(cluster_nodes) == 1:
            # Single node cluster - no need for agglomerative clustering
            node = cluster_nodes[0]
            canonical_map[node] = [node]
            cluster_info[current_cluster_id] = {
                'canonical': node,
                'nodes': [node],
                'size': 1,
                'embeddings': {node: cluster_embeddings[0].tolist()}
            }
            current_cluster_id += 1
            continue
            
        # Run agglomerative clustering on this subset
        agg_clusterer = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric='cosine',
            linkage='average'  
        )
        agg_labels = agg_clusterer.fit_predict(cluster_embeddings)
        
        # Group by agglomerative cluster
        agg_clusters = defaultdict(list)
        agg_embeddings = defaultdict(list)
        for node, emb, label in zip(cluster_nodes, cluster_embeddings, agg_labels):
            agg_clusters[label].append(node)
            agg_embeddings[label].append(emb)
            
        # Create canonical mappings for each agglomerative cluster
        for label, nodes in agg_clusters.items():
            embs = agg_embeddings[label]
            canonical = choose_canonical_centroid(nodes, embs)
            canonical_map[canonical] = nodes
            
            cluster_info[current_cluster_id] = {
                'canonical': canonical,
                'nodes': nodes,
                'size': len(nodes),
                'embeddings': {node: emb.tolist() for node, emb in zip(nodes, embs)}
            }
            current_cluster_id += 1
    
    # Log final clustering stats
    cluster_sizes = [info['size'] for info in cluster_info.values()]
    logger.info(f"Final clustering stats:")
    logger.info(f"   - Total clusters: {len(cluster_info)}")
    logger.info(f"   - Cluster sizes: min={min(cluster_sizes)}, max={max(cluster_sizes)}, avg={np.mean(cluster_sizes):.1f}")
    
    del embeddings
    torch.cuda.empty_cache()

    return canonical_map, cluster_info


def get_or_create_canonical_embedding_id(db, canonical_entity, model_name, cluster_data):
    """Get existing canonical embedding ID or create new one"""
    existing_emb_id = postgres.raw_sql("""SELECT id FROM knowledge_graph_canonical_embeddings 
        WHERE canonical_entity = :che AND embedding_type = :emt""", {"che": canonical_entity, "emt": model_name})
    
    if existing_emb_id:
        canonical_entity_id = existing_emb_id[0].id
    else:
        # Get embedding for canonical entity
        if canonical_entity in cluster_data['embeddings']:
            embedding = cluster_data['embeddings'][canonical_entity]
        else:
            # For synthetic entities, use centroid
            cluster_embeddings = [cluster_data['embeddings'][node] for node in cluster_data['nodes'] if node in cluster_data['embeddings']]
            embedding = np.mean(cluster_embeddings, axis=0).tolist() if cluster_embeddings else [0.0] * 384
        
        canonical_emb = KnowledgeGraphCanonicalEmbeddings()
        canonical_emb.canonical_entity = canonical_entity
        canonical_emb.embedding_type = model_name
        canonical_emb.embedding = embedding
        canonical_emb.insert(db)
        db.commit()
        canonical_entity_id = canonical_emb.id

    return canonical_entity_id


def populate_canonical_entities_table(db, logger, canonical_map, cluster_info, entity_to_tuples, 
                                    model_name='all-MiniLM-L6-v2'):
    """
    Populate the KnowledgeGraphCanonicalEntities table with clustering results.
    
    Args:
        entity_to_tuples: Pre-computed mapping of entities to their tuple IDs
    """
    if entity_to_tuples is None:
        raise ValueError("Need entity_to_tuples mapping to access database")
        
    try:
        logger.info(f"Found {len(entity_to_tuples)} unique entities in database")
        
        total_records = 0
        
        for cluster_id, cluster_data in cluster_info.items():
            canonical_entity = cluster_data['canonical']
            cluster_nodes = cluster_data['nodes']
            cluster_size = cluster_data['size']
            
            canonical_entity_id = get_or_create_canonical_embedding_id(db, canonical_entity, model_name, cluster_data)
            
            for original_entity in cluster_nodes:
                tuple_ids = entity_to_tuples.get(original_entity, [])
                
                if not tuple_ids:
                    logger.warning(f"Entity '{original_entity}' not found in any tuples")
                    continue
                
                if original_entity in cluster_data['embeddings']:
                    original_emb = np.array(cluster_data['embeddings'][original_entity])
                    
                    if canonical_entity in cluster_data['embeddings']:
                        canonical_emb = np.array(cluster_data['embeddings'][canonical_entity])
                        similarity = np.dot(original_emb, canonical_emb) / (
                            np.linalg.norm(original_emb) * np.linalg.norm(canonical_emb)
                        )
                    else:
                        # For synthetic canonical entities like 'numerical_value', 
                        # calculate similarity as average to all cluster members
                        cluster_embeddings = [np.array(cluster_data['embeddings'][node]) 
                                            for node in cluster_nodes 
                                            if node in cluster_data['embeddings']]
                        if cluster_embeddings:
                            centroid = np.mean(cluster_embeddings, axis=0)
                            similarity = np.dot(original_emb, centroid) / (
                                np.linalg.norm(original_emb) * np.linalg.norm(centroid)
                            )
                        else:
                            logger.warning(f"No embeddings found for node {original_entity} in synthetic cluster {cluster_id}. Using default similarity of 0.5")
                            similarity = 0.5  # Default similarity for synthetic entities
                else:
                    similarity = 1.0 if original_entity == canonical_entity else 0.0
                
                # Create record for each tuple this entity appears in
                for tuple_id in tuple_ids:
                    record = KnowledgeGraphCanonicalEntities()
                    record.tuple_id = tuple_id
                    record.original_entity = original_entity
                    record.canonical_entity = canonical_entity
                    record.canonical_entity_id = canonical_entity_id
                    record.cluster_id = int(cluster_id)
                    record.cluster_size = int(cluster_size)
                    record.is_canonical = (original_entity == canonical_entity)
                    record.clustering_metadata = {
                        'clustering_model': model_name,
                        'clustering_method': 'hybrid_kmeans_agglomerative',
                        'metric': 'euclidean',
                        'similarity_score_to_canonical': float(similarity)
                    }
                    record.insert(db)
                    total_records += 1
                    
                    if total_records % 10 == 0:
                        logger.info(f"Processed {total_records} records...")
                        db.commit()

        db.commit()
        
        logger.info("Successfully populated canonical entities table!")
        logger.info(f"   - Total mappings: {total_records}")
        logger.info(f"   - Unique entities: {len(entity_to_tuples.keys())}")
        logger.info(f"   - Unique canonical forms: {len(canonical_map)}")
        logger.info(f"   - Clusters: {len(cluster_info)}")
        
        return total_records
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error populating table: {e}")
        raise


def main():
    """Main function to run the canonicalization process"""
    
    # Configuration
    MODEL_NAME = 'llama3.1:70b-instruct-q4_0'  
    EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
    N_INITIAL_CLUSTERS = 2000  # Reduced from 4000 to get larger initial clusters
    BATCH_SIZE = 4096  
    DISTANCE_THRESHOLD = 0.5
    
    logger = setup_logging(log_path=f'rag/PHA_graphRAG/logs/ent_ext/canonicalize_entities_hybrid_{MODEL_NAME.replace("/", "_").replace("-", "_")}.log')
    logger.info(f"Starting entity canonicalization process with config:")
    logger.info(f"   - Model: {MODEL_NAME}")
    logger.info(f"   - Embedding model: {EMBEDDING_MODEL}")
    logger.info(f"   - Initial clusters: {N_INITIAL_CLUSTERS}")
    logger.info(f"   - Batch size: {BATCH_SIZE}")
    logger.info(f"   - Distance threshold: {DISTANCE_THRESHOLD}")
    
    # Get all nodes and their tuple mappings
    logger.info("Getting nodes and their tuple mappings from database...")
    entity_to_tuples = {}
    query = """
    SELECT kget.id, kget.subject_node, kget.relation, kget.object_node 
    FROM knowledge_graph_entity_tuples kget
    JOIN rag_api_requests rar ON kget.api_request_id = rar.id
    WHERE rar.model = :model_name
    """
    results = postgres.raw_sql(query, {"model_name": MODEL_NAME})
    
    for row in results:
        for entity in [row.subject_node, row.relation, row.object_node]:
            if entity not in entity_to_tuples:
                entity_to_tuples[entity] = []
            entity_to_tuples[entity].append(row.id)
    
    nodes = list(entity_to_tuples.keys())
    total_nodes = len(nodes)
    logger.info(f"Found {total_nodes} unique nodes in database")

    # Get max cluster ID from canonical entities table for this model
    max_cluster_query = """
        SELECT MAX(cluster_id) 
        FROM knowledge_graph_canonical_entities kgce
        JOIN knowledge_graph_entity_tuples kget ON kget.id = kgce.tuple_id 
        JOIN rag_api_requests rar ON kget.api_request_id = rar.id
        WHERE rar.model = :model_name
    """
    
    max_cluster_result = postgres.raw_sql(max_cluster_query, {"model_name": MODEL_NAME})
    max_entity_cluster_id = max_cluster_result[0][0] if max_cluster_result and max_cluster_result[0][0] is not None else -1
    
    logger.info(f"Max cluster ID corresponding to nodes: {max_entity_cluster_id} for model: {MODEL_NAME}")
    cluster_offset = max_entity_cluster_id + 1
        
    logger.info("Starting hybrid clustering process...")
    canonical_map, cluster_info = cluster_and_canonicalize(
        nodes,
        logger,
        model_name=EMBEDDING_MODEL,
        n_initial_clusters=N_INITIAL_CLUSTERS,
        batch_size=BATCH_SIZE,
        distance_threshold=DISTANCE_THRESHOLD,
        cluster_id_offset=cluster_offset
    )
    
    logger.info("Clustering complete:")
    logger.info(f"   - Original nodes: {sum(len(nodes) for nodes in canonical_map.values())}")
    logger.info(f"   - Canonical forms: {len(canonical_map)}")
    logger.info(f"   - Clusters: {len(cluster_info)}")

    # Print information about cluster sizes
    sizes = [info['size'] for info in cluster_info.values()]
    logger.info("\nCluster Size Statistics:")
    logger.info(f"   - Min size: {min(sizes)}")
    logger.info(f"   - Max size: {max(sizes)}")
    logger.info(f"   - Average size: {sum(sizes)/len(sizes):.2f}")

    # Find and print details of the largest cluster
    max_size = max(sizes)
    largest_clusters = [(k, v) for k, v in cluster_info.items() if v['size'] == max_size]
    
    logger.info("\nLargest Cluster Details:")
    for cluster_id, cluster in largest_clusters:
        logger.info(f"   - Cluster ID: {cluster_id}")
        logger.info(f"   - Canonical Form: {cluster['canonical']}")
        logger.info(f"   - Size: {cluster['size']}")
        logger.info(f"   - Sample Members (first 10):")
        for node in cluster['nodes'][:10]:
            logger.info(f"     * {node}")
        logger.info("   - ...")

    
    logger.info("Populating canonical entities table...")
    num_records = populate_canonical_entities_table(
        db,
        logger,
        canonical_map, 
        cluster_info,
        entity_to_tuples,
        model_name=EMBEDDING_MODEL
    )
    
    logger.info(f"Canonicalization process completed. Database records created: {num_records}")


if __name__ == "__main__":
    main() 