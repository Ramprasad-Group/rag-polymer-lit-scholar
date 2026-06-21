"""
Script to cluster knowledge graph entities and relations and populate the canonical entities table.
"""
import re
import logging
import numpy as np
import networkx as nx
import os
import sys
import torch
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances

# Set GPU device to 1
if torch.cuda.is_available():
    torch.cuda.set_device(1)
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'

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


def choose_canonical(cluster_nodes, cluster_embeddings):
    """Choose canonical representative for a cluster of nodes"""
    # 1. Check if most nodes are numeric → return "numerical_value"
    numeric_count = sum(is_numeric_entity(n) for n in cluster_nodes)
    if numeric_count / len(cluster_nodes) > 0.6:
        return "numerical_value"

    centroid = np.mean(cluster_embeddings, axis=0)
    dists = [np.linalg.norm(e - centroid) for e in cluster_embeddings]
    return cluster_nodes[int(np.argmin(dists))]


def get_edge_relations(graph):
    """Extract unique relations from graph edges"""
    edge_nodes = []
    for edge in graph.edges(data=True):
        source, target, data = edge
        relation = data['relation']
        edge_nodes.append(relation)  # Extract relation from edge data

    edge_nodes = list(set(edge_nodes))
    return edge_nodes


def cluster_and_canonicalize(items, logger, model_name='all-MiniLM-L6-v2', distance_threshold=0.3, cluster_id_offset=0):
    """
    Groups similar items and assigns canonical names using embeddings + clustering.
    
    Args:
        items: List of items (entities or relations) to cluster
        logger: Logger instance
        model_name: SentenceTransformer model
        distance_threshold: clustering threshold for merging items (Items with cosine similarity > 0.7 (distance < 0.3) get grouped together)
        cluster_id_offset: Offset to add to cluster IDs to avoid overlap

    Returns:
        canonical_map: dict mapping canonical_item -> [original_items]
        cluster_info: dict with clustering metadata
    """
    # Initialize model with GPU 1
    model = SentenceTransformer(model_name, device='cuda:1' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Embedding {len(items)} items on device: {model.device}...")
    embeddings = model.encode(items, show_progress_bar=True)
    
    logger.info("Clustering items...")
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric='precomputed',
        linkage='average'
    )
    
    distances = cosine_distances(embeddings)
    cluster_labels = clustering.fit_predict(distances)
    
    label_to_items = defaultdict(list)
    for item, label in zip(items, cluster_labels):
        label_to_items[label].append(item)

    canonical_map = {}
    cluster_info = {}
    
    for label, cluster_items in label_to_items.items():
        cluster_embeddings = [embeddings[items.index(n)] for n in cluster_items]
        canonical = choose_canonical(cluster_items, cluster_embeddings)
        canonical_map[canonical] = cluster_items
        
        # Add offset to cluster ID to avoid overlap between entities and relations
        adjusted_cluster_id = label + cluster_id_offset
        
        cluster_info[adjusted_cluster_id] = {
            'canonical': canonical,
            'nodes': cluster_items,
            'size': len(cluster_items),
            'embeddings': {item: embeddings[items.index(item)].tolist() 
                          for item in cluster_items}
        }

    return canonical_map, cluster_info

def get_canonical_entity_id(db, canonical_entity, model_name, cluster_data):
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
        canonical_emb.note = "Relation entity"
        canonical_emb.insert(db)
        db.commit()
        canonical_entity_id = canonical_emb.id

    return canonical_entity_id

def populate_canonical_entities_table(db, logger, canonical_map, cluster_info, model_name='all-MiniLM-L6-v2', 
                                     distance_threshold=0.3, retriever=None, data_type='entity'):
    """
    Populate the KnowledgeGraphCanonicalEntities table with clustering results.
    
    Args:
        data_type: 'entity' or 'relation' to specify what type of data is being processed
    """
    if retriever is None:
        raise ValueError("Need KnowledgeGraphRetriever instance to access database")
        
    try:
        if data_type == 'entity':
            logger.info("Mapping entities to tuple IDs...")
            item_to_tuples = {}
            
            query = """
            SELECT kget.id, kget.subject_node, kget.object_node 
            FROM knowledge_graph_entity_tuples kget
            JOIN rag_api_requests rar ON kget.api_request_id = rar.id
            WHERE rar.model = :model_name
            """
            results = postgres.raw_sql(query, {"model_name": retriever.model_name})
            
            for row in results:
                for entity in [row.subject_node, row.object_node]:
                    if entity not in item_to_tuples:
                        item_to_tuples[entity] = []
                    item_to_tuples[entity].append(row.id)
                    
        elif data_type == 'relation':
            logger.info("Mapping relations to tuple IDs...")
            item_to_tuples = {}
            
            query = """
            SELECT kget.id, kget.relation 
            FROM knowledge_graph_entity_tuples kget
            JOIN rag_api_requests rar ON kget.api_request_id = rar.id
            WHERE rar.model = :model_name
            """
            results = postgres.raw_sql(query, {"model_name": retriever.model_name})
            
            for row in results:
                relation = row.relation
                if relation not in item_to_tuples:
                    item_to_tuples[relation] = []
                item_to_tuples[relation].append(row.id)
        
        logger.info(f"Found {len(item_to_tuples)} unique {data_type}s in {len(results)} tuples")
        
        total_records = 0
        
        for cluster_id, cluster_data in cluster_info.items():
            canonical_item = cluster_data['canonical']
            cluster_nodes = cluster_data['nodes']
            cluster_size = cluster_data['size']
            
            canonical_entity_id = get_canonical_entity_id(db, canonical_item, model_name, cluster_data)
            
            for original_item in cluster_nodes:
                tuple_ids = item_to_tuples.get(original_item, [])
                
                if not tuple_ids:
                    logger.warning(f"{data_type.capitalize()} '{original_item}' not found in any tuples")
                    continue
                
                if original_item in cluster_data['embeddings']:
                    original_emb = np.array(cluster_data['embeddings'][original_item])
                    
                    # Handle case where canonical entity is 'numerical_value' (synthetic)
                    if canonical_item in cluster_data['embeddings']:
                        canonical_emb = np.array(cluster_data['embeddings'][canonical_item])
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
                            similarity = 0.5  # Default similarity for synthetic entities
                else:
                    similarity = 1.0 if original_item == canonical_item else 0.0
                
                # Create record for each tuple this item appears in
                for tuple_id in tuple_ids:
                    record = KnowledgeGraphCanonicalEntities()
                    record.tuple_id = tuple_id
                    record.original_entity = original_item
                    record.canonical_entity = canonical_item
                    record.canonical_entity_id = canonical_entity_id
                    record.cluster_id = int(cluster_id)
                    record.cluster_size = int(cluster_size)
                    record.is_canonical = (original_item == canonical_item)
                    record.clustering_metadata = {
                        'clustering_model': model_name,
                        'distance_threshold': distance_threshold,
                        'clustering_method': 'agglomerative',
                        'linkage': 'average', 
                        'metric': 'cosine',
                        'similarity_score_to_canonical': float(similarity),
                        'data_type': data_type  # Track whether this is entity or relation
                    }
                    record.insert(db)
                    total_records += 1
                    
                    if total_records % 10 == 0:
                        logger.info(f"Processed {total_records} records...")
                        db.commit()

        db.commit()
        
        logger.info(f"Successfully populated canonical {data_type}s table!")
        logger.info(f"   - Total mappings: {total_records}")
        logger.info(f"   - Unique {data_type}s: {len(item_to_tuples)}")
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
    MODEL_NAME = 'llama3.3:70b-instruct-q4_0'  
    EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
    DISTANCE_THRESHOLD = 0.3
    
    logger = setup_logging(log_path=f'rag/PHA_graphRAG/logs/ent_ext/canonicalize_relations_{MODEL_NAME.replace("/", "_").replace("-", "_").replace(":", "_")}.log')
    logger.info(f"Starting relation canonicalization process with config - Model: {MODEL_NAME}, Embedding model: {EMBEDDING_MODEL}, Distance threshold: {DISTANCE_THRESHOLD}")
    
    try:
        # logger.info(f"Initializing KnowledgeGraphRetriever with model: {MODEL_NAME}")
        retriever = KnowledgeGraphRetriever(db, MODEL_NAME)
        
        retriever.build_knowledge_graph()
        graph = retriever.get_graph()
        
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
        relation_cluster_offset = max_entity_cluster_id + 1
        
        # Process relations
        logger.info("Processing relations...")
        relations = get_edge_relations(graph)
        logger.info(f"Found {len(relations)} unique relations")
        
        relation_canonical_map, relation_cluster_info = cluster_and_canonicalize(
            relations,
            logger,
            model_name=EMBEDDING_MODEL, 
            distance_threshold=DISTANCE_THRESHOLD,
            cluster_id_offset=relation_cluster_offset  # Relations start after entities
        )
        
        logger.info("Relation clustering complete:")
        logger.info(f"   - Original relations: {sum(len(nodes) for nodes in relation_canonical_map.values())}")
        logger.info(f"   - Canonical forms: {len(relation_canonical_map)}")
        logger.info(f"   - Clusters: {len(relation_cluster_info)}")
        
        # Populate database with relations
        logger.info("Populating canonical relations table...")
        relation_records = populate_canonical_entities_table(
            db,
            logger,
            relation_canonical_map, 
            relation_cluster_info, 
            model_name=EMBEDDING_MODEL,
            distance_threshold=DISTANCE_THRESHOLD,
            retriever=retriever,
            data_type='relation'
        )
        
        logger.info(f"Canonicalization process completed. Total database records created: {relation_records}")
        logger.info(f"   - Relation records: {relation_records}")
        
    except Exception as e:
        logger.error(f"Error in main process: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main() 