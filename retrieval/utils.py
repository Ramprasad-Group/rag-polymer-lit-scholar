import os
import logging
import datetime
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from backend import sett, postgres
from backend.postgres.orm import RAGAPIRequests, KnowledgeGraphEntityTuples, RAGQueryLog

# Additional imports for GraphRAG utilities
import numpy as np
import re
from typing import List, Dict, Any, Tuple, Optional
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine


def execute(sql, **kwargs) -> pd.DataFrame:
    """ Query the database using raw sql.
        Return a pandas dataframe containing the results.
    """
    results = postgres.raw_sql(sql, kwargs)
    if not results:
        return pd.DataFrame()
    return pd.DataFrame.from_records(results, columns=results[0]._fields)

def setup_logging(log_path, prefix=None):
    """Setup logging configuration with flexible path handling
    
    Args:
        log_path: Path to log file or directory
        prefix: Optional prefix for log filename when log_path is a directory
    Returns:
        logger: Configured logging.Logger instance
    """
    if os.path.isdir(log_path) and prefix:
        # Directory + prefix mode
        os.makedirs(log_path, exist_ok=True)
        log_file = os.path.join(log_path, 
            f"{prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    else:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        base_filename, ext = os.path.splitext(log_path)
        counter = 1
        log_file = log_path
        
        while os.path.exists(log_file):
            log_file = f"{base_filename}_{counter}{ext}"
            counter += 1

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Log file: {log_file}")
    return logger

def fetch_paper_data_by_dois(dois):
    """Fetches paper texts for given DOIs from structured_paper_texts2 table"""
    query = '''
    SELECT * FROM structured_paper_texts2 spt 
    WHERE spt.doi IN :dois
    ORDER BY spt.id
    '''
    logging.info(f"Fetching data for {len(dois)} DOIs")
    result = postgres.raw_sql(query, {'dois': tuple(dois)})
    return pd.DataFrame(result)


class GPT:
    def __init__(self, model="gpt-4.1-mini", temperature=0.1):
        self.model = model
        self.temperature = temperature

        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        org_id = os.getenv("OPENAI_ORGANIZATION")
        self.client = OpenAI(api_key=api_key, organization=org_id)

    def prompt(self, query, shots=None, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if shots:
            # print("Appending shots")
            for shot in shots:
                messages.append({"role": "user", "content": shot[0]})
                messages.append({"role": "assistant", "content": shot[1]})

        messages.append({"role": "user", "content": query})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            content = response.choices[0].message.content
            usage = getattr(response, 'usage', None)
            input_cost, output_cost = self.api_cost(usage, self.model) if usage else (None, None)
            class Response:
                def __init__(self, content, usage, input_cost, output_cost, request_obj, response_obj):
                    self.request_obj = request_obj
                    self.response_obj = response_obj
                    self.request = query
                    self.response = content
                    self.input_cost = input_cost
                    self.output_cost = output_cost
                    self.api_cost = (input_cost or 0) + (output_cost or 0)
                    self.status = "ok"
            return Response(content, usage, input_cost, output_cost, messages, response)
        
        except Exception as e:
            print(f"Error querying GPT: {e}")
            class Response:
                def __init__(self, content, request_obj, response_obj):
                    self.request = query
                    self.response = content
                    self.request_obj = request_obj
                    self.response_obj = response_obj
                    self.input_cost = 0
                    self.output_cost = 0
                    self.api_cost = 0
                    self.status = "failed. error: " + str(e)
            return Response(content="", request_obj=messages, response_obj=None)

    def api_cost(self, usage, model):
        # usage: {'prompt_tokens': int, 'completion_tokens': int, 'total_tokens': int}
        if model == "gpt-3.5-turbo-0125":
            input_price_per_1k = 0.0005
            output_price_per_1k = 0.0015
        elif model == "gpt-4.1-mini" or model == "gpt-4.1-mini-2025-04-14":
            input_price_per_1k = 0.0004
            output_price_per_1k = 0.0016
        elif model == "gpt-4o-mini" or model == "gpt-4o-mini-2024-07-18":
            input_price_per_1k = 0.00015
            output_price_per_1k = 0.0006
        elif model == "gpt-4o" or model == "gpt-4o-2024-08-06":
            input_price_per_1k = 0.0025
            output_price_per_1k = 0.01
        else:
            raise ValueError(f"Unsupported model: {model}")

        input_cost = (getattr(usage, 'prompt_tokens', 0) / 1000) * input_price_per_1k
        output_cost = (getattr(usage, 'completion_tokens', 0) / 1000) * output_price_per_1k
        return input_cost , output_cost

def format_prompt_for_llama_models(text_chunk: str, shots: list[str], system_prompt: str) -> str:
    # LLaMA 3.1 expects specific formatting with role tags
    prompt = "<|begin_of_text|>\n"

    # Add system prompt
    prompt += (
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{system_prompt.strip()}\n"
        "<|eot_id|>\n"
    )

    for shot in shots:
        prompt += (
            "<|start_header_id|>user<|end_header_id|>\n"
            f"{shot[0]}\n"
            "<|eot_id|>\n"
            "<|start_header_id|>assistant<|end_header_id|>\n"
            f"{shot[1]}\n"
            "<|eot_id|>\n"
        )

    prompt += (
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{text_chunk.strip()}\n"
        "<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )

    return prompt


# ===========================================================================
# Entity extraction Utility Functions
# ===========================================================================


# Entity extraction system prompt
ENTITY_EXTRACTION_SYSTEM_PROMPT = """You are an expert materials scientist tasked with extracting meaningful knowledge graph tuples from a given text.
Extract factual relationships explicitly mentioned in the text and represent them as knowledge graph tuples.

## Guidelines:
1. **Tuple Format**: Extract tuples in the form (node1, relation, node2). Optionally, include additional context if explicitly supported by citations, figures, or tables:
   - Example: (PHA; has_property; biodegradable; has_reference; Raza et al., 2018)
   - Example: (PLA; synthesized_via; ring-opening polymerization; supported_by_figure; Fig. 3)
   
2. **Relation Labels**: Use precise and domain-relevant relation labels such as:
   - "has_property", "contains", "used_in", "obtained_from", "measured_by", "synthesized_via", etc.

3. **Citations and References**:
   - If a factual tuple is explicitly supported by a citation (e.g., "Raza et al., 2018" or "[3]"), include the citation in the tuple as an additional relation.
   - Similarly, use "supported_by_figure" or "supported_by_table" relations if the text explicitly mentions a figure or table.

4. **Explicit Information Only**:
   - Extract only what is explicitly stated in the text. Do not infer or invent relationships, objects, or references that are not directly mentioned.

5. **Output Format**:
   - Provide the extracted tuples in CSV format with the following columns:
     `subject; relation; object; relation; reference`
   - Example:
     ```
     subject; relation; object; reference_relation; reference
     PHA; has_property; biodegradable; has_reference; Raza et al., 2018
     PLA; synthesized_via; ring-opening polymerization; supported_by_figure; Fig. 3 and Fig. 4
     petroleum-based plastic production; carbon footprint; very high; ;
     ```

6. **Additional Notes**:
   - Ensure that all extracted tuples are concise and accurate.
   - Avoid redundancy by combining similar tuples where appropriate."""

ENTITY_EXTRACTION_SHOTS = [[
"""Plastic is a ubiquitously present petroleum polymer which extensively used as an alternative to the paper, glass, and other materials. Plastic is numerously beneficial to human beings with durable products and reduced CO_{2} emissions with lightweight materials made from it. Each year more than 500 million tons of plastic are produced. For decades, the plastic derived from petroleum and fossil fuels is being used for multiple purposes. Initially, the use of plastic was harmless but unchecked use of plastic and its high resistance to chemical and thermal decay leads to plastic pollution and can cause danger to both living and non-living system [ 1 ]. It is a continuous source of air, land, and water pollution [ 2 , 3 ] and has deleterious effect on wildlife [ 4 , 5 ]. Also, the carbon footprint of petroleum-based plastic production is very high. Plastic pollutants like other contaminants can spread to other locations after migrating through water bodies or human involvement [ 6 , 7 , 8 ].In 2018, the worldwide production of plastic was approximately 380 million tons, out of which 9% is recycled and 12% incinerated. International Energy Agency World Energy Outlook organization in 2015 evaluated that in upcoming future plastic packaging will double within 15 years and 4 times after three decades that estimated to be 318 million tonnes yearly. Study shows that in 2016 approximately 10% of the plastic waste generated globally was dumped in water bodies [ 9 ].
""",
"""
subject; relation; object; reference_relation; reference
plastic; is; petroleum polymer; ;
plastic; used_as; alternative to paper, glass, and other materials; ;
plastic; benefits; durable products, reduced CO₂ emissions; ;
plastic; leads_to; plastic production; ;
plastic production; has_value; more than 500 million tons per year; ;
plastic; derived_from; petroleum and fossil fuels; ;
plastic pollution; caused_by; unchecked use of plastic; ;
plastic; has_property; high resistance to chemical and thermal decay; ;
plastic pollution; causes; danger to living and non-living systems; has_reference; [1];
plastic pollution; is_source_of; air pollution; has_reference; [2, 3];
plastic pollution; is_source_of; land pollution; has_reference; [2, 3];
plastic pollution; is_source_of; water pollution; has_reference; [2, 3];
plastic pollution; has_effect; deleterious effect on wildlife; has_reference; [4, 5];
petroleum-based plastic production; has_property; very high carbon footprint; ;
plastic pollutants; spread_to; other locations; ;
plastic pollutants; migrate_through; water bodies; has_reference; [6, 7, 8];
plastic pollutants; migrate_through; human involvement; has_reference; [6, 7, 8];
worldwide plastic production in 2018; has_value; approximately 380 million tons; ;
worldwide plastic production in 2018; percent_recycled; 9%; ;
worldwide plastic production in 2018; percent_incinerated; 12%; ;
plastic packaging; evaluated_by; International Energy Agency World Energy Outlook, 2015; ;
plastic packaging; prediction; will double within 15 years; ;
plastic packaging; prediction; will quadruple after three decades; ;
plastic packaging; has_value; 318 million tonnes yearly; ;
plastic waste in 2016; dumped_in; water bodies; has_reference; [9];
plastic waste in 2016; has_value; approximately 10%; has_reference; [9];
"""
]]


def process_entity_tuples(response_text):
    """Process LLM response lines into 5-field tuples: 
    (subject, relation, object, reference_relation, reference_node)"""
    entity_tuples = []
    for line in response_text.strip().split('\n'):
        if not line.strip() or line.lower().startswith('subject;') or line.strip().startswith('```'):
            continue

        parts = [p.strip() for p in line.split(';')]

        # Remove trailing empty strings (from trailing semicolons)
        while parts and parts[-1] == '':
            parts.pop()

        # Reference info exists only if 5 parts (after removing empties)
        if len(parts) == 3:
            parts.extend(['', ''])  # No reference info
        elif len(parts) == 5:
            pass  # Full line with reference info
        else:
            logging.warning(f"Invalid line (unexpected format): {line}")
            continue

        entity_tuples.append(tuple(parts))
    return entity_tuples


def add_rag_api_request_retrieval(db, model, query, para_id, llm_response, response_time, description, details):
    """Add API request to database and return the ID"""
    status = llm_response.status
    # if num_entity_tuples == 0:
    #     status = "failed"
    api_req = RAGAPIRequests()
    api_req.model = model
    api_req.request = query
    api_req.response = llm_response.response
    api_req.status = status
    api_req.para_id = int(para_id)
    api_req.description = description 
    api_req.details = details 
    api_req.request_obj = llm_response.request_obj
    api_req.response_obj = llm_response.response_obj.model_dump() if llm_response.response_obj else {}
    api_req.request_tokens = llm_response.input_cost
    api_req.response_tokens = llm_response.output_cost
    api_req.response_time = response_time
    api_req.insert(db)
    
    try:
        db.commit()
        logging.info(f"Successfully added API request {api_req.id}")
        return api_req.id
    except Exception as e:
        db.rollback()
        logging.error(f"Error adding API request to database: {e}")
        return None

def add_rag_api_request_retrieval_ollama(db, model, query, para_id, prompt_text, llm_response, response_time, description, details):
    """Add Ollama API request for retrieval to database and return the ID"""    
    # Support both wrapped OllamaResponse (with .response) and raw requests.Response
    try:
        if hasattr(llm_response, 'response') and hasattr(llm_response.response, 'json'):
            resp_json = llm_response.response.json()
        elif hasattr(llm_response, 'json'):
            resp_json = llm_response.json()
        else:
            resp_json = {}
    except Exception:
        resp_json = {}

    status = "ok" if resp_json.get("done") else "failed"
    api_req = RAGAPIRequests()
    api_req.model = model
    api_req.request = query
    api_req.response = resp_json.get("response")
    api_req.status = status
    api_req.para_id = int(para_id)
    api_req.description = description 
    api_req.details = details 
    api_req.request_obj = {"prompt": prompt_text}
    api_req.response_obj = resp_json
    api_req.request_tokens = resp_json.get("prompt_eval_count")
    api_req.response_tokens = resp_json.get("eval_count")
    api_req.response_time = response_time
    api_req.insert(db)
    
    try:
        db.commit()
        logging.info(f"Successfully added Ollama API request {api_req.id}")
        return api_req.id
    except Exception as e:
        db.rollback()
        logging.error(f"Error adding Ollama API request to database: {e}")
        return None

def add_rag_api_request(db, model, temperature, para_id, shots, llm_response, response_time, num_entity_tuples, description):
    """Add API request to database and return the ID"""
    status = llm_response.status
    # if num_entity_tuples == 0:
    #     status = "failed"
    api_req = RAGAPIRequests()
    api_req.model = model
    api_req.request = llm_response.request
    api_req.response = llm_response.response
    api_req.status = status
    api_req.para_id = para_id
    api_req.description = description 
    api_req.details = {
        "n_shots": len(shots),
        "model_temperature": temperature,
        "num_tuples_extracted": num_entity_tuples
    }
    api_req.request_obj = llm_response.request_obj
    api_req.response_obj = llm_response.response_obj.model_dump() if llm_response.response_obj else {}
    api_req.request_tokens = llm_response.input_cost
    api_req.response_tokens = llm_response.output_cost
    api_req.response_time = response_time
    api_req.insert(db)
    
    try:
        db.commit()
        logging.info(f"successfully added API request {api_req.id}")
        return api_req.id
    except Exception as e:
        db.rollback()
        logging.error(f"Error adding API request to database: {e}")
        return None


def add_rag_api_request_ollama(db, model, temperature, para_id, shots, query, prompt_text, llm_response, response_time, num_entity_tuples, description):
    """Add Ollama API request to database and return the ID"""
    # Support both wrapped OllamaResponse (with .response) and raw requests.Response
    try:
        if hasattr(llm_response, 'response') and hasattr(llm_response.response, 'json'):
            resp_json = llm_response.response.json()
        elif hasattr(llm_response, 'json'):
            resp_json = llm_response.json()
        else:
            resp_json = {}
    except Exception:
        resp_json = {}

    status = "ok" if resp_json.get("done") else "failed"
    # if num_entity_tuples == 0:
    #     status = "failed"
    api_req = RAGAPIRequests()
    api_req.model = model
    api_req.request = query
    api_req.response = resp_json.get("response")
    api_req.status = status
    api_req.para_id = para_id
    api_req.description = description
    api_req.details = {
        "n_shots": len(shots) if shots else 0,
        "model_temperature": temperature,
        "num_tuples_extracted": num_entity_tuples,
        "model_runner": "ollama",
        "req_response_tokens_type": "number of tokens"
    }
    api_req.request_obj = {"prompt": prompt_text}
    api_req.response_obj = resp_json
    api_req.request_tokens = resp_json.get("prompt_eval_count")
    api_req.response_tokens = resp_json.get("eval_count")
    api_req.response_time = response_time
    api_req.insert(db)
    
    try:
        db.commit()
        logging.info(f"successfully added Ollama API request {api_req.id}")
        return api_req.id
    except Exception as e:
        db.rollback()
        logging.error(f"Error adding Ollama API request to database: {e}")
        return None


def add_knowledge_graph_tuples(db, model, temperature, tuples, para_id, doi, pid, api_request_id):
    """Add knowledge graph tuples to KnowledgeGraphEntityTuples table"""
    for tuple_data in tuples:
        obj = KnowledgeGraphEntityTuples()
        obj.subject_node = tuple_data[0]
        obj.relation = tuple_data[1]
        obj.object_node = tuple_data[2]
        obj.reference_relation = tuple_data[3]
        obj.reference_node = tuple_data[4]
        obj.para_id = para_id
        obj.doi = doi
        obj.pid = pid
        obj.api_request_id = api_request_id
        obj.description = {"details": "Entity extraction for PHA graphRAG", "model": model, "temperature": temperature}
        obj.insert(db)
        logging.info(f"Added entity tuple {obj.id}")
    try:
        db.commit()
        logging.info(f"successfully added {len(tuples)} entity tuples to KnowledgeGraphEntityTuples table.")
    except Exception as e:
        db.rollback()
        logging.error(f"Error adding tuples to database: {e}")
        return None

def add_rag_query_log(db, username, question, base_response, context_enhanced_response, llm_model, k_value, timing_info, details):
    """Add a RAG query log entry to the database"""
    try:
        rag_log = RAGQueryLog()
        rag_log.username = username
        rag_log.question = question
        rag_log.base_response = base_response
        rag_log.context_enhanced_response = context_enhanced_response
        rag_log.llm_model = llm_model
        rag_log.k_value = k_value
        rag_log.timing_info = timing_info
        rag_log.details = details
        rag_log.insert(db)
        db.commit()
        logging.info(f"Successfully logged RAG query to database: ID: {rag_log.id}")
        return rag_log.id
    except Exception as e:
        db.rollback()
        logging.error(f"Failed to log RAG query to database: {e}")
        return None


# ============================================================================
# GraphRAG Utility Functions
# ============================================================================

def initialize_nlp_models(emb_model: str ):
    """Initialize NLP models and download required NLTK data"""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        embedding_model = SentenceTransformer(emb_model)
        logging.info("NLP models loaded successfully")
        return embedding_model
    except Exception as e:
        logging.error(f"Error loading NLP models: {e}")
        raise


def get_nlp_components():
    """Get initialized NLP components"""
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


def process_query(query: str) -> List[str]:
    """
    Process the query to extract keywords
    """
    stop_words, lemmatizer = get_nlp_components()
    
    query = query.lower()
    pattern = r"""
        [a-z]+\([a-z0-9\-\/\s]+\)       # e.g., poly(lactic acid), p(3hb), etc.
        | [a-z0-9\-]+\/[a-z0-9\-\/]+    # e.g., phbv/eva, pha/pla, phbv/eva/bpo
        | \d+\.\d+                      # decimal numbers like 0.5
        | [a-zA-Z0-9\-]+                # regular words
    """
    tokens = re.findall(pattern, query, flags=re.VERBOSE)

    keywords = []
    for token in tokens:
        if token not in stop_words:
            lemma = lemmatizer.lemmatize(token)
            keywords.append(lemma)

    return keywords


def load_canonical_embeddings(model_name: str = 'gpt-4o', embedding_model: str = 'all-MiniLM-L6-v2') -> Dict[str, np.ndarray]:
    """Load canonical entities and their embeddings from the database"""
    query = """
    SELECT DISTINCT kgce.canonical_entity, kgcemb.embedding
    FROM knowledge_graph_canonical_entities kgce
    JOIN knowledge_graph_canonical_embeddings kgcemb ON kgce.canonical_entity_id = kgcemb.id
    JOIN knowledge_graph_entity_tuples kget ON kgce.tuple_id = kget.id
    JOIN rag_api_requests rar ON kget.api_request_id = rar.id
    WHERE rar.model = :model_name AND kgcemb.embedding_type = :embedding_model
    """
    
    results = execute(query, model_name=model_name, embedding_model=embedding_model)
    
    if results.empty:
        logging.warning(f"No canonical embeddings found for model: {model_name}")
        return {}
    
    canonical_embeddings = {}
    for _, row in results.iterrows():
        embedding = row['embedding']
        if isinstance(embedding, str):
            embedding = json.loads(embedding)
        canonical_embeddings[row['canonical_entity']] = np.array(embedding, dtype=np.float32)
    
    logging.info(f"Loaded {len(canonical_embeddings)} canonical entities")
    return canonical_embeddings


def find_canonical_matches(query_words: List[str], canonical_embeddings: Dict[str, np.ndarray], 
                         embedding_model: SentenceTransformer, threshold: float = 0.7) -> List[Tuple[str, str, float]]:
    """Find matches between query words and canonical entities using embeddings"""
    if not query_words or not canonical_embeddings:
        return []
    
    matches = []
    
    logging.info(f"Generating embeddings for {len(query_words)} query words...")
    query_embeddings = embedding_model.encode(query_words)
    
    for i, query_word in enumerate(query_words):
        query_emb = query_embeddings[i]
        
        best_match = None
        best_score = -1
        all_similarities = []
        
        for canonical_entity, canon_emb in canonical_embeddings.items():
            try:
                similarity = 1 - cosine(query_emb, canon_emb)
                all_similarities.append((canonical_entity, similarity))
                
                if similarity > threshold and similarity > best_score:
                    best_match = canonical_entity
                    best_score = similarity
            except Exception as e:
                logging.error(f"Error calculating similarity for {canonical_entity}: {e}")
                continue
        
        # # DEBUG: Show top 10 matches for each query word
        # top_10_candidates = sorted(all_similarities, key=lambda x: x[1], reverse=True)[:10]
        # logging.info(f"DEBUG: Top 10 similarity scores for '{query_word}':")
        # for rank, (entity, score) in enumerate(top_10_candidates, 1):
        #     marker = " *** SELECTED ***" if entity == best_match else ""
        #     logging.info(f"  {rank:2d}. {entity} -> {score:.3f}{marker}")
        
        if best_match:
            matches.append((query_word, best_match, best_score))
        else:            
            top_candidates = sorted(all_similarities, key=lambda x: x[1], reverse=True)[:3]
            logging.info(f"'{query_word}' -> No match above threshold {threshold}")
            logging.info(f" Top candidates: {[(c[0], f'{c[1]:.3f}') for c in top_candidates]}")
    
    return sorted(matches, key=lambda x: x[2], reverse=True)


def get_tuples_by_canonical_entities(canonical_entities: List[str], model_name: str = 'gpt-4o') -> pd.DataFrame:
    """Get KG tuples that contain the matched canonical entities"""
    
    if not canonical_entities:
        return pd.DataFrame()
    
    query = """
    SELECT DISTINCT kget.id, kget.subject_node, kget.relation, kget.object_node, 
           kget.para_id, kget.pid, kgce.canonical_entity, kgce.original_entity
    FROM knowledge_graph_entity_tuples kget
    JOIN knowledge_graph_canonical_entities kgce ON kget.id = kgce.tuple_id
    JOIN rag_api_requests rar ON kget.api_request_id = rar.id
    WHERE rar.model = :model_name AND kgce.canonical_entity = ANY(:canonical_entities)
    """
    
    return execute(query, model_name=model_name, canonical_entities=canonical_entities)


def group_kg_tuples_by_subject(tuples_df: pd.DataFrame, retrieval_method: str ) -> pd.DataFrame:
    """
    Group tuples by their main subject entity and sort within groups
    
    Args:
        tuples_df: DataFrame of tuples
        retrieval_method: The retrieval method used ("string", "canonical", or "hybrid")
    
    Returns:
        DataFrame ordered by subject entity groups, with hybrid method preserving score-based ordering
    """
    if tuples_df.empty:
        return tuples_df
    
    if retrieval_method == "hybrid" and 'combined_score' in tuples_df.columns:
        # For hybrid method, sort by subject_node first, then by combined_score (descending) within each subject group
        grouped_df = tuples_df.sort_values(['subject_node', 'combined_score'], ascending=[True, False])
        return grouped_df
    else:
        grouped_df = tuples_df.sort_values(['subject_node', 'relation', 'object_node'])
        return grouped_df


# ============================================================================
# Logging and orchestration functions
# ============================================================================

def prepare_query_log(api_request_id, description: str, kg_results: Dict, retrieval_method: str, max_tuples: int, 
                     hybrid_merge_method: str) -> Dict:
    """Prepare query logging information"""
    query_log = {
        "api_request_id": api_request_id,
        "description": description,
        "graphrag_retrieval_method": retrieval_method,
        "max_tuples_chosen": max_tuples,
        "retrieved_tuple_para_ids": kg_results['relevant_tuples']['para_id'].unique().tolist(),
        "kg_tuple_ids": kg_results['relevant_tuples']['id'].unique().tolist(),
        "num_kg_tuples": len(kg_results['relevant_tuples']),
        "num_graph_nodes": kg_results['graph'].number_of_nodes() if kg_results['graph'] else 0,
        "num_graph_edges": kg_results['graph'].number_of_edges() if kg_results['graph'] else 0,
    }
    
    if retrieval_method == "hybrid":
        string_results = kg_results.get('string_results')
        canonical_results = kg_results.get('canonical_results')
        
        num_string_tuples = len(string_results['relevant_tuples']) if string_results else 0
        num_canonical_tuples = len(canonical_results['relevant_tuples']) if canonical_results else 0
        
        query_log.update({
            "hybrid_weights": kg_results['hybrid_weights'],
            "hybrid_merge_method": hybrid_merge_method,
            "num_string_tuples": num_string_tuples,
            "num_canonical_tuples": num_canonical_tuples,
        })
    
    return query_log


def _extract_ollama_text(llm_response: Any) -> str:
    """Best-effort extraction of response text from Ollama responses/wrappers."""
    try:
        # Wrapped object with `.response` being requests.Response
        if hasattr(llm_response, 'response') and hasattr(llm_response.response, 'json'):
            return llm_response.response.json().get("response", "")
        # Direct requests.Response
        if hasattr(llm_response, 'json'):
            return llm_response.json().get("response", "")
    except Exception:
        pass
    return str(llm_response)


def log_skip_mode(db, query: str, relevant_kg_tuples: pd.DataFrame, timing_info: Dict, 
                 query_log: Dict, llm_model: str):
    """Log results in skip mode"""
    logging.info(f"Query: {query}")
    logging.info(f"Retrieved {len(relevant_kg_tuples)} tuples:")
    for idx, row in relevant_kg_tuples.iterrows():
        logging.info(f"       [{idx}]. {row['subject_node']} --{row['relation']}--> {row['object_node']}")
    logging.info("SKIP MODE: No LLM response generated")
    
    add_rag_query_log(
        db, username='app_user', question=query, base_response="SKIP_MODE", 
        context_enhanced_response="SKIP_MODE", llm_model=llm_model,
        k_value=0, timing_info=timing_info, details=query_log
    )


def log_query_log_to_db(db, query: str, llm_response: Any, relevant_kg_tuples: pd.DataFrame, 
                   timing_info: Dict, query_log: Dict, llm_model: str):
    """Log results in normal mode"""
    add_rag_query_log(
        db, username='app_user', question=query, base_response="N/A", 
        context_enhanced_response=llm_response.response, llm_model=llm_model,
        k_value=0, timing_info=timing_info, details=query_log
    )
    
    logging.info(f"Query: {query}")
    logging.info(f"Retrieved {len(relevant_kg_tuples)} tuples:")
    for idx, row in relevant_kg_tuples.iterrows():
        logging.info(f"       [{idx}]. {row['subject_node']} --{row['relation']}--> {row['object_node']}")
    logging.info(f"Response:\n{llm_response.response}")


def log_api_request(db, query: str, llm_model: str, kg_results: Dict, llm_response: Any, 
                   timing_info: Dict, description: str, hybrid_merge_method: str,
                   score_threshold: float, max_tuples: int, llm_temperature: float):
    """Log results to database"""
    api_request_id = add_rag_api_request_retrieval(
        db=db, 
        model=llm_model, 
        query=query,
        para_id=kg_results['relevant_tuples']['para_id'].iloc[0],
        llm_response=llm_response, 
        response_time=timing_info['total_time'],
        description=description,
        details={
            "retrieval_method": kg_results.get('hybrid_merge_method', 'N/A'),
            "hybrid_merge_method": hybrid_merge_method,
            "score_threshold": score_threshold if hybrid_merge_method == "score_based" else "N/A",
            "llm_temperature": llm_temperature,
            "max_tuples_chosen": max_tuples
        }
    )
    return api_request_id


def log_api_request_ollama(db, query: str, llm_model: str, kg_results: Dict, llm_response: Any,
                           timing_info: Dict, description: str, hybrid_merge_method: str,
                           score_threshold: float, max_tuples: int, llm_temperature: float,
                           formatted_prompt: str) -> Optional[int]:
    """Log Ollama API request to database using wrapper.

    Returns the created `rag_api_requests.id` or None on failure.
    """
    api_request_id = add_rag_api_request_retrieval_ollama(
        db=db,
        model=llm_model,
        query=query,
        para_id=int(kg_results['relevant_tuples']['para_id'].iloc[0]),
        prompt_text=formatted_prompt,
        llm_response=llm_response,
        response_time=timing_info.get('total_time', timing_info.get('kg_retrieval_time', 0)),
        description=description,
        details={
            "retrieval_method": kg_results.get('hybrid_merge_method', 'N/A'),
            "hybrid_merge_method": hybrid_merge_method,
            "score_threshold": score_threshold if hybrid_merge_method == "score_based" else "N/A",
            "llm_temperature": llm_temperature,
            "max_tuples_chosen": max_tuples,
            "model_runner": "ollama"
        }
    )
    return api_request_id

def log_query_log_to_db_ollama(db, query: str, llm_response: Any, relevant_kg_tuples: pd.DataFrame,
                               timing_info: Dict, query_log: Dict, llm_model: str) -> None:
    """Log results in normal mode for Ollama runs using a wrapper.

    This extracts a plain text response from the Ollama response to store in `rag_query_log`.
    """
    response_text = _extract_ollama_text(llm_response)

    add_rag_query_log(
        db,
        username='app_user',
        question=query,
        base_response="N/A",
        context_enhanced_response=response_text,
        llm_model=llm_model,
        k_value=0,
        timing_info=timing_info,
        details=query_log
    )

    logging.info(f"Query: {query}")
    logging.info(f"Retrieved {len(relevant_kg_tuples)} tuples:")
    for idx, row in relevant_kg_tuples.iterrows():
        logging.info(f"       [{idx}]. {row['subject_node']} --{row['relation']}--> {row['object_node']}")
    logging.info(f"Response:\n{response_text}")
