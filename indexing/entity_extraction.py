import os
import pandas as pd
from tqdm import tqdm
import logging
import time
import sys
sys.path.append("/data/sonakshi/foundational-llm-models")
from backend import sett, postgres
from retrieval.utils import (
    GPT, 
    setup_logging, 
    fetch_paper_data_by_dois, 
    process_entity_tuples,
    add_rag_api_request,
    add_knowledge_graph_tuples,
    ENTITY_EXTRACTION_SYSTEM_PROMPT,
    ENTITY_EXTRACTION_SHOTS
)

# Configuration
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_NUM_SHOTS = 1
LOG_DIR = "rag/PHA_graphRAG/logs/ent_ext"
INPUT_FILE = "rag/data/pha/all-pha-papers-verified-1028.csv"
# "rag/data/pha/pha-113-ques/final_it1_501-1000_rag_PHA_58_dois_06032025.xlsx"

sett.load_settings("settings.yaml")
postgres.load_settings()
db = postgres.connect('polylit')

# Set up logging
setup_logging(LOG_DIR, f"pha_1028_dois_ent_ext_{DEFAULT_MODEL}")

def entity_extraction(model, temperature, text_chunk, para_id, doi, pid, shots, system_prompt):
    """Extract entity tuples from text using OpenAI API and save to database"""
    gpt = GPT(model=model, temperature=temperature)
    start_time = time.time()
    llm_response = gpt.prompt(text_chunk, shots, system_prompt)
    end_time = time.time()
    response_time = end_time - start_time

    # Check if response is valid
    if not llm_response.response or not isinstance(llm_response.response, str):
        logging.error(f"Invalid response from LLM for para_id {para_id}")
        return []

    entity_tuples = process_entity_tuples(response_text=llm_response.response)
    
    # Only save to database if we got valid tuples
    if entity_tuples:
        api_request_id = add_rag_api_request(
            db, model, temperature, para_id, shots, llm_response, response_time, len(entity_tuples),
            description="Entity extraction for knowledge graph construction"
        )
        
        if api_request_id is not None:
            add_knowledge_graph_tuples(db, model, temperature, entity_tuples, para_id, doi, pid, api_request_id)
    else:
        logging.warning(f"No valid entity tuples extracted from para_id {para_id}")
        
    return entity_tuples

def check_existing_extraction(db, model, para_id, description):
    """Check if entity extraction already exists for this combination"""
    query = """
    SELECT id FROM rag_api_requests 
    WHERE model = :model AND para_id = :para_id AND description = :description
    """
    result = postgres.raw_sql(query, {'model': model, 'para_id': para_id, 'description': description})
    return len(result) > 0

def is_valid_paragraph(text: str) -> bool:
    """Check if paragraph is valid for entity extraction"""
    if not text or not isinstance(text, str):
        return False
        
    # Remove whitespace and special characters
    cleaned_text = text.strip()
    
    # Check minimum length (e.g., at least 100 characters)
    if len(cleaned_text) < 100:
        logging.warning(f"Skipping - text too short: {cleaned_text}")
        return False
        
    # Check if it's just numbers or very simple text
    if cleaned_text.replace('.','').replace(',','').replace(' ','').isdigit():
        logging.warning(f"Skipping - text is just numbers: {cleaned_text}")
        return False
        
    # Check if it has at least a few words (e.g., 10 words)
    if len(cleaned_text.split()) < 10:
        logging.warning(f"Skipping - text is too short: {cleaned_text}")
        return False
        
    return True

def main(model=DEFAULT_MODEL, temperature=DEFAULT_TEMPERATURE, input_file=INPUT_FILE, n_shots=DEFAULT_NUM_SHOTS):
    """Main function to process paragraphs and extract entity triples"""
    logging.info(f"Starting entity extraction with model: {model}, temperature: {temperature}, n_shots: {n_shots}")
    
    if input_file.endswith('.xlsx') or input_file.endswith('.xls'):
        df = pd.read_excel(input_file)
    elif input_file.endswith('.csv'):
        df = pd.read_csv(input_file)
    else:
        raise ValueError(f"Unsupported file format. Input file must be .xlsx, .xls or .csv: {input_file}")
    unique_dois = [doi for doi in df['doi'].unique()]
    logging.info(f"Loaded {len(unique_dois)} unique DOIs from input file {input_file}")

    df = fetch_paper_data_by_dois(unique_dois)
    logging.info(f"Retrieved {len(df)} paragraphs from structured_paper_texts2 table")

    # Filter out unwanted sections
    filtered_sections = {
        'author', 'authors', 'references', 'reference', 'credit', 'credits',
        'acknowledgement', 'acknowledgements', 'acknowledgments', 'funding',
        'supplementary', 'supplemental', 'supporting information', 'additional information', 'ethics',
        'conflict', 'disclosure', 'data availability', 'funding', 'cite', 'competing', 'article', 'publisher',
        'rights', 'permission', 'interest'
    }
    df = df[~df['section'].str.lower().str.contains('|'.join(filtered_sections), na=False)]
    logging.info(f"After filtering unwanted sections, {len(df)} paragraphs remaining")

    total_processed = 0
    total_tuples = 0
    total_skipped = 0
    skipped_invalid_text = 0
    description = "Entity extraction for knowledge graph construction"
    
    for _, row in tqdm(df.iterrows(), desc="Processing paragraphs", total=len(df)):
        para_id = row['id']
        text_chunk = row['text']
        doi = row['doi']
        pid = row['pid']
        
        # Check if paragraph is valid for processing
        if not is_valid_paragraph(text_chunk):
            logging.warning(f"Skipping para_id {para_id}.")
            skipped_invalid_text += 1
            continue
        
        # Check if this combination has already been processed
        if check_existing_extraction(db, model, para_id, description):
            logging.info(f"Skipping already processed para_id: {para_id}")
            total_skipped += 1
            continue
            
        logging.info(f"Processing pid: {pid}, structured_paper_texts2 para_id: {para_id}")
        
        try:
            entity_tuples = entity_extraction(
                model, temperature, text_chunk, para_id, doi, pid, 
                ENTITY_EXTRACTION_SHOTS, ENTITY_EXTRACTION_SYSTEM_PROMPT
            )
            total_tuples += len(entity_tuples)
            total_processed += 1
            logging.info(f"Successfully processed para_id {para_id}, extracted {len(entity_tuples)} tuples")
        except Exception as e:
            logging.error(f"Failed to process para_id {para_id}: {e}")
            continue
    
    db.commit()
    logging.info(f"Processing complete. Processed {total_processed} paragraphs, skipped {total_skipped} paragraphs (+ {skipped_invalid_text} invalid text), extracted {total_tuples} total tuples")

if __name__ == "__main__":
    main() 