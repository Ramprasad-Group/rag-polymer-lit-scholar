import sys
sys.path.append("/data/sonakshi/foundational-llm-models")

from transformers import AutoModel, AutoTokenizer
from backend import sett, postgres
from backend.postgres.orm import Papers, PaperTexts, VectorRAGEmbedding
import os
import logging
import datetime
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
from sentence_transformers import SentenceTransformer

# Load settings and connect to DB
sett.load_settings("settings.yaml")
postgres.load_settings()
db = postgres.connect('polylit')

# Setup logger
LOG_DIR = "rag/PHA_vectorRAG/logs/"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"log_pha_section_based_emb_1028_DOIs_{datetime.datetime.now().strftime('%Y%m%d')}.log")

logging.shutdown()
logging.root.handlers = []
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] - %(message)s",
    filemode="w",
)
logging.info("Logger initialized and writing to file.")

##Load model and tokenizer
# model = AutoModel.from_pretrained('jinaai/jina-embeddings-v2-base-en', trust_remote_code=True)
# tokenizer = AutoTokenizer.from_pretrained('jinaai/jina-embeddings-v2-base-en')

# Load the model
model = SentenceTransformer("Qwen/Qwen3-Embedding-4B")
logging.info("Loaded model and tokenizer.. Qwen3-Embedding-4B")

# Fetch paper paragraphs
def fetch_data_by_dois(dois):
    query = '''
    SELECT * FROM structured_paper_texts2 spt2
    WHERE spt2.doi IN :dois
    ORDER BY spt2.id
    '''
    return postgres.raw_sql(query, {'dois': tuple(dois)})

# Normalize and group paragraphs by section hierarchy
def group_paragraphs_by_section_hierarchy(paragraphs):
    """
    Groups paragraphs by section hierarchy.
    - Level 1 sections (e.g. "Introduction") are grouped by name.
    - Level 2 sections (e.g. "Results - A") group all children that start with that prefix.
    """
    from collections import defaultdict

    def get_parts(section):
        return [s.strip() for s in section.split(" - ")] if section else None
    grouped = defaultdict(list)

    for row in paragraphs:
        parts = get_parts(row.section)
        pid = row.pid

        if parts is None:
            # Handle case where no section is defined
            key = (pid, f"no_section_{row.id}")
        elif len(parts) == 1:
            # Group all "Introduction", "Conclusion", etc.
            key = (pid, parts[0])
        else:
            # Group by top 2 levels: e.g., "Results and Discussion - Mechanical Properties"
            key = (pid, " - ".join(parts[:2]))

        grouped[key].append((row.section.strip() if row.section else "", row.text.strip(), row.id))
        
    
    result = []

    # sections to filter out
    filtered_sections = {'author', 'authors', 'references', 'reference', 'credit', 'credits', 
                        'acknowledgement', 'acknowledgements', 'acknowledgments', 'funding',
                        'supplementary', 'supplemental', 'supporting information', 'additional information', 'ethics', 
                        'conflict', 'disclosure', 'data availability', 'funding', 'cite', 'competing', 'article', 'publisher',
                        'rights', 'permission', 'interest'}

    for (pid, group_section), items in grouped.items():
        # Skip if section contains filtered words
        if any(word.lower() in group_section.lower() for word in filtered_sections):
            print(f"Skipping section {group_section} for pid: {pid}")
            continue
            
        # Build nested structure for subsection headers
        seen_subs = set()
        text_blocks = []
        para_ids = []

        for subsection, text, para_id in items:
            # Skip if subsection contains filtered words
            if any(word.lower() in subsection.lower() for word in filtered_sections):
                print(f"Skipping subsection {subsection} for pid: {pid}")
                continue
                
            if subsection != group_section and subsection not in seen_subs:
                parts = subsection.split(" - ")
                if len(parts) > 2:
                    leaf_section = " - ".join(parts[2:]).strip()
                else:
                    leaf_section = parts[-1].strip()
                text_blocks.append(f"- {leaf_section}")
                seen_subs.add(subsection)
            text_blocks.append(text)
            para_ids.append(para_id)

        if text_blocks:  # Only add if there is content after filtering
            full_text = f"{group_section}\n" + "\n".join(text_blocks)
            result.append({
                "pid": pid,
                "section": group_section,
                "para_ids": para_ids,
                "text": full_text
            })

    return result


# Process grouped paragraphs and store embeddings
def process_batch(batch):
    grouped = group_paragraphs_by_section_hierarchy(batch)
    processed_count = 0

    for item in tqdm(grouped, desc="Processing clumped sections", total=len(grouped)):
        try:
            existing = VectorRAGEmbedding().get_one(
                db, {'pid': item["pid"], 'section_name': item["section"]}
            )
            if existing:
                logging.info(f"Skipping pid: {item['pid']} section: {item['section']}")
                continue

            embedding = model.encode(item["text"])
            obj = VectorRAGEmbedding()
            obj.pid = item["pid"]
            obj.section_name = item["section"]
            obj.section_text = item["text"]
            obj.para_ids = item["para_ids"]
            obj.embedding_type = 'Qwen3-Embedding-4B'
            obj.embedding = embedding
            obj.insert(db)

            logging.info(f"Inserted embedding for pid: {item['pid']}, section: {item['section']}")
            processed_count += 1

            if processed_count % 10 == 0:
                db.commit()
                logging.info(f"Db commit. {processed_count} records.")

        except Exception as e:
            logging.error(f"Error processing pid: {item['pid']}, section: {item['section']}: {e}")

    db.commit()
    logging.info(f"Db commit. Processed {len(grouped)} clumped section entries.")


def main():
    # input_file = "rag/data/pha/final_it1_501-1000_rag_PHA_58_dois_06032025.xlsx" 
    # df = pd.read_excel(input_file)

    input_file = "rag/data/pha/all-pha-papers-verified-1028.csv"
    df = pd.read_csv(input_file)
    unique_dois = [doi for doi in df['doi'].unique()]
    
    logging.info(f"Starting processing for {len(unique_dois)} unique papers...")
    batch = fetch_data_by_dois(unique_dois)
    process_batch(batch)

if __name__ == "__main__":
    main()
