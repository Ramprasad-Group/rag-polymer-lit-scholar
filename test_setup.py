"""
Quick setup test. Run with: python test_setup.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

ok, fail = "  [OK]", "  [FAIL]"
errors = []

# 1. Files
print("\n=== Files ===")
for f in ["app/app.py", "app/inference.py", "retrieval/graph_matching.py",
          "retrieval/llm_utils.py", "retrieval/utils.py",
          "indexing/entity_extraction.py", "indexing/embed_corpus.py",
          "backend/__init__.py", "settings.yaml"]:
    exists = (ROOT / f).exists()
    print(f"{ok if exists else fail}  {f}")
    if not exists:
        errors.append(f"Missing: {f}")

# 2. Imports
print("\n=== Imports ===")
for mod in ["pandas", "numpy", "networkx", "nltk", "sentence_transformers",
            "tiktoken", "openai", "streamlit", "sqlalchemy", "psycopg2"]:
    try:
        __import__(mod)
        print(f"{ok}  {mod}")
    except ImportError as e:
        print(f"{fail}  {mod}: {e}")
        errors.append(str(e))

# 3. Backend imports
print("\n=== Backend ===")
try:
    from backend import sett, postgres
    print(f"{ok}  backend.sett, backend.postgres")
except Exception as e:
    print(f"{fail}  {e}")
    errors.append(str(e))

# 4. DB
print("\n=== DB connection ===")
try:
    sett.load_settings(str(ROOT / "settings.yaml"))
    postgres.load_settings()
    db = postgres.connect("polylit")
    print(f"{ok}  Connected")
    for t in ["papers", "knowledge_graph_entity_tuples", "vector_rag_embeddings", "rag_query_logs", "rag_api_requests"]:
        try:
            n = postgres.raw_sql(f"SELECT COUNT(*) AS n FROM {t}", {})[0].n
            print(f"{ok}  {t} ({n} rows)")
        except Exception as e:
            print(f"{fail}  {t}: {e}")
            errors.append(str(e))
except Exception as e:
    print(f"{fail}  {e}")
    errors.append(str(e))

# Summary
print("\n" + "="*40)
if not errors:
    print("All good! Run the app:\n\n    streamlit run app/app.py\n")
else:
    print(f"{len(errors)} issue(s) to fix:")
    for e in errors:
        print(f"  • {e}")
print("="*40)
