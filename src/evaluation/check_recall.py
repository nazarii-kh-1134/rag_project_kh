import chromadb
from src.config.config import settings

from src.ingest.prepare_dataset import TextProcessor
from sentence_transformers import SentenceTransformer
from src.retrieval.vector_search import VectorSearch
import json

chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

text_processor = TextProcessor()

vs = VectorSearch(
    collection=collection,
    model=SentenceTransformer(str(settings.LOCAL_MODEL_PATH)),
    processor=text_processor
)



def check_recall(query_file: str, k: int):

    hits = 0
    num = 0

    with open(query_file, 'r', encoding="utf-8") as f:
        for line in f:
            test_query = json.loads(line)

            num += 1

            found_chunks = vs.search(query=test_query['query'], top_k=k)

            for chunk in found_chunks:

                if test_query['relevant_chunk_id'] == chunk['id']:
                    hits += 1
                    break

    print(f"Found {hits} results in {k * num} chunks")
    recall_k = hits / num if num else 0.0
    print(f"Recall@{k}: {hits}/{num} ({recall_k:.4f})")

if __name__ == "__main__":
    query_file = '../../tests/eval-set.jsonl'

    check_recall(query_file, 5)
    check_recall(query_file, 10)
