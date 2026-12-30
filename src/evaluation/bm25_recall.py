import chromadb
from src.config.config import settings

from src.ingest.prepare_dataset import TextProcessor
from src.retrieval.bm25 import BM25Search
import json

chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

text_processor = TextProcessor()

s = BM25Search(
    collection=collection,
    processor=text_processor,
    load_from_file=settings.BM25MODEL,
)



def check_recall(query_file: str, k: int):

    hits = 0
    num = 0

    with open(query_file, 'r', encoding="utf-8") as f:
        for line in f:
            test_query = json.loads(line)

            num += 1

            found_chunks = s.search(query=test_query['query'], top_k=k)

            for chunk in found_chunks:
                print(chunk['metadata']['doc_id'])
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
