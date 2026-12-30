import chromadb
import pymorphy3

from src.config.config import settings

from src.retrieval.bm25 import BM25Search
from src.ingest.prepare_dataset import TextProcessor

text_processor = TextProcessor()
chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

morph = pymorphy3.MorphAnalyzer(lang='uk')

s = BM25Search(
    collection=collection,
    processor=text_processor,
    load_from_file=settings.BM25MODEL,
)


if __name__ == "__main__":
    query = input("Enter query: ")
    k = int(input("Enter k: "))
    if not k or not isinstance(k, int) or k < 0:
        print("Invalid input: now k = 5")
        k=5

    results = s.search(query=query, top_k=k)
    for rank, chunk in enumerate(
            sorted(results, key=lambda item: item["score"], reverse=True),
            start=1,
    ):
        print(f"{rank}. {chunk['text']}")
        print(f"Score: {chunk['score']}, id: {chunk['id']}")
        print('*'*20)
