import chromadb
from src.config.config import settings

from src.ingest.prepare_dataset import TextProcessor
from sentence_transformers import SentenceTransformer
from vector_search import VectorSearch


chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

text_processor = TextProcessor()

vs = VectorSearch(
    collection=collection,
    model=SentenceTransformer(str(settings.LOCAL_MODEL_PATH)),
    processor=text_processor
)

if __name__ == "__main__":
    query = input("Enter query: ")
    k = int(input("Enter k: "))
    if not k or not isinstance(k, int) or k < 0:
        print("Invalid input: now k = 5")
        k=5

    results = vs.search(query=query, top_k=k)
    for rank, chunk in enumerate(
            sorted(results, key=lambda item: item["score"], reverse=True),
            start=1,
    ):
        print(f"{rank}. {chunk['text']}")
        print(f"Score: {chunk['score']}, id: {chunk['id']}")
        print('*'*20)


