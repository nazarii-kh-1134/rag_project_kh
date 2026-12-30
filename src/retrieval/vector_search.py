import json
from typing import List
import chromadb
from sentence_transformers import SentenceTransformer
from src.config.config import settings

from src.ingest.prepare_dataset import TextProcessor


class VectorSearch:
    def __init__(self,
                 collection,
                 model: SentenceTransformer,
                 processor: TextProcessor):
        self.collection = collection
        self.model = model
        self.processor = processor

    def search(self, query: str,
               top_k: int = settings.VECTOR_TOP_K
               ) -> List:
        cleaned_q = self.processor.clean_text(query, test_length=False)
        if not cleaned_q or not cleaned_q.strip():
            return []

        formatted_query = f"{cleaned_q}"
        query_vector = self.model.encode(
            formatted_query,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_chunks = []
        if results and results["ids"] and len(results["ids"][0]) > 0:
            ids = results["ids"][0]
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            for chunk_id, doc_text, metadata, dist in zip(ids, documents, metadatas, distances):
                score = round(1.0 - float(dist), 4) if dist <= 1.0 else round(1.0 / (1.0 + float(dist)), 4)
                retrieved_chunks.append({
                    "id": chunk_id,
                    "text": doc_text,
                    "metadata": metadata,
                    "score": score
                })

        return retrieved_chunks

if __name__ == "__main__":



    chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

    text_processor = TextProcessor()

    k = 5

    vs = VectorSearch(
        collection=collection,
        model=SentenceTransformer(str(settings.LOCAL_MODEL_PATH)),
        processor=text_processor
    )

    hits = 0
    num = 0

    with open("../data/vector_qs.jsonl", 'r', encoding="utf-8") as f:
        for line in f:
            test_query = json.loads(line)

            num += 1

            found_chunks = vs.search(query=test_query['query'], top_k=k)

            for chunk in found_chunks:
                if test_query['relevant_chunk_id'] == chunk['id']:
                    hits += 1
                    break

    print(f"Found {hits} results in {k*num} chunks")
    recall_k = hits / num if num else 0.0
    print(f"Recall@{k}: {hits}/{num} ({recall_k:.2f})")
