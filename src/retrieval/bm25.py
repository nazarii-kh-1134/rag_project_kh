import os
import pickle
from typing import List
import chromadb
from rank_bm25 import BM25Okapi
from src.config.config import settings

import pymorphy3
from src.ingest.prepare_dataset import TextProcessor


class BM25Search:
    def __init__(self, collection,
                 processor: TextProcessor,
                 load_from_file: str | None = None,):
        self.collection = collection
        self.processor = processor
        self.bm25 = None
        self.tokenized_data = None

        try:
            data = self.collection.get(include=["documents", "metadatas"])
        except Exception:
            print("BM25: Failed to load collection")
            raise

        self.documents = data["documents"]
        self.metadatas = data["metadatas"]
        self.ids = data["ids"]

        if load_from_file and os.path.exists(load_from_file):
            self.load_model(load_from_file)
        else:
            print('Creating BM25 model')
            self.create_model(save_to_file=load_from_file)

    def create_model(self, save_to_file: str | None = None):


        self.tokenized_data = [self.processor.lemmatize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(self.tokenized_data)
        if save_to_file:
            self.save_model(save_to_file)

    def load_model(self, file: str):
        with open(file, "rb") as f:
            data = pickle.load(f)

        if data["ids"] != self.ids:
            print("BM25: Collection mismatch, rebuilding model...")
            self.create_model(save_to_file=file)
            return

        self.tokenized_data = data["tokenized_data"]
        self.bm25 = data["bm25"]

    def save_model(self, file: str):
        if not self.bm25 or not self.tokenized_data:
            raise RuntimeError("BM25 model is not initialized")

        os.makedirs(os.path.dirname(file), exist_ok=True)
        model_data = {
            "ids": self.ids,
            "tokenized_data": self.tokenized_data,
            "bm25": self.bm25,
        }
        with open(file, "wb") as f:
            pickle.dump(model_data, f)

    def search(self, query: str, top_k: int = settings.BM25_TOP_K) -> List:

        cleaned_q = self.processor.clean_text(query, test_length=False)
        if not cleaned_q or not cleaned_q.strip():
            return []

        tokenized_query = self.processor.lemmatize(cleaned_q)
        if not tokenized_query or not self.bm25:
            return []

        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:

                results.append({
                    "id": self.ids[idx],
                    "text": self.documents[idx],
                    "metadata":{
                        "doc_id": self.metadatas[idx]['doc_id'],
                        "url": self.metadatas[idx]['url'],
                        "owner": self.metadatas[idx]['owner'],
                        "datetime": self.metadatas[idx]['datetime'],
                    },

                    "score": round(score, 4)
                })

        return results
if __name__ == "__main__":
    text_processor = TextProcessor()
    chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

    # pip install pymorphy3-dicts-uk
    morph = pymorphy3.MorphAnalyzer(lang='uk')

    s = BM25Search(
        collection=collection,
        processor=text_processor,
        load_from_file=settings.BM25MODEL,
    )

    query = "Чи відбулась розмова президентами України та Китаю"
    result = s.search(query=query)

    for rank, chunk in enumerate(result, start=1):
        print(chunk)
        print(f"\n--- # {rank} ---")
        print(f"Doc-ID: {chunk['doc_id']}")
        print(f"Score: {chunk['score']}")
        print(f"Text:{chunk['text']}\n")
