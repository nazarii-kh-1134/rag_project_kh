from typing import List, Dict

import chromadb

from src.retrieval.vector_search import VectorSearch
from src.retrieval.bm25 import BM25Search
from src.config.config import settings



class HybridSearch:
    def __init__(self,
                 vector_searcher: VectorSearch,
                 bm25_searcher: BM25Search):


        self.vector_searcher = vector_searcher
        self.bm25_searcher = bm25_searcher

    def _process_results(self,
                         rrf_map: Dict,
                         results: List[Dict],
                         rank_key: str,
                         rrf_k: int) -> Dict:


        for rank, item in enumerate(results, start=1):
            doc_id = item["id"]
            score = 1.0 / (rrf_k + rank)

            if doc_id not in rrf_map:
                rrf_map[doc_id] = {
                    "chunk": item,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None
                }

            rrf_map[doc_id]["rrf_score"] += score
            rrf_map[doc_id][rank_key] = rank

        return rrf_map

    def search(self, query: str,
               top_k: int = settings.VECTOR_TOP_K,
               rrf_k: int = settings.RRF_K) -> List:


        vector_results = self.vector_searcher.search(query=query, top_k=top_k)
        bm25_results = self.bm25_searcher.search(query=query, top_k=top_k)

        rrf_map = {}
        rrf_map = self._process_results(rrf_map, bm25_results, rank_key="sparse_rank", rrf_k=rrf_k)
        rrf_map = self._process_results(rrf_map, vector_results, rank_key="dense_rank", rrf_k=rrf_k)

        sorted_chunks = sorted(
            rrf_map.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        hybrid_results = []
        for item in sorted_chunks[:top_k]:
            chunk_data = item["chunk"]

            hybrid_results.append({
                "id": chunk_data["id"],
                "text": chunk_data["text"],
                "metadata": chunk_data.get("metadata", {}),
                "rrf_score": round(item["rrf_score"], 6),
                "dense_rank": item["dense_rank"],
                "sparse_rank": item["sparse_rank"]
            })

        return hybrid_results

if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    from src.ingest.prepare_dataset import TextProcessor

    query = "Чи відбулась розмова президентами України та Китаю"


    chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)
    text_processor = TextProcessor()

    vs = VectorSearch(
        collection=collection,
        model=SentenceTransformer(str(settings.LOCAL_MODEL_PATH)),
        processor=text_processor
    )

    bm25 = BM25Search(
        collection=collection,
        processor=text_processor,
        load_from_file=settings.BM25MODEL,
    )

    hs = HybridSearch(
        vector_searcher=vs,
        bm25_searcher=bm25,
    )

    result = hs.search(query=query,)
