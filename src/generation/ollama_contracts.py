import json
import re
from typing import List

from src.retrieval.hybrid import HybridSearch
from src.retrieval.bm25 import BM25Search
from src.retrieval.vector_search import VectorSearch
from sentence_transformers import SentenceTransformer

import chromadb
from src.ingest.prepare_dataset import TextProcessor
from prompt import RAGGenerator

from src.config.config import settings

OLLAMA_MODEL_NAME = "qwen2.5:7b"
query_file = '../../tests/eval-set.jsonl'


test_queries = [
    "чи справді іран накопичує ядерну зброю",
]

chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
collection = chroma_client.get_collection(name=settings.COLLECTION_TITLE)

CITATION_RE = re.compile(r"Джерело\s+(\d+)\s*-\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)



def get_and_validate_ollama_results(context: List, query: str, searcher: RAGGenerator) -> dict:

    errors = []
    cited_ids = []
    answer = searcher.generate(query=query, context_chunks=context)['answer']
    # answer = 'У рамках проєкту "армія дронів" підготували 10 тисяч операторів бальнокомплексних безпілотних летальних апаратів (БПЛА) [Джерело 1 - 16023005_c0, Джерело 2 - 16023039_c0, Джерело 4 - 16022943_c0]. Також відбувається формування ударних рот БПЛА у складі сил оборони [Джерело 3 - 16022426_c0].'


    matches = [(num, cid) for num, cid in CITATION_RE.findall(answer)]

    # print(matches)

    context_ids = [item['id'] for item in context]
    # print(context_ids)

    for num, cid in matches:
        if not cid or cid == '':
            errors.append(f'Джерело {num} без посилання')
        if not cid in context_ids:
            errors.append(f'Вигадане джерело id {cid}')
        else:
            cited_ids.append(cid)


    res = {
        "is_valid": bool(matches) and not errors,
        "cited_ids": list(dict.fromkeys(cited_ids)),
        "errors": errors,
    }
    print('query:', query)
    print('answer: ', answer)
    print(res)
    print('*'*10)
    return res






if __name__ == "__main__":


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

    rs = RAGGenerator(
        model_name=OLLAMA_MODEL_NAME
    )

    k = 5

    with open(query_file, 'r', encoding="utf-8") as f:
        for line in f:
            test_query = json.loads(line)
            context = hs.search(query=test_query['query'], top_k=k)


            results = get_and_validate_ollama_results(context, test_query['query'], rs)


