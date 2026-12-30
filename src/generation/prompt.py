import textwrap
from typing import List, Dict

import ollama

OLLAMA_MODEL_NAME = "qwen2.5:7b"
from src.config.config import settings


class RAGGenerator:

    def __init__(self, model_name: str = OLLAMA_MODEL_NAME):
        self.model_name = model_name

    def generate(self, query: str, context_chunks: List) -> Dict:


        if not context_chunks:
            return {"answer": settings.FALLBACK_ANSWER, "prompt": None}

        formatted_context = "\n\n".join([
            f"[Джерело {idx+1} - {c['id']}]\n{c['text']}"
            for idx, c in enumerate(context_chunks)
        ])

        prompt = f"""Ти — аналітичний помічник. Відповідай суворо українською мовою, спираючись ВИКЛЮЧНО на наданий КОНТЕКСТ.

            ІНСТРУКЦІЇ:
            1. Використовуй лише факти з КОНТЕКСТУ. Не додумай нічого від себе.
            2. ОБОВ'ЯЗКОВО вказуй номери джерел у квадратних дужках (у форматі, [Джерело 1 - id]), коли наводиш факт.
            3. Якщо у КОНТЕКСТІ немає відповіді на питання, виведи повідомлення без жодних доповнень: "На жаль, у наданій базі знань немає інформації про це."
            
            КОНТЕКСТ:
            {formatted_context}
            
            ПИТАННЯ:
            {query}
            
            ВІДПОВІДЬ:
        """


        prompt = textwrap.dedent(prompt)
        try:
            res = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": 0.0,
                    "seed": 42,
                    "top_k": 1,
                    "top_p": 1.0,
                },
            )
            answer = res["message"]["content"]
        except Exception as e:
            answer = f"Ollama Error: {str(e)}"

        return {"answer": answer, "prompt": prompt}


if __name__ == "__main__":

    from src.retrieval.hybrid import HybridSearch
    from src.retrieval.bm25 import BM25Search
    import chromadb
    from src.ingest.prepare_dataset import TextProcessor
    from src.retrieval.vector_search import VectorSearch
    from sentence_transformers import SentenceTransformer



    test_query = input('Query: ')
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


    print("\n" + "=" * 80)
    print(f"QUERY: {q}")
    print("=" * 80)



    retrieved_chunks = hs.search(query=test_query,)

    print(retrieved_chunks)

    rs = RAGGenerator(
        model_name=OLLAMA_MODEL_NAME
    )

    result = rs.generate(query=test_query, context_chunks=retrieved_chunks)

    print("\nANSWER:")

    print(result["answer"])