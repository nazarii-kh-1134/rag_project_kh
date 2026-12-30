import json
import os
from typing import Any, Dict, Iterator, List

import chromadb
from sentence_transformers import SentenceTransformer

from src.config.config import settings

CHUNKED_DATA_FILE = settings.CHUNKED_DATA_FILE
LOCAL_MODEL_PATH = str(settings.LOCAL_MODEL_PATH)
BATCH_SIZE = settings.BATCH_SIZE
DB_PATH = settings.DB_PATH
COLLECTION_TITLE = settings.COLLECTION_TITLE

if not os.path.exists(LOCAL_MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {LOCAL_MODEL_PATH}")

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(
    name=COLLECTION_TITLE,
    metadata={"hnsw:space": "cosine"},
)
model = SentenceTransformer(LOCAL_MODEL_PATH)


def iter_data(file_path: str = CHUNKED_DATA_FILE) -> Iterator[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item.setdefault("id", f"line_{line_num}")
            yield item


def iter_batches(iterable: Iterator[Dict[str, Any]], batch_size: int) -> Iterator[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _clean_meta(value: Any) -> str | int | float | bool:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, ensure_ascii=False)


def vectorize_batch(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    texts = [item["text"] for item in batch]
    embeddings = model.encode(
        texts,
        batch_size=min(len(texts), 128),
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    output: List[Dict[str, Any]] = []
    for item, emb in zip(batch, embeddings):
        output.append({
            **item,
            "embedding": emb.tolist() if hasattr(emb, "tolist") else emb,
        })
    return output


def save_into_db(data: List[Dict[str, Any]]) -> None:
    if not data:
        return

    ids = [str(item["id"]) for item in data]
    texts = [item["text"] for item in data]
    embeddings = [item["embedding"] for item in data]
    metadatas = [
        {
            "doc_id": _clean_meta(item.get("doc_id")),
            "url": _clean_meta(item["url"]),
            "datetime": _clean_meta(item["datetime"]),
            "owner": _clean_meta(item["owner"]),

        }
        for item in data
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def vector_index(file_path: str = CHUNKED_DATA_FILE, batch_size: int = BATCH_SIZE) -> None:
    processed = 0
    for batch in iter_batches(iter_data(file_path), batch_size):
        vectorized = vectorize_batch(batch)
        save_into_db(vectorized)
        processed += len(vectorized)
        if processed % (batch_size * 10) == 0 or len(batch) < batch_size:
            print(f"Vectorized and save {processed} objects")


if __name__ == "__main__":
    vector_index()