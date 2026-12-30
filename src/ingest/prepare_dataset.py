import hashlib

import orjson
import pymorphy3
from diskcache import Index
import os
from src.config.config import settings
import emoji
import re
from typing import Dict, List
import json




class TextProcessor:
    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer(lang='uk')

    def clean_text_from_file(self, file: str, output_file: str | None = None) -> List:


        cleaned_data = []

        with open(file, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line = json.loads(line)
                cleaned_text = self.clean_text(line['text'])
                if not cleaned_text:
                    continue

                line['text'] = cleaned_text
                cleaned_data.append(line)

                if output_file:
                    with open(output_file, 'a', encoding='utf-8') as of:
                        line_json = json.dumps(line, ensure_ascii=False)
                        of.write(line_json + '\n')
        return cleaned_data

    def clean_text(self, text: str,
                   min_chars: int = settings.MIN_DOC_LENGTH_CHARS,
                   test_length: bool = True) -> str | None:
        if test_length and len(text) < min_chars:
            return None

        if isinstance(text, bytes):
            text = text.decode("utf-8")

        text = text.lower()
        text = re.sub(r'[^a-zA-Zа-яА-ЯіїєґІЇЄҐ0-9\s.,!?;:()\-"\'«»„“”–—%]', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = emoji.replace_emoji(text, replace='')
        return text

    def lemmatize(self, text: str) -> List[str]:
        words = re.findall(r'\b\w+\b', text.lower())
        return [self.morph.parse(w)[0].normal_form for w in words if len(w) > 2]

    def chunk_text(self, text: str, doc_id: str) -> List:
        cleaned = self.clean_text(text)
        if not cleaned:

            return []

        words = cleaned.split()
        if len(words) < settings.MIN_DOC_LENGTH_WORDS:

            return []

        overlap = settings.CHUNK_SIZE * settings.CHUNK_OVERLAP_PERCEN // 100
        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(words):
            end = start + settings.CHUNK_SIZE
            chunk_str = " ".join(words[start:end])
            chunks.append({
                "id": f"{doc_id}_c{chunk_idx}",
                "doc_id": doc_id,
                "chunk_index": chunk_idx,
                "text": chunk_str
            })
            chunk_idx += 1
            start += (settings.CHUNK_SIZE - overlap)

        return chunks

    def chunk_dataset(self, dataset: List) -> List[Dict]:

        chunked_data = []
        for item in dataset:

            chunked_item = self.chunk_text(item['text'], item['id'])
            if chunked_item:
                chunked_data.extend(chunked_item)

                for chunk in chunked_item:
                    chunk['datetime'] = item['datetime']
                    chunk['url'] = item['url']
                    chunk['owner'] = item['owner']

        return chunked_data

    def save_docs(self, docs : List[Dict], out_path: str):
        with open(out_path, "w", encoding="utf-8") as f:

            _cnt = 0
            for doc in docs:
                if not doc:
                    continue
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                _cnt += 1

                if _cnt >= settings.DATASET_MAX_SIZE:
                    break

            print(f'Total saved docs: {_cnt}')

    @staticmethod
    def deduplicate_file(input_path: str, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        seen = Index('./cache_temp')
        with open(input_path, "rb") as infile, open(output_path, "ab") as outfile:
            for line in infile:
                line = line.strip()
                if not line:
                    continue
                data = orjson.loads(line)
                h = hashlib.sha256(data['text'].encode()).digest()
                if h not in seen:
                    seen[h] = True
                    outfile.write(orjson.dumps(data) + b"\n")
        seen.clear()

if __name__ == '__main__':
    text_processor = TextProcessor()

    clean_text = text_processor.clean_text_from_file(settings.INPUT_DATA_FILE)

    dataset = text_processor.chunk_dataset(clean_text)

    text_processor.save_docs(dataset, settings.CHUNKED_DATA_FILE)



