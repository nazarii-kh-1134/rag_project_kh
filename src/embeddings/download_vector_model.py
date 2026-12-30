from sentence_transformers import SentenceTransformer
from src.config.config import settings

if __name__ == "__main__":
    model = SentenceTransformer(settings.MODEL_NAME)
    model.save(settings.LOCAL_MODEL_PATH)
    print(f"Model {settings.MODEL_NAME} saved {settings.LOCAL_MODEL_PATH}")