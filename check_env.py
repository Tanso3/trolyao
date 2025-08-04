import os
from dotenv import load_dotenv

load_dotenv()

print("✅ Đang kiểm tra file .env...")
print("OPENAI_API_KEY:", os.getenv("OPENAI_API_KEY"))
print("QDRANT_HOST:", os.getenv("QDRANT_HOST"))
print("QDRANT_COLLECTION_NAME:", os.getenv("QDRANT_COLLECTION_NAME"))
