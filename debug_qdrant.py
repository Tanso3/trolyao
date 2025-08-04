
from qdrant_client import QdrantClient
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load biến môi trường
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Kiểm tra key
if not OPENAI_API_KEY:
    raise ValueError("❌ OPENAI_API_KEY không tồn tại. Kiểm tra file .env")

# Khởi tạo client
client_openai = OpenAI(api_key=OPENAI_API_KEY)
client_qdrant = QdrantClient(host="localhost", port=6333)

# Câu hỏi test
question = "nhiễu smartkey"

# Gọi API embedding
embedding = client_openai.embeddings.create(
    model="text-embedding-3-large",
    input=question
).data[0].embedding

print(f"🔍 Gọi Qdrant: tìm kiếm với embedding, độ dài: {len(embedding)}")

# Gọi Qdrant
search_results = client_qdrant.search(
    collection_name="he_tri_thuc",
    query_vector=embedding,
    limit=5
)

print("🔍 Kết quả từ Qdrant:")
for i, hit in enumerate(search_results, 1):
    print(f"--- Kết quả #{i} ---")
    print(f"Score: {hit.score}")
    print(f"Nội dung: {hit.payload}")
    print("-------------------")
