import os
import json
import requests
from uuid import uuid4
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

# Load biến môi trường
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client_openai = OpenAI(api_key=OPENAI_API_KEY)

# Qdrant config
QDRANT_HOST = "http://localhost:6333"
COLLECTION_NAME = "he_tri_thuc"
DATA_FILE = "data/tri_thuc.json"

# 1️⃣ Kiểm tra file dữ liệu
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"❌ Không tìm thấy file: {DATA_FILE}")

# 2️⃣ Tải dữ liệu
with open(DATA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# 3️⃣ Tạo embedding mẫu để lấy kích thước
sample_text = data[0]["question"] + " " + data[0]["answer"]
sample_embedding = client_openai.embeddings.create(
    model="text-embedding-3-large",
    input=sample_text
).data[0].embedding
EMBEDDING_SIZE = len(sample_embedding)

# 4️⃣ Tạo collection nếu chưa có
client_qdrant = QdrantClient(url=QDRANT_HOST)

if not client_qdrant.collection_exists(collection_name=COLLECTION_NAME):
    client_qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE)
    )
    print(f"✅ Đã tạo collection mới: {COLLECTION_NAME}")
else:
    print(f"✅ Collection '{COLLECTION_NAME}' đã tồn tại.")

# 5️⃣ Tạo vector và đẩy lên
points = []
for idx, item in enumerate(data):
    combined_text = item["question"] + " " + item["answer"]
    embedding = client_openai.embeddings.create(
        model="text-embedding-3-large",
        input=combined_text
    ).data[0].embedding

    points.append({
        "id": str(uuid4()),
        "vector": embedding,
        "payload": {
            "question": item["question"],
            "answer": item["answer"],
            "text": combined_text
        }
    })

# 6️⃣ Đẩy dữ liệu vào Qdrant
url_upsert = f"{QDRANT_HOST}/collections/{COLLECTION_NAME}/points"
res = requests.put(url_upsert, json={"points": points})
print(f"✅ Đã gửi {len(points)} vectors đến Qdrant")
print(f"🔍 Kết quả lưu: {res.status_code} | {res.json()}")

# 7️⃣ Kiểm tra collection
info = client_qdrant.get_collection(collection_name=COLLECTION_NAME)
print(f"📊 Tổng số vector trong collection '{COLLECTION_NAME}': {info.points_count}")
