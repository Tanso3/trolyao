from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from openai import OpenAI
import json
import os
from dotenv import load_dotenv

# Load biến môi trường từ file .env
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "tri_thuc")
EMBEDDING_SIZE = 3072
MAX_CHARS = 16000

# Kiểm tra API key
if not OPENAI_API_KEY:
    raise ValueError("❌ OPENAI_API_KEY không tồn tại. Kiểm tra file .env")

# Khởi tạo client
client_openai = OpenAI(api_key=OPENAI_API_KEY)
client_qdrant = QdrantClient(url=QDRANT_HOST)

# Tạo collection nếu chưa có
collections = client_qdrant.get_collections().collections
if COLLECTION_NAME not in [col.name for col in collections]:
    client_qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE)
    )
    print(f"✅ Đã tạo collection: {COLLECTION_NAME}")
else:
    print(f"✅ Collection '{COLLECTION_NAME}' đã tồn tại.")

# Quét tất cả các file JSON nhỏ
DATA_DIR = "data"
all_files = sorted([
    f for f in os.listdir(DATA_DIR)
    if f.startswith("tri_thuc_part_") and f.endswith(".json")
])

print(f"🔍 Tìm thấy {len(all_files)} file để xử lý: {all_files}")

for file_name in all_files:
    file_path = os.path.join(DATA_DIR, file_name)
    print(f"\n📂 Đang xử lý file: {file_name}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ Lỗi đọc file {file_name}: {e}")
        continue

    points = []
    for item in data:
        try:
            text = item["question"] + " " + item["answer"]
            if len(text) > MAX_CHARS:
                print(f"⚠️ Bỏ qua ID {item.get('id')} - quá dài ({len(text)} ký tự)")
                continue

            response = client_openai.embeddings.create(
                model="text-embedding-3-large",
                input=text
            )
            vector = response.data[0].embedding

            points.append(PointStruct(
                id=item["id"],
                vector=vector,
                payload={"question": item["question"], "answer": item["answer"]}
            ))
        except Exception as e:
            print(f"❌ Lỗi tạo embedding ID {item.get('id')}: {e}")

    # Gửi lên Qdrant
    if points:
        client_qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        print(f"✅ Đã upsert {len(points)} vectors từ {file_name} vào collection '{COLLECTION_NAME}'")
    else:
        print(f"⚠️ Không có vector nào được upsert từ {file_name}")

print("\n✅ Hoàn tất xử lý toàn bộ file.")
