from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

client = QdrantClient(url="http://localhost:6333")

collection_name = "he_tri_thuc"

if not client.collection_exists(collection_name=collection_name):
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=3072,
            distance=Distance.COSINE
        )
    )
    print(f"✅ Đã tạo collection `{collection_name}`")
else:
    print(f"✅ Collection `{collection_name}` đã tồn tại.")
