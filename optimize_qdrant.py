from qdrant_client import QdrantClient

# Kết nối tới Qdrant
client = QdrantClient(url="http://localhost:6333")

# Ép tối ưu collection
client.optimize(collection_name="he_tri_thuc", wait=True)

print("✅ Đã tối ưu collection 'he_tri_thuc'")
