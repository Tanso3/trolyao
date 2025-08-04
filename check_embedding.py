from openai import OpenAI
import os

# Thay thế bằng API Key của bạn
client = OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

try:
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input="Kiểm tra model embedding"
    )
    print("✅ Thành công: Tài khoản có quyền sử dụng text-embedding-3-large.")
except Exception as e:
    print("❌ Lỗi:", e)
