import requests

# 🔑 Thay key của bạn vào đây
OOPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Endpoint Embedding
url = "https://api.openai.com/v1/embeddings"

# Header HTTP
headers = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "Content-Type": "application/json"
}

# Payload (dữ liệu test)
payload = {
    "model": "text-embedding-3-large",
    "input": "Tôi muốn tạo vector embedding từ câu này"
}

# Gửi request POST
response = requests.post(url, headers=headers, json=payload)

# Kết quả
print("Status Code:", response.status_code)
print("Response JSON:")
print(response.json())
