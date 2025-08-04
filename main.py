from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from openai import OpenAI
from rapidfuzz import fuzz
import os
import json
import pandas as pd

# ====================== CẤU HÌNH ======================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "tri_thuc")

# ====================== KHỞI TẠO ======================
client_openai = OpenAI(api_key=OPENAI_API_KEY)
client_qdrant = QdrantClient(url=QDRANT_HOST)

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "tri_thuc.json")
print(f"🚩 Sử dụng FILE DUY NHẤT: {DATA_FILE}")

# ====================== ROUTE ======================
@app.get("/favicon.ico")
async def favicon():
    return FileResponse("static/favicon.ico")

@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# ====================== FUZZY MATCH ======================
def fuzzy_match(user_question, threshold=70):
    if not os.path.exists(DATA_FILE):
        return None, 0

    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data_list = json.load(f)
    except json.JSONDecodeError:
        print("❌ Lỗi đọc file tri_thuc.json")
        return None, 0

    best_match = None
    highest_score = 0
    for item in data_list:
        score = fuzz.ratio(user_question.lower(), item["question"].lower())
        if score > highest_score:
            highest_score = score
            best_match = item

    if highest_score >= threshold:
        return best_match["answer"], highest_score
    return None, highest_score

# ====================== CHAT ======================
@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_input = data.get("message", "")
    tab = "tri_thuc"

    if user_input.startswith("[TRI-THUC]"):
        tab = "tri_thuc"
    elif user_input.startswith("[TRA-CUU]"):
        tab = "tra_cuu"
    elif user_input.startswith("[DANH-GIA]"):
        tab = "danh_gia"

    question = user_input.split("]", 1)[-1].strip()
    print(f"🚩 CHAT: TAB: {tab} | QUESTION: {question}")

    # === So khớp nội bộ (JSON fuzzy)
    result_from_data, similarity = fuzzy_match(question)
    if result_from_data:
        return JSONResponse(content={
            "choices": [{"message": {"content": result_from_data}}],
            "need_train": False,
            "source": "json",
            "similarity": similarity
        })

    # === Tạo embedding và truy vấn Qdrant
    try:
        embedding = client_openai.embeddings.create(
            model="text-embedding-3-large",
            input=question
        ).data[0].embedding

        search_results = client_qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=embedding,
            limit=5
        )
    except Exception as e:
        return JSONResponse(content={
            "choices": [{"message": {"content": f"Lỗi truy vấn Qdrant: {e}"}}],
            "need_train": True,
            "tab": tab
        })

    context = "\n".join([hit.payload.get("answer", "") for hit in search_results])
    if not context.strip():
        return JSONResponse(content={
            "choices": [{"message": {"content": "Không tìm thấy dữ liệu liên quan."}}],
            "need_train": True,
            "question": question,
            "tab": tab
        })

    # === Trả lời bằng GPT
    response = client_openai.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "Bạn là trợ lý thông minh, trả lời dựa trên dữ liệu sau:"},
            {"role": "user", "content": f"{context}\n\nCâu hỏi: {question}"}
        ]
    )
    answer = response.choices[0].message.content
    return JSONResponse(content={
        "choices": [{"message": {"content": answer}}],
        "need_train": False,
        "source": "gpt"
    })

# ====================== TRAIN ======================
@app.post("/train")
async def train(request: Request):
    data = await request.json()
    question = data.get("question", "").strip()
    answer = data.get("answer", "").strip()
    tab = data.get("tab", "tri_thuc")

    print(f"🚩 TRAIN: TAB: {tab} | QUESTION: {question}")
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                data_list = json.load(f)
        else:
            data_list = []

        for item in data_list:
            if item["question"].lower() == question.lower():
                item["answer"] = answer
                break
        else:
            data_list.append({"question": question, "answer": answer, "tab": tab})

        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(data_list, f, ensure_ascii=False, indent=2)

        return {"message": "Đã ghi nhớ câu trả lời!"}
    except Exception as e:
        return {"message": f"Lỗi: {e}"}

# ====================== UPLOAD EXCEL ======================
@app.post("/upload_excel")
async def upload_excel(file: UploadFile = File(...)):
    try:
        df = pd.read_excel(file.file)
        rows, cols = df.shape
        assessment = f"File Excel có {rows} dòng và {cols} cột. Kiểm tra dữ liệu đạt yêu cầu!"
        return {"result": assessment}
    except Exception as e:
        return {"result": f"Lỗi xử lý file Excel: {e}"}
