from fastapi import FastAPI
from pydantic import BaseModel

from advanced_offline_rag import AdvancedOfflineRAG

app = FastAPI()

rag = AdvancedOfflineRAG()

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "Offline RAG Running"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(request: QueryRequest):
    return rag.ask(request.question)