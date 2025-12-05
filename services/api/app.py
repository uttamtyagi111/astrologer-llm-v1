# services/api/app.py
import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from services.chart_engine.chart_calc import compute_chart
from sentence_transformers import SentenceTransformer
import chromadb
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Config
MODEL_PATH = os.environ.get("MODEL_PATH", "./models/checkpoints/llama3-astro")
EMBED_MODEL = "all-MiniLM-L6-v2"

app = FastAPI()
# load embeddings + chroma
client = chromadb.Client()
collection = client.get_collection("astrology_docs")
embedder = SentenceTransformer(EMBED_MODEL)

# load model & tokenizer for generation (device_map auto)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, device_map="auto", trust_remote_code=True)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if next(model.parameters()).is_cuda else -1)

class Query(BaseModel):
    dob: str
    tob: str
    lat: float
    lon: float
    question: str

def build_prompt(chart, retrieved_docs, question):
    facts = "Chart Facts:\n"
    for p,v in chart.items():
        facts += f"{p}: {v['deg']:.2f}° (sign {v['sign']})\n"
    docs_text = "\n\n".join([f"Source: {d['metadata']['source']}\n{d['document']}" for d in retrieved_docs])
    prompt = f"""You are Uttam's Astrologer Assistant — an expert in Vedic astrology.
Provide: 1-line summary, chart facts used, detailed explanation, remedies (if any), and confidence score 0-1.

{facts}

Relevant texts:
{docs_text}

User question:
{question}

Answer:"""
    return prompt

@app.post("/v1/analyze")
def analyze(q: Query):
    try:
        chart = compute_chart(q.dob, q.tob, q.lat, q.lon)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    # retrieve top-k docs from chroma by embedding similarity
    emb = embedder.encode(q.question)
    results = collection.query(query_embeddings=[emb], n_results=3, include=["metadatas","documents"])
    retrieved = []
    for i,doc in enumerate(results['documents'][0]):
        retrieved.append({"document": doc, "metadata": results['metadatas'][0][i]})
    prompt = build_prompt(chart, retrieved, q.question)
    outputs = pipe(prompt, max_new_tokens=400, do_sample=False)
    text = outputs[0]["generated_text"] if isinstance(outputs[0], dict) else outputs[0][0]["generated_text"]
    return {"answer": text, "chart": chart, "sources": [r['metadata'] for r in retrieved]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
