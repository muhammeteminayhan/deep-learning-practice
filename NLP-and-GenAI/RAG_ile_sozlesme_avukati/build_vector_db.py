import os, pickle, faiss, numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

index = faiss.read_index(r"./data/contract_faiss_index.faiss")
with open(r"./data/contract_chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

while True:
    question = input("Sorunuz (çıkmak için 'exit'): ")
    if question.lower() in ["exit", "quit", "q"]:
        break

    q = model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)

    k = 3
    distances, indices = index.search(q, k)

    retrieved = [chunks[i] for i in indices[0]]
    context = "\n\n----\n\n".join(retrieved)

    prompt = f"""
Sen bir sözleşme asistanısın.
SADECE aşağıdaki sözleşme parçalarına dayanarak cevap ver.
Eğer cevap metinde yoksa: "Bu bilgi sözleşme metninde bulunmuyor." de.

Sözleşme Parçaları:
{context}

Soru:
{question}

Cevap (kısa ve net) ve kullandığın madde başlıklarını da yaz:
"""

    resp = client.chat.completions.create(
        model="models/gpt-3.5-turbo",
        messages=[{"role":"user","content":prompt}],
        temperature=0.2
    )

    print("\nAI Assistant:\n", resp.choices[0].message.content.strip(), "\n")
