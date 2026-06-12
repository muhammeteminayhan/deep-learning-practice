"""
problem tanimi: sözleşme asistanı
    -  kullanıcının yüklediği bir sözleşme aşamasından içerik çıkartır
    -  bu içeriği vektörel olarak temsil edelim yani (embedding)
    -  kullanıcı sorularını al, sonra git db den bilgiyi getir, sonra git gpt 3.5 ile cevapla

kullandığın teknolojiler
    -  embedding: metni vektörel olarak temsil et
    -  vektör veritabanı: FAISS
    -  LLM: GPT-3.5: metin üretimi ve cevaplama

RAG: REtrieval Augmented Generation: dil modellerine bilgi desteği sağlayan bir teknik
    - kullanıcı sorusunu al, ilgili veritabanından bilgiyi getir, sonra bu bilgiyi kullanarak cevap üret
    - kullanıcı sorusu embedding e dönüştürülür, faiss üzerinden en alakalı içerik(chunks) getirilir
    - augmentation: zenginleştirme, bulunan metin parçaları llm' nin anlayabileceği şekile dönüştürülür
    - generation: llm bu zenginleştirilmiş bilgi ile cevap üretir
        1. tarih
        2. ücret
        3. taraflar x firma - y firma

plan program
    - sözleşme belgesinin yüklenmesi
    - metin çıkarma ve parçalama
    - embedding ve faiss ile vector db oluşturma
    - soru cevap sistemi

install libraries

import libraries

"""

import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI

# load environment variables
load_dotenv()

# openai api anahtarının ortam değişkeninden alınması
openai_api_key = os.getenv("OPENAI_API_KEY")

# openai istemcisinin oluşturulması
client = OpenAI(api_key=openai_api_key)

# sentence transformer modeli yükleme
model = SentenceTransformer('all-MiniLM-L6-v2')

# faiss index dosyasını yükle
index = faiss.read_index(".\data\contract_faiss_index.faiss")

# chunk verilerini yükle
with open(".\data\contract_chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# soru sorma fonksiyonu
while True:

    # kullanıcıdan soru al
    question = input("Sorunuz (çıkmak için 'exit' yazın): ")

    # çıkış kontrolü
    if question.lower() in ["exit", "quit", "q"]:
        print("Çıkılıyor...")
        break

    # sorunun embedding'ini oluştur
    question_embedding = model.encode([question])

    # faiss index üzerinde en yakın 3 chunk'ı bul
    k = 3
    distances, indices = index.search(np.array(question_embedding), k)

    # bulunan chunk'ları al
    retrieved_chunks = [chunks[i] for i in indices[0]] # ilk satırdaki chunklar
    context = "\n ---- \n".join(retrieved_chunks)

    # llm'ye gönderilecek prompt'u oluştur
    prompt = f"""
    You're a contract assistant. Based on the contract context below,
    answer the user's question clearly.

    Context:
    {context}
    
    User Question:
    {question}

    Answer:
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages= [{"role": "user", "content": prompt}],
        temperature=0.2
    )

    print("AI Assistant Cevabı: \n", response.choices[0].message.content.strip())