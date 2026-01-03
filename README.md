# EduSum RAG Kutuphanesi (Deep Retrieval Engine)

> **Lise Mufredati Icin Yuksek Performansli Erisim Artirilmis Uretim (RAG) Motoru**
> _Hibrit Arama, Kati Filtreleme ve Konuya Duyarli Puanlama Mimarisi_

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS_CPU-green)
![Model](https://img.shields.io/badge/Embedding-MiniLM_L12_v2-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## Teknik Mimari ve Modeller

Bu kutuphane, **standart RAG sistemlerinin otesine gecmek** icin ozel olarak tasarlanmis 3 katmanli bir geri getirme (retrieval) mimarisi kullanir.

### 1. Vektor Modelleme (Embedding)
- **Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Boyut (Dimensions):** 384
- **Amac:** Cok dilli (Turkce odakli) anlamsal benzerlik yakalama. "Hucre bolunmesi" sorgusunu "Mitoz" iceren paragraflarla eslestirebilir.

### 2. Vektor Veritabani (Indexing)
- **Teknoloji:** `FAISS (Facebook AI Similarity Search)`
- **Indeks Tipi:** `IndexFlatIP` (Inner Product / Cosine Similarity).
- **Avantaji:** Milyonlarca vektor arasinda milisaniyeler icinde "Kaba Kuvvet" (Brute-Force) kesinliginde arama yapar.

### 3. Hibrit Arama ve "Fail-Safe" Mekanizmasi
Sadece vektor benzerligine guvenmez.
- **Katman 1 (Semantik):** FAISS ile en yakin 15-30 aday getirilir.
- **Katman 2 (Sozcuksel Garanti):** Kullanicinin sorgusundaki kritik anahtar kelimeler (orn: "Kemosentez") adaylarda **aranir**.
- **Katman 3 (Global Fallback):** Eger Vektor aramasi kritik kelimeyi kacirirsa (Embeddings drift), sistem otomatik olarak **tum veritabanini** (Global Scan) tarar ve kelimenin gectigi tum parcalari manuel olarak bulur.

---

## Algoritmik Ozellikler

### Konu Agirlikli Puanlama (Subject Weighted Scoring)
Siradan bir RAG "kelime benzerligine" bakar. EduSum ise "Dersin Baglamina" bakar.
Bir Biyoloji sorusu soruldugunda:
- **Biyoloji** Kaynakli Chunk: **+0.5 Puan** (Boost)
- **Fen Bilgisi** Kaynakli Chunk: **+0.3 Puan** (Boost)
- **Edebiyat/Tarih** Kaynakli Chunk: **x 0.2 Ceza** (Penalty - Eger anahtar kelime yoksa)

### Unicode ve Metin Normalizasyonu
PDF kaynakli bozuk metinler (`KE\nM O S E N\nTEZ`) ozel bir `NFKD` + `Regex` boru hatti (pipeline) ile temizlenir, boylece arama motoru asla iskalamaz.

---

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanim

```python
from src.system import RAGSystem

# Bellek ici (In-Memory) veya Diskten Indeks Yukleme
rag = RAGSystem()

# Sorgu
sonuclar = rag.search("Kemosentez nedir?", top_k=3)

# Cikti Analizi
for res in sonuclar:
    print(f"Belge ID: {res['doc_id']}")
    print(f"Skor: {res['score']:.4f} (Raw + Bonus)")
    print(f"Icerik: {res['chunk'][:100]}...")
```

---
*EduSum Projesi'nin kalbidir.*
