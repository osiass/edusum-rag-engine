# EduSum RAG Kütüphanesi (Deep Retrieval Engine)

> **Lise Müfredatı İçin Yüksek Performanslı Erişim Artırılmış Üretim (RAG) Motoru**
> _Hibrit Arama, Katı Filtreleme ve Konuya Duyarlı Puanlama Mimarisi_

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS_CPU-green)
![Model](https://img.shields.io/badge/Embedding-MiniLM_L12_v2-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 🏗️ Teknik Mimari ve Modeller

Bu kütüphane, **standart RAG sistemlerinin ötesine geçmek** için özel olarak tasarlanmış 3 katmanlı bir geri getirme (retrieval) mimarisi kullanır.

### 1. Vektör Modelleme (Embedding)
- **Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Boyut (Dimensions):** 384
- **Amaç:** Çok dilli (Türkçe odaklı) anlamsal benzerlik yakalama. "Hücre bölünmesi" sorgusunu "Mitoz" içeren paragraflarla eşleştirebilir.

### 2. Vektör Veritabanı (Indexing)
- **Teknoloji:** `FAISS (Facebook AI Similarity Search)`
- **İndeks Tipi:** `IndexFlatIP` (Inner Product / Cosine Similarity).
- **Avantajı:** Milyonlarca vektör arasında milisaniyeler içinde "Kaba Kuvvet" (Brute-Force) kesinliğinde arama yapar.

### 3. Hibrit Arama ve "Fail-Safe" Mekanizması
Sadece vektör benzerliğine güvenmez.
- **Layer 1 (Semantic):** FAISS ile en yakın 15-30 aday getirilir.
- **Layer 2 (Lexical Guarantee):** Kullanıcının sorgusundaki kritik anahtar kelimeler (örn: "Kemosentez") adaylarda **aranır**.
- **Layer 3 (Global Fallback):** Eğer Vektör araması kritik kelimeyi kaçırırsa (Embeddings drift), sistem otomatik olarak **tüm veritabanını** (Global Scan) tarar ve kelimenin geçtiği tüm parçaları manuel olarak bulur.

---

## ⚙️ Algoritmik Özellikler

### Konu Ağırlıklı Puanlama (Subject Weighted Scoring)
Sıradan bir RAG "kelime benzerliğine" bakar. EduSum ise "Dersin Bağlamına" bakar.
Bir Biyoloji sorusu sorulduğunda:
- **Biyoloji** Kaynaklı Chunk: **+0.5 Puan** (Boost)
- **Fen Bilgisi** Kaynaklı Chunk: **+0.3 Puan** (Boost)
- **Edebiyat/Tarih** Kaynaklı Chunk: **x 0.2 Ceza** (Penalty - Eğer anahtar kelime yoksa)

### Unicode ve Metin Normalizasyonu
PDF kaynaklı bozuk metinler (`KE\nM O S E N\nTEZ`) özel bir `NFKD` + `Regex` boru hattı (pipeline) ile temizlenir, böylece arama motoru asla ıskalamaz.

---

## 📦 Kurulum

```bash
pip install -r requirements.txt
```

## 💻 Kullanım

```python
from src.system import RAGSystem

# Bellek içi (In-Memory) veya Diskten İndeks Yükleme
rag = RAGSystem()

# Sorgu
sonuclar = rag.search("Kemosentez nedir?", top_k=3)

# Çıktı Analizi
for res in sonuclar:
    print(f"📄 Belge ID: {res['doc_id']}")
    print(f"📊 Skor: {res['score']:.4f} (Raw + Bonus)")
    print(f"📝 İçerik: {res['chunk'][:100]}...")
```

---
*EduSum Projesi'nin kalbidir.*
