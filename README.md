# EduSum RAG Kutuphanesi

> **Egitim Icerikleri icin Gelismis Erişim Artırılmış Üretim (RAG)**
> _Lise Ders Kitapları icin Yuksek Hassasiyetli, Konu Duyarlı ve Hatasız Erişim Sistemi_

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FAISS](https://img.shields.io/badge/FAISS-CPU-green)
![SentenceTransformers](https://img.shields.io/badge/Models-MiniLM-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## Genel Bakis

**EduSum RAG**, egitim PDF'lerinin (Biyoloji, Fizik, Edebiyat vb.) karmasikligini yonetmek icin tasarlanmis ozel bir erisim motorudur. Siradan RAG sistemlerinin aksine **dokuman baglamini** anlar, **kati anahtar kelime filtrelemesi** uygular ve **sayisal alan iceriklerini** (Biyoloji/Fizik) alakasiz eslesmelere tercih eder.

Sistem, **bir anahtar kelime veritabanında varsa, embedding modeli basarisiz olsa bile bulunacagini** garanti eder.

---

## Temel Ozellikler

### 1. Melez Arama Mimarisi (Hybrid Search)
Semantik Aramanin hizi ile Kelime Bazli (Lexical) Aramanin kesinligini birlestiriyoruz.
- **FAISS (IndexFlatIP):** Yuksek hizli kosinus benzerligi aramasi icin.
- **Global Fallback Taramasi:** Eger semantik arama basarisiz olursa, sistem otomatik olarak tum veritabanini (5000+ parca) anahtar kelime eslesmeleri icin tarar. **Sifir veri kaybi garantisi.**

### 2. Konu Agirlikli Puanlama
Sistem hangi ders kitabinin onemli oldugunu bilir.
- **Biyoloji/Fen Bonusu:** Biyoloji dosyalari icin `+0.5` Puan Artisi.
- **Kimya/Fizik Bonusu:** `+0.3` Puan Artisi.
- **Alakasiz Cezalar:** Edebiyat/Din Kulturu sonuclari, eger temel bilimsel terimleri icermiyorsa agir sekilde cezalandirilir (`* 0.2`).

### 3. Kati Filtreleme ve Guclu Normalizasyon
- **Anahtar Kelime Garantisi:** Kullanici "Kemosentez" ararsa, sonuclar *mutlaka* bu kelimeyi icermek zorundadir.
- **Unicode Temizligi:** PDF kaynakli `KE\nMOSEN\nTEZ` gibi hatalari eslesme oncesinde NFKD normalizasyonu ile duzeltir.

---

## Mimari

```mermaid
graph TD
    A[Kullanici Sorgusu] --> B(Normalizasyon);
    B --> C{Anahtar Kelime Var mi?};
    C -- Evet --> D[FAISS Aramasi];
    C -- Hayir --> E[Sadece Semantik];
    D --> F[Puanlama Motoru];
    F --> G{Esik Deger Kontrolu};
    G -- Gecerli --> H[Sonuc Listesi];
    G -- Gecersiz --> I{Global Fallback?};
    I -- Evet --> J[Tum DB Taramasi];
    J --> H;
    I -- Hayir --> K[Bos Sonuc];
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanim

```python
from src.system import RAGSystem

# Baslat
rag = RAGSystem()

# Arama
results = rag.search("Kemosentez nedir?", top_k=3)

for res in results:
    print(f"Dokuman: {res['doc_id']} | Skor: {res['score']:.2f}")
    print(res['chunk'])
```

## Proje Yapisi

- `src/system.py`: Temel RAG motoru (Singleton).
- `src/bulk_ingest.py`: PDF isleyici ve indeks olusturucu.
- `faiss_store.index`: Vektor veritabani.

---
*Egitim icin gelistirildi.*
