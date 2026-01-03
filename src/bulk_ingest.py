import os
import sys
import logging
import pdfplumber

# Script'in bulunduğu klasörden 3 seviye yukarı çıkıp (api/rag/bulk_ingest.py -> edusummarizer) path'e ekle
current_dir = os.path.dirname(os.path.abspath(__file__)) # .../api/rag
project_root = os.path.dirname(os.path.dirname(current_dir)) # .../edusummarizer
sys.path.append(project_root)

# Debug için
print(f"Project Root added to path: {project_root}")

from api.rag.system import RAGSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def ingest_directory(directory_path):
    rag = RAGSystem()
    
    if not os.path.exists(directory_path):
        logger.error(f"Klasör bulunamadı: {directory_path}")
        return

    files = [f for f in os.listdir(directory_path) if f.lower().endswith('.pdf')]
    if not files:
        logger.warning("Klasörde hiç PDF yok.")
        return

    # === SMART CLEANING METODLARI ===
    def is_valid_page(text):
        """Sayfanın 'çöp' (sözlük, indeks, içindekiler) olup olmadığını kontrol eder."""
        if not text or len(text) < 100: return False # Çok kısa
        
        lines = text.split('\n')
        total_lines = len(lines)
        short_lines = sum(1 for line in lines if len(line.strip()) < 40) # 4-5 kelimeden az satırlar
        
        # Eğer satırların %60'ından fazlası kısaysa -> Muhtemelen Şiir, Sözlük veya İndekstir.
        # Ders kitaplarında düz yazı (paragraf) ana esastır.
        if total_lines > 10 and (short_lines / total_lines) > 0.6:
            return False 
            
        return True

    for filename in files:
        # 1. Duplicate Kontrolü (Incremental Update)
        # Kullanıcı "TEMİZ" istediği için bu sefer duplicate kontrolünü es geçip üzerine yazabiliriz
        # YA DA, RAG'ı komple silip baştan başlatacağımız için bu kontrol, sonraki eklemeler için çalışmalı.
        if rag.has_file(filename):
            logger.info(f"⏩ {filename} zaten veritabanında mevcut. Atlanıyor.")
            continue

        filepath = os.path.join(directory_path, filename)
        logger.info(f"📖 Okunuyor ve Analiz Ediliyor: {filename}")
        
        try:
            doc_chunks = [] 
            
            with pdfplumber.open(filepath) as pdf:
                # === SAYFA BİRLEŞTİRME & BUFFER MANTIĞI ===
                # Sayfa sayfa bölmek yerine, "Konu Bloğu" oluşturacağız.
                # Buffer dolana kadar (örn 2000 karakter) sayfaları/paragrafları birleştireceğiz.
                
                buffer = ""
                buffer_start_page = 1
                
                for page_num, page in enumerate(pdf.pages):
                    extracted = page.extract_text()
                    if not extracted: continue
                    
                    # Temizlik
                    extracted = extracted.strip()
                    if not is_valid_page(extracted):
                        continue # İndeks/Sözlük sayfası, atla.
                    
                    # Header/Footer Temizliği (Basit Heuristic: İlk/Son satır kısaysa ve rakam içeriyorsa at)
                    lines = extracted.split('\n')
                    if lines and len(lines[0]) < 10 and any(c.isdigit() for c in lines[0]):
                        lines = lines[1:]
                    if lines and len(lines[-1]) < 10 and any(c.isdigit() for c in lines[-1]):
                        lines = lines[:-1]
                    
                    cleaned_text = "\n".join(lines).strip()
                    if not cleaned_text: continue

                    # Buffer Yönetimi
                    # Eğer mevcut buffer + yeni sayfa < 2500 karakterse -> BİRLEŞTİR
                    if len(buffer) + len(cleaned_text) < 2500:
                        buffer += "\n\n" + cleaned_text
                    else:
                        # Buffer doldu (Büyük konu bloğu tamamlandı)
                        # Önce mevcut buffer'ı kaydet
                        chunk_label = f"[Kaynak: {filename}, Sayfa: {buffer_start_page}-{page_num}]"
                        full_chunk = f"{chunk_label}\n{buffer.strip()}"
                        doc_chunks.append(full_chunk)
                        
                        # Yeni Buffer Başlat
                        buffer = cleaned_text
                        buffer_start_page = page_num + 1

                # Son kalan buffer
                if buffer:
                    chunk_label = f"[Kaynak: {filename}, Sayfa: {buffer_start_page}-{len(pdf.pages)}]"
                    full_chunk = f"{chunk_label}\n{buffer.strip()}"
                    doc_chunks.append(full_chunk)
            
            if not doc_chunks:
                logger.warning(f"  ⚠️ {filename} içerik filtrelendi (Çöp/Boş).")
                continue
                
            # 3. Toplu Ingest
            success = rag.ingest_text_chunks(doc_chunks, doc_id=filename)
            
            if success:
                logger.info(f"  ✅ {filename} eklendi ({len(doc_chunks)} Semantik Blok).")
            else:
                logger.error(f"  ❌ {filename} eklenirken hata oluştu.")
                
        except Exception as e:
            logger.error(f"Dosya hatası ({filename}): {e}")

    logger.info("Tüm işlemler tamamlandı. RAG kullanıma hazır.")

if __name__ == "__main__":
    # Varsayılan yol: dataset/books_source
    default_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset', 'books_source')
    print(f"Hedef Klasör: {default_path}")
    ingest_directory(default_path)
