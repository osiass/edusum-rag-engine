import os
import faiss
import numpy as np
import pickle
import unicodedata
import re
from threading import Lock
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)

class RAGSystem:
    _instance = None
    MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    EMBEDDING_DIM = 384

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGSystem, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized: return
        
        logger.info("[RAG] Sistem başlatılıyor...")
        try:
            # Model Tek Bir Yerden Yönetiliyor
            self.embedder = SentenceTransformer(self.MODEL_NAME)
            self.dimension = self.EMBEDDING_DIM
            
            # Thread Safety Lock
            self.lock = Lock()
            
            # Paths
            base_dir = os.path.dirname(os.path.abspath(__file__))
            self.index_path = os.path.join(base_dir, "faiss_store.index")
            self.meta_path = os.path.join(base_dir, "faiss_meta.pkl")

            # Load or Init
            self.index = None
            self.chunks = [] 
            self.doc_map = [] 
            self.ingested_files = set()

            if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
                self.load_from_disk()
            else:
                self._create_new_index()
            
            self._initialized = True
        except Exception as e:
            logger.error(f"[RAG] KRİTİK HATA - Başlatma hatası: {e}")
            self._initialized = False

    def _create_new_index(self):
        # Cosine Similarity için IndexFlatIP (Inner Product) + Normalize
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = [] 
        self.doc_map = [] 
        self.ingested_files = set()
        logger.info("[RAG] Yeni (boş) veritabanı oluşturuldu.")

    def _normalize_text(self, text):
        """
        Gelişmiş Metin Normalizasyonu
        """
        if not text: return ""
        text = unicodedata.normalize("NFKD", text)
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^a-zçğıöşü0-9 ]", "", text)
        return text.strip()

    def save_to_disk(self):
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.meta_path, 'wb') as f:
                pickle.dump({
                    'chunks': self.chunks, 
                    'doc_map': self.doc_map,
                    'ingested_files': self.ingested_files
                }, f)
            logger.info(f"[RAG] Kaydedildi. (Index Size: {self.index.ntotal})")
        except Exception as e:
            logger.error(f"[RAG] Kaydetme hatası: {e}")

    def load_from_disk(self):
        try:
            logger.info(f"[RAG] Diskten yükleniyor... ({self.index_path})")
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, 'rb') as f:
                data = pickle.load(f)
                self.chunks = data['chunks']
                self.doc_map = data['doc_map']
                self.ingested_files = data.get('ingested_files', set())
            
            if self.index.ntotal == 0:
                logger.warning("[RAG] Index yüklendi ama BOŞ! (ntotal=0)")
            else:
                logger.info(f"[RAG] BAŞARILI. ({self.index.ntotal} chunk, {len(self.ingested_files)} dosya)")
                
        except Exception as e:
            logger.error(f"[RAG] Yükleme hatası: {e}")
            logger.warning("[RAG] Hata nedeniyle yeni index oluşturuluyor...")
            self._create_new_index()

    def has_file(self, filename):
        return filename in self.ingested_files

    def ingest_text_chunks(self, text_chunks, doc_id="unknown"):
        if not self._initialized: return False
        if not text_chunks: return False
        
        try:
            if self.has_file(doc_id):
                logger.info(f"[RAG] {doc_id} zaten mevcut.")
                return True
            
            embeddings = self.embedder.encode(text_chunks, normalize_embeddings=True)
            embeddings = np.array(embeddings).astype('float32')
            
            with self.lock:
                self.index.add(embeddings)
                current_len = len(self.chunks)
                for i, chunk in enumerate(text_chunks):
                    self.chunks.append(chunk)
                    self.doc_map.append({
                        "doc_id": doc_id,
                        "chunk_id": current_len + i,
                        "source_type": "text/pdf" 
                    })
                
                self.ingested_files.add(doc_id)
                self.save_to_disk()
                
            logger.info(f"[RAG] {doc_id} eklendi (+{len(text_chunks)}).")
            return True
            
        except Exception as e:
            logger.error(f"[RAG] Ingest hatası ({doc_id}): {e}")
            return False

    def ingest_text(self, text, doc_id="unknown", chunk_size=1000, overlap=200):
        # Backward compatibility wrapper - artık kullanılmamalı
        return False

    def search(self, query, top_k=5, threshold=0.35, debug=True):
        """
        Global Keyword Fallback (FAISS Bypass) Modeli
        """
        if not self._initialized or self.index.ntotal == 0:
            logger.warning("[RAG] Index boş. Arama yapılamıyor.")
            return []
            
        try:
            # 1. Hazırlık ve Normalizasyon
            safe_query = self._normalize_text(query)
            fetch_k = top_k * 30 
            
            if debug:
                logger.info(f"[RAG-DEBUG] Sorgu (Raw): '{query}' -> Norm: '{safe_query}'")

            # Keyword Tokenizasyonu
            stop_words = {"bu", "şu", "o", "bir", "ve", "veya", "için", "ile", "de", "da", "mı", "mi", "mu", "mü", "nedir", "nasıldır", "ne", "kim", "hangi"}
            query_tokens = [w for w in safe_query.split() if len(w) > 3 and w not in stop_words]
            keywords_exist = len(query_tokens) > 0

            # 2. Vektör Arama (Standart)
            query_vector = self.embedder.encode([query], normalize_embeddings=True)
            query_vector = np.array(query_vector).astype('float32')
            
            distances, indices = self.index.search(query_vector, fetch_k)
            
            # 3. FAISS Sonuçlarını İşle
            candidates = []
            faiss_has_any_match = False

            for i in range(fetch_k):
                idx = indices[0][i]
                if idx == -1: continue 
                
                raw_score = float(distances[0][i])
                chunk_text = self.chunks[idx]
                meta = self.doc_map[idx]
                doc_name = meta.get("doc_id", "unknown").lower()
                
                norm_chunk = self._normalize_text(chunk_text)
                
                # Konu Bonusu
                subject_bonus = 0.0
                if "biyo" in doc_name: subject_bonus = 0.5 
                elif any(x in doc_name for x in ["kimya", "fen", "fizik"]): subject_bonus = 0.3 
                
                # Match Check
                has_keyword_match = False
                matched_words = []
                
                if keywords_exist:
                    for token in query_tokens:
                        if token in norm_chunk:
                            matched_words.append(token)
                            has_keyword_match = True
                else:
                    has_keyword_match = True 

                if has_keyword_match:
                    faiss_has_any_match = True
                    final_score = raw_score + subject_bonus + 0.3
                else:
                    final_score = (raw_score + subject_bonus) * 0.2

                # Debug Log
                if debug and i < 5: 
                     logger.info(f"[RAG-DEBUG] match={has_keyword_match} final={final_score:.2f} file={meta.get('doc_id')}")

                # Filtreleme
                passed = False
                if has_keyword_match: passed = True # KURAL 1
                elif final_score >= threshold: passed = True # KURAL 2
                
                if passed:
                    candidates.append({
                        "chunk": chunk_text,
                        "doc_id": meta.get("doc_id", "unknown"),
                        "score": final_score,
                        "original_score": raw_score,
                        "matched_keywords": matched_words,
                        "debug_info": "FAISS_HIT"
                    })

            # 4. Sıralama
            candidates.sort(key=lambda x: x["score"], reverse=True)
            results = candidates[:top_k]
            
            # === 5. GLOBAL KEYWORD FALLBACK (FAISS Bypass) ===
            # Eğer FAISS sonuçlarının HİÇBİRİNDE match yoksa ve elimizde sonuç yoksa
            # Veya results tamamen boşsa
            
            # FAISS başarısız addediliyor eğer:
            # 1. keywords_exist=True
            # 2. Results boş geldi VEYA results var ama içinde keyword geçen yok (alakasız dolmuş)
            
            should_run_global_scan = False
            
            if keywords_exist:
                if not results:
                    should_run_global_scan = True
                else:
                    # Results var ama hepsi match=False mı?
                    if not any(r["matched_keywords"] for r in results):
                        should_run_global_scan = True

            if should_run_global_scan:
                logger.warning(f"[RAG-FALLBACK-GLOBAL] FAISS yetersiz kaldı. TÜM VERİTABANI taranıyor ({len(self.chunks)} chunk)...")
                
                keyword_hits = []
                
                for i, chunk_text in enumerate(self.chunks):
                    norm_chunk = self._normalize_text(chunk_text)
                    
                    # Match Check
                    matched_words = []
                    has_match = False
                    for token in query_tokens:
                        if token in norm_chunk:
                            has_match = True
                            matched_words.append(token)
                            # Bir tane yeter ama hepsine bakabiliriz
                    
                    if has_match:
                        meta = self.doc_map[i]
                        doc_name = meta.get("doc_id", "unknown").lower()
                        
                        # Skorlama (Global scan'de bulunanlar altındır)
                        base_score = 1.0 # Sabit yüksek skor
                        
                        subj_bonus = 0.0
                        if "biyo" in doc_name: subj_bonus = 0.5
                        elif any(x in doc_name for x in ["kimya", "fen"]): subj_bonus = 0.3
                        
                        final_score = base_score + subj_bonus
                        
                        keyword_hits.append({
                            "chunk": chunk_text,
                            "doc_id": meta.get("doc_id", "unknown"),
                            "score": final_score,
                            "original_score": 0.0, # Embedding yok
                            "matched_keywords": matched_words,
                            "debug_info": "GLOBAL_SCAN_HIT"
                        })
                
                logger.info(f"[RAG-FALLBACK-GLOBAL] Bulunan chunk sayısı: {len(keyword_hits)}")
                
                if keyword_hits:
                    # En iyilerini seç
                    keyword_hits.sort(key=lambda x: x["score"], reverse=True)
                    results = keyword_hits[:top_k]
                    
            return results

        except Exception as e:
            logger.error(f"[RAG] Arama hatası: {e}")
            return []
