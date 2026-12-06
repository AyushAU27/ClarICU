"""
ClarICU: Clinical Guideline RAG Retriever
Embeds and indexes clinical guidelines into a FAISS vector store using all-MiniLM-L6-v2.
Provides semantic retrieval grounded in official definitions (Sepsis-3, SOFA, NEWS2).
"""
import os
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Set offline mode so Hugging Face doesn't retry network connections
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
from claricu.rag.knowledge_base import GUIDELINE_CHUNKS

INDEX_DIR = str(Path(__file__).resolve().parent.parent / "artifacts" / "rag")
os.makedirs(INDEX_DIR, exist_ok=True)
INDEX_PATH = os.path.join(INDEX_DIR, "guidelines.faiss")
METADATA_PATH = os.path.join(INDEX_DIR, "metadata.json")

class GuidelineRetriever:
    _instance = None
    
    def __init__(self):
        self.chunks = GUIDELINE_CHUNKS
        self.embedder = None
        self.index = None
        self._initialize()

    def _initialize(self):
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
            
            # Load lightweight embedding model
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            texts = [f"{c['title']}: {c['text']}" for c in self.chunks]
            
            embeddings = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            dim = embeddings.shape[1]
            
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings.astype("float32"))
            
            # Save index and metadata
            faiss.write_index(self.index, INDEX_PATH)
            with open(METADATA_PATH, "w", encoding="utf-8") as f:
                json.dump(self.chunks, f, indent=2)
            self.mode = "faiss"
            print(f"RAG vector index built and saved successfully with {len(self.chunks)} guideline chunks.")
        except Exception as e:
            print(f"Notice: Initializing keyword-semantic fallback for RAG ({e})")
            self.mode = "keyword"

    def retrieve(self, query, top_k=2):
        if self.mode == "faiss" and self.embedder is not None and self.index is not None:
            q_emb = self.embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
            distances, indices = self.index.search(q_emb.astype("float32"), top_k)
            
            results = []
            for score, idx in zip(distances[0], indices[0]):
                if idx >= 0 and idx < len(self.chunks):
                    item = dict(self.chunks[idx])
                    item["similarity_score"] = float(score)
                    results.append(item)
            return results
        else:
            # Fallback keyword relevance search
            q_words = set(query.lower().replace(",", " ").replace(":", " ").split())
            scored = []
            for chunk in self.chunks:
                match_count = sum(1 for w in q_words if w in chunk["text"].lower() or any(w in t.lower() for t in chunk["tags"]))
                scored.append((match_count, chunk))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [dict(item[1], similarity_score=0.85 if item[0] > 0 else 0.5) for item in scored[:top_k]]

def get_retriever():
    if GuidelineRetriever._instance is None:
        GuidelineRetriever._instance = GuidelineRetriever()
    return GuidelineRetriever._instance

if __name__ == "__main__":
    retriever = get_retriever()
    test_q = "elevated serum lactate and hypotension mean arterial pressure"
    docs = retriever.retrieve(test_q, top_k=2)
    print(f"\nQuery: '{test_q}'")
    for d in docs:
        print(f"[{d['guideline']}] {d['title']} (Score: {d.get('similarity_score', 0):.4f})")
        print(d['text'][:150] + "...\n")
