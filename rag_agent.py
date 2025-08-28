import os
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

import chromadb
from chromadb.utils import embedding_functions
from chromadb.config import Settings

from utils import file_sha1, chunk_text

@dataclass
@dataclass
class RAGConfig:
    data_dir: str
    persist_dir: str
    collection_name: str = "documents"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_chars: int = 200
    overlap: int = 50



class RAGAgent:
    def __init__(self, cfg: RAGConfig):
        self.cfg = cfg
        self.log = logging.getLogger("RAGAgent")
        os.makedirs(cfg.persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=cfg.persist_dir, settings=Settings(allow_reset=False))
        self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=cfg.model_name)
        self.collection = self.client.get_or_create_collection(name=cfg.collection_name, embedding_function=self.emb_fn)

    def crawl_and_index(self) -> None:
        self.log.info("Starting crawl: %s", self.cfg.data_dir)
        doc_paths: List[str] = []
        for root, _, files in os.walk(self.cfg.data_dir):
            for fn in files:
                if fn.lower().endswith(".txt"):
                    doc_paths.append(os.path.join(root, fn))
        if not doc_paths:
            self.log.warning("No .txt files found under %s", self.cfg.data_dir)
            return

        for path in doc_paths:
            try:
                fhash = file_sha1(path)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                chunks = chunk_text(text, self.cfg.max_chars, self.cfg.overlap)
                if not chunks:
                    self.log.debug("Empty after chunking: %s", path)
                    continue

                existing = set(self._find_existing_ids_by_prefix(fhash))
                to_add_docs, to_add_ids, to_add_meta = [], [], []
                for i, ch in enumerate(chunks):
                    cid = f"{fhash}::chunk:{i}"
                    if cid in existing:
                        continue
                    to_add_docs.append(ch)
                    to_add_ids.append(cid)
                    to_add_meta.append({"source": os.path.abspath(path), "chunk_index": i, "file_sha1": fhash})

                if to_add_docs:
                    self.collection.add(documents=to_add_docs, ids=to_add_ids, metadatas=to_add_meta)
                    self.log.info("Indexed %s (new chunks: %d)", path, len(to_add_docs))
                else:
                    self.log.info("Skipped %s (already indexed)", path)
            except Exception as e:
                self.log.exception("Failed indexing %s: %s", path, e)

        self.log.info("Crawl complete")

    def _find_existing_ids_by_prefix(self, prefix: str) -> List[str]:
        try:
            q = self.collection.get(where={"file_sha1": prefix}, include=["metadatas", "documents", "ids"])
            return q.get("ids", []) or []
        except Exception:
            return []

    def search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        self.log.debug("RAG search: %r", query)
        res = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]  # fixed
        )
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        ids = res.get("ids", [[]])[0]  # ✅ still available

        answer_snippets, citations = [], []
        for doc, meta, dist, cid in zip(docs, metas, dists, ids):
            if not doc:
                continue
            answer_snippets.append(doc.strip())
            src = meta.get("source")
            if src and src not in citations:
                citations.append(src)

        combined = "\n---\n".join(answer_snippets[:3]) if answer_snippets else "No relevant content found in local documents."
        return {"answer": combined, "citations": citations}

