"""Vector index with incremental corpus updates (no rebuild) and hybrid retrieval.

Storage
  * Chroma (via ``langchain-chroma``) holds chunk text, embeddings and metadata.
  * ``manifest.json`` maps every source file to its SHA-256 and chunk ids.
  * ``records.json`` holds the structured fields extracted from every document.

Incremental sync (Ninja 1)
  ``sync()`` hashes the files on disk and compares them with the manifest:
    new file      -> parse, embed, add
    changed file  -> delete its old chunk ids, embed and add the new ones
    deleted file  -> delete its chunk ids (and its record)
    unchanged     -> nothing; no embedding work
  Chunk ids are deterministic (``<doc_id>::<n>``) so deletes are exact. The
  vector DB is never rebuilt; only the touched documents cost embeddings.

Retrieval
  ``dense``  - MiniLM embeddings in Chroma (cosine),
  ``bm25``   - keyword ranking (good for ids like "order 10248"),
  ``hybrid`` - reciprocal-rank fusion of the two (default).
  The ACL filter is applied inside both retrievers (pre-filtering).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import acl, config, llm
from .parsers import ParsedDoc, load_pdf

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
MONTH_RE = re.compile(r"(?<!\d)(20\d\d)-(0[1-9]|1[0-2])(?!\d)")
ORDER_RE = re.compile(r"\b1[01]\d{3}\b")
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
TYPE_HINTS = [
    ("purchase order", "purchase_order"), ("invoice", "invoice"), ("billed", "invoice"),
    ("shipping", "shipping_order"), ("shipped", "shipping_order"), ("shipper", "shipping_order"),
    ("ship ", "shipping_order"), ("employee", "shipping_order"), ("handled", "shipping_order"),
    ("stock", "stock_report"), ("units sold", "stock_report"),
    ("dashboard", "sales_dashboard"), ("chart", "sales_dashboard"),
]


def query_metadata(query: str) -> dict:
    """Self-query step: pull explicit identifiers out of the question.

    Embeddings are poor at exact identifiers ("order 10248" vs "order 10295"),
    so ids, months and document-type words become metadata boosts.
    """
    q = query.lower()
    months = {m.group(0) for m in MONTH_RE.finditer(q)}
    for i, name in enumerate(MONTHS):
        for y in re.findall(rf"{name}\s+(20\d\d)", q):
            months.add(f"{y}-{i + 1:02d}")
    types = []
    for word, t in TYPE_HINTS:
        if word in q and t not in types:
            types.append(t)
    return {"order_ids": sorted(set(ORDER_RE.findall(q))), "months": sorted(months), "doc_types": types}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class MiniLMEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 (ONNX, CPU) wrapped as a LangChain ``Embeddings``.

    Runs locally, so ingestion and retrieval need no API key.
    """

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._fn = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@dataclass
class Hit:
    doc: Document
    score: float
    rank: int

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata["chunk_id"]

    @property
    def doc_id(self) -> str:
        return self.doc.metadata["doc_id"]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DocIndex:
    def __init__(self, store_dir: Path | None = None, collection: str | None = None) -> None:
        from langchain_chroma import Chroma

        self.store_dir = Path(store_dir or config.STORE_DIR)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.store_dir / "manifest.json"
        self.records_path = self.store_dir / "records.json"
        self.embeddings = MiniLMEmbeddings()
        self.vs = Chroma(
            collection_name=collection or config.COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=str(self.store_dir / "chroma"),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.manifest: dict = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        self.records: dict = json.loads(self.records_path.read_text()) if self.records_path.exists() else {}
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP, separators=["\n- ", "\n", " "]
        )
        self._bm25 = None

    # ------------------------------------------------------------------ persistence
    def _save(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1))
        self.records_path.write_text(json.dumps(self.records, indent=1, ensure_ascii=False))

    # ------------------------------------------------------------------ chunking
    def _chunks(self, pd: ParsedDoc, rel: str, describe_images: bool) -> list[Document]:
        base = {
            "doc_id": pd.doc_id,
            "source": rel,
            "doc_type": pd.doc_type,
            "pages": pd.pages,
            "parser": "rule" if pd.record else "raw",
            **acl.acl_metadata(pd.doc_type),
        }
        if pd.record:
            for key in ("order_id", "order_date", "month", "category"):
                if pd.record.get(key):
                    base[key] = str(pd.record[key])
        if "month" not in base:
            m = MONTH_RE.search(pd.doc_id) or MONTH_RE.search(base.get("order_date", ""))
            if m:
                base["month"] = m.group(0)
        docs: list[Document] = []
        text = pd.text if pd.text.strip() else ""
        for i, piece in enumerate(self.splitter.split_text(text) if text else []):
            header = f"[{pd.doc_type} {pd.doc_id}] " if i else ""
            docs.append(Document(page_content=header + piece,
                                 metadata={**base, "chunk_id": f"{pd.doc_id}::{i}", "modality": "text"}))
        if describe_images:
            from . import multimodal

            for j, img in enumerate(pd.images):
                desc, method = multimodal.describe(img)
                if not desc:
                    continue
                docs.append(Document(
                    page_content=f"[{pd.doc_type} {pd.doc_id}, image on page {img.page}]\n{desc}",
                    metadata={**base, "chunk_id": f"{pd.doc_id}::img{j}", "modality": "image",
                              "page": img.page, "image_method": method.split("+")[0]},
                ))
        return docs

    # ------------------------------------------------------------------ sync
    def scan(self, root: Path, folders: Iterable[str] | None = None) -> dict[str, Path]:
        root = Path(root)
        folders = list(folders or config.INGEST_FOLDERS)
        files = {}
        for folder in folders:
            for p in sorted((root / folder).glob("*.pdf")):
                files[p.relative_to(root).as_posix()] = p
        return files

    def sync(self, root: Path | None = None, folders: Iterable[str] | None = None,
             describe_images: bool = True, delete_missing: bool = True,
             progress: Callable[[int, int, str], None] | None = None) -> dict:
        root = Path(root or config.DATA_DIR)
        on_disk = self.scan(root, folders)
        stats = {"added": 0, "updated": 0, "deleted": 0, "unchanged": 0, "chunks_embedded": 0, "chunks_deleted": 0}

        if delete_missing:
            for rel in [r for r in self.manifest if r not in on_disk]:
                ids = self.manifest.pop(rel)["ids"]
                if ids:
                    self.vs.delete(ids=ids)
                self.records.pop(Path(rel).stem, None)
                stats["deleted"] += 1
                stats["chunks_deleted"] += len(ids)

        pending: list[Document] = []
        total = len(on_disk)
        for n, (rel, path) in enumerate(on_disk.items(), 1):
            sha = file_sha(path)
            prev = self.manifest.get(rel)
            stale_images = (describe_images and prev is not None and prev.get("image_method") == "ocr"
                            and llm.available())  # upgrade OCR'd images to Claude vision
            if prev and prev["sha"] == sha and not stale_images:
                stats["unchanged"] += 1
                continue
            if prev:
                if prev["ids"]:
                    self.vs.delete(ids=prev["ids"])
                stats["updated"] += 1
                stats["chunks_deleted"] += len(prev["ids"])
            else:
                stats["added"] += 1
            pd = load_pdf(path)
            chunks = self._chunks(pd, rel, describe_images)
            pending.extend(chunks)
            methods = {c.metadata.get("image_method") for c in chunks} - {None}
            self.manifest[rel] = {"sha": sha, "ids": [c.metadata["chunk_id"] for c in chunks],
                                  "doc_type": pd.doc_type,
                                  "image_method": "ocr" if "ocr" in methods else (methods.pop() if methods else None)}
            self.records[pd.doc_id] = {"doc_type": pd.doc_type, "source": rel,
                                       "record": pd.record, "extracted_by": "rule" if pd.record else None}
            if len(pending) >= 256:
                self._flush(pending, stats)
            if progress:
                progress(n, total, rel)
        self._flush(pending, stats)
        self._save()
        self._bm25 = None
        return stats

    def _flush(self, pending: list[Document], stats: dict) -> None:
        if not pending:
            return
        self.vs.add_documents(pending, ids=[d.metadata["chunk_id"] for d in pending])
        stats["chunks_embedded"] += len(pending)
        pending.clear()

    def count(self) -> int:
        return self.vs._collection.count()

    def all_chunks(self) -> list[Document]:
        got = self.vs._collection.get(include=["documents", "metadatas"])
        return [Document(page_content=t, metadata=m) for t, m in zip(got["documents"], got["metadatas"])]

    # ------------------------------------------------------------------ retrieval
    def _bm25_index(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            docs = self.all_chunks()
            self._bm25 = (BM25Okapi([tokenize(d.page_content) for d in docs]), docs)
        return self._bm25

    def dense(self, query: str, k: int, role: str = "admin", doc_types: list[str] | None = None) -> list[Hit]:
        res = self.vs.similarity_search_with_relevance_scores(query, k=k, filter=acl.chroma_filter(role, doc_types))
        return [Hit(d, float(s), i) for i, (d, s) in enumerate(res)]

    def bm25(self, query: str, k: int, role: str = "admin", doc_types: list[str] | None = None) -> list[Hit]:
        bm, docs = self._bm25_index()
        scores = bm.get_scores(tokenize(query))
        order = sorted(range(len(docs)), key=lambda i: -scores[i])
        hits = []
        for i in order:
            m = docs[i].metadata
            if not m.get(f"acl_{role}"):
                continue  # pre-filter: forbidden chunks are never ranked
            if doc_types and m.get("doc_type") not in doc_types:
                continue
            if scores[i] <= 0:
                break
            hits.append(Hit(docs[i], float(scores[i]), len(hits)))
            if len(hits) >= k:
                break
        return hits

    def hybrid(self, query: str, k: int, role: str = "admin", doc_types: list[str] | None = None,
               pool: int = 30, rrf_k: int = 60) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Document] = {}
        for hits in (self.dense(query, pool, role, doc_types), self.bm25(query, pool, role, doc_types)):
            for h in hits:
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (rrf_k + h.rank + 1)
                by_id[h.chunk_id] = h.doc
        order = sorted(fused, key=lambda c: -fused[c])[:k]
        return [Hit(by_id[c], fused[c], i) for i, c in enumerate(order)]

    def _meta_matches(self, meta: dict, role: str, doc_types: list[str] | None) -> list[Document]:
        clauses = []
        if meta["order_ids"]:
            clauses.append({"order_id": {"$in": meta["order_ids"]}})
        if meta["months"]:
            clauses.append({"month": {"$in": meta["months"]}})
        if not clauses:
            return []
        where = {"$and": [{f"acl_{role}": True}, {"$or": clauses} if len(clauses) > 1 else clauses[0]]}
        if doc_types:
            where["$and"].append({"doc_type": {"$in": list(doc_types)}})
        got = self.vs._collection.get(where=where, include=["documents", "metadatas"], limit=200)
        return [Document(page_content=t, metadata=m) for t, m in zip(got["documents"], got["metadatas"])]

    def hybrid_sq(self, query: str, k: int, role: str = "admin", doc_types: list[str] | None = None,
                  pool: int = 30, rrf_k: int = 60) -> list[Hit]:
        """Hybrid RRF plus self-query boosts for ids, months and document types."""
        meta = query_metadata(query)
        bonus = 1.0 / (rrf_k + 1)  # worth one first-place vote
        fused: dict[str, float] = {}
        by_id: dict[str, Document] = {}
        for hits in (self.dense(query, pool, role, doc_types), self.bm25(query, pool, role, doc_types)):
            for h in hits:
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (rrf_k + h.rank + 1)
                by_id[h.chunk_id] = h.doc
        for d in self._meta_matches(meta, role, doc_types):
            by_id.setdefault(d.metadata["chunk_id"], d)
            fused.setdefault(d.metadata["chunk_id"], 0.0)
        for cid, d in by_id.items():
            m = d.metadata
            if meta["order_ids"] and m.get("order_id") in meta["order_ids"]:
                fused[cid] += bonus
            if meta["months"] and m.get("month") in meta["months"]:
                fused[cid] += bonus
            if meta["doc_types"] and m.get("doc_type") in meta["doc_types"]:
                fused[cid] += bonus * (1.0 if m.get("doc_type") == meta["doc_types"][0] else 0.5)
        order = sorted(fused, key=lambda c: -fused[c])[:k]
        return [Hit(by_id[c], fused[c], i) for i, c in enumerate(order)]

    MODES = ("dense", "bm25", "hybrid", "hybrid_sq")

    def search(self, query: str, k: int | None = None, role: str = "admin", mode: str = "hybrid_sq",
               doc_types: list[str] | None = None) -> list[Hit]:
        k = k or config.TOP_K
        fn = {"dense": self.dense, "bm25": self.bm25, "hybrid": self.hybrid, "hybrid_sq": self.hybrid_sq}[mode]
        return fn(query, k, role, doc_types)
