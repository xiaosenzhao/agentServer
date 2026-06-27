from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class _HashEmbedding(EmbeddingFunction):
    """Deterministic hash-based embedding for environments without network."""

    def __call__(self, input: Documents) -> Embeddings:
        results = []
        for text in input:
            h = hashlib.sha256(text.encode()).digest()
            vec = [((b % 200) - 100) / 100.0 for b in h[:128]]
            vec += [0.0] * (384 - len(vec))
            results.append(vec)
        return results


def _get_embedding_fn():
    try:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        ef = ONNXMiniLM_L6_V2()
        ef._download_model_if_not_exists()
        return ef
    except Exception:
        return _HashEmbedding()


class DocumentStore:

    def __init__(self, config):
        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap
        self.collections_config = config.collections
        self._ef = _get_embedding_fn()

        chroma_cfg = config.vectorstore_config
        if chroma_cfg and chroma_cfg.get("mode") == "client":
            self.client = chromadb.HttpClient(
                host=chroma_cfg.get("host", "localhost"),
                port=chroma_cfg.get("port", 8100),
            )
        else:
            path = chroma_cfg.get("path", "data/chroma_rag") if chroma_cfg else "data/chroma_rag"
            self.client = chromadb.PersistentClient(path=path)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def _get_collection(self, name: str):
        return self.client.get_or_create_collection(
            name=f"docs_{name}",
            metadata={"hnsw:space": "cosine"},
            embedding_function=self._ef,
        )

    # ── 文档导入 ──

    def ingest_file(self, file_path: str | Path, collection: str, metadata: dict | None = None) -> int:
        path = Path(file_path)
        text = self._load_file(path)
        if not text:
            return 0

        chunks = self.splitter.split_text(text)
        col = self._get_collection(collection)

        ids = [f"{path.stem}_{i}" for i in range(len(chunks))]
        metadatas = [{**(metadata or {}), "source": str(path.name)} for _ in chunks]

        col.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        return len(chunks)

    def ingest_directory(self, dir_path: str | Path, collection: str) -> dict:
        dir_path = Path(dir_path)
        stats = {"files": 0, "chunks": 0}
        suffixes = {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".md", ".txt", ".html"}

        for f in dir_path.rglob("*"):
            if f.suffix.lower() in suffixes and not f.name.startswith("."):
                n = self.ingest_file(f, collection, {"source_dir": str(dir_path)})
                if n > 0:
                    stats["files"] += 1
                    stats["chunks"] += n

        return stats

    # ── 检索 ──

    def search(self, query: str, collection: str, top_k: int = 5) -> list[dict]:
        col = self._get_collection(collection)

        results = col.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        items = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                items.append({
                    "content": results["documents"][0][i],
                    "source": results["metadatas"][0][i].get("source", "") if results["metadatas"] else "",
                    "score": results["distances"][0][i] if results["distances"] else None,
                })
        return items

    def search_formatted(self, query: str, collection: str, top_k: int = 5) -> str:
        results = self.search(query, collection, top_k)
        if not results:
            return "未找到相关文档。"

        lines = [f"找到 {len(results)} 条相关内容："]
        for i, r in enumerate(results, 1):
            source = f"（来源: {r['source']}）" if r["source"] else ""
            content = r["content"]
            if len(content) > 500:
                content = content[:500] + "..."
            lines.append(f"\n[{i}] {source}\n{content}")
        return "\n".join(lines)

    # ── 文件加载 ──

    @staticmethod
    def _load_file(path: Path) -> str:
        suffix = path.suffix.lower()

        if suffix in (".txt", ".md", ".html"):
            return path.read_text(encoding="utf-8", errors="ignore")

        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                return "\n".join(page.extract_text() or "" for page in reader.pages)
            except ImportError:
                print(f"Warning: pypdf not installed, skipping {path}")
                return ""

        if suffix in (".docx", ".doc"):
            try:
                from docx import Document
                doc = Document(str(path))
                return "\n".join(p.text for p in doc.paragraphs)
            except ImportError:
                print(f"Warning: python-docx not installed, skipping {path}")
                return ""

        if suffix in (".pptx", ".ppt"):
            try:
                from pptx import Presentation
                prs = Presentation(str(path))
                texts = []
                for slide in prs.slides:
                    for shape in slide.shapes:
                        if shape.has_text_frame:
                            texts.append(shape.text)
                return "\n".join(texts)
            except ImportError:
                print(f"Warning: python-pptx not installed, skipping {path}")
                return ""

        return ""
