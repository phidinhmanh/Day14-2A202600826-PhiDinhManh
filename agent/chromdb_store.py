import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from agent.chunker import StructureChunker
from agent.llm import LLMClient


class ChromaDBStore:
    """
    ChromaDB vector store that indexes handbook chunks with embeddings.
    Uses the local LLM endpoint for embeddings.
    """
    
    def __init__(
        self,
        collection_name: str = "handbook",
        persist_dir: str = "./.chroma_data",
        chunker: Optional["StructureChunker"] = None,
    ):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_function = chromadb.utils.embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
        self.llm = LLMClient(model=os.getenv("EMBEDDING_MODEL", "gemini/gemma-4-31b-it"))
        self.chunker = chunker or StructureChunker()

    def set_chunker(self, chunker: "StructureChunker") -> None:
        """Replace the default chunker (used by AgentV2 for tighter splits)."""
        self.chunker = chunker

    def index_document(self, text: str) -> int:
        """
        Chunk the document and index all chunks into ChromaDB.
        Returns the number of chunks indexed.
        """
        chunks = self.chunker.chunk_document(text)

        if not chunks:
            return 0

        return self._add_chunks(chunks)

    def index_with_chunker(self, text: str, chunker: "StructureChunker") -> int:
        """
        Chunk the document with a custom chunker (e.g. for V2 tighter splits)
        and index into the same collection. Returns number of chunks.
        Useful when the default chunker doesn't fit the variant's retrieval style.
        """
        self.chunker = chunker
        return self.index_document(text)

    def _add_chunks(self, chunks: List[Dict]) -> int:
        """Internal: dedupe and bulk-insert chunks into ChromaDB."""
        if not chunks:
            return 0

        # Get existing IDs to avoid duplicates
        existing_ids = set()
        try:
            existing = self.collection.get()
            if existing and existing["ids"]:
                existing_ids = set(existing["ids"])
        except Exception:
            pass

        new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

        if not new_chunks:
            return len(chunks)

        # Prepare texts and metadata
        texts = [c["text"] for c in new_chunks]
        metadatas = []
        for c in new_chunks:
            m = c["metadata"].copy()
            m["hierarchy"] = str(m.get("hierarchy", ""))
            m["section"] = str(m.get("section", ""))
            m["section_path"] = str(m.get("section_path", []))
            metadatas.append(m)

        # Add to collection
        self.collection.add(
            ids=[c["chunk_id"] for c in new_chunks],
            documents=texts,
            metadatas=metadatas,
        )

        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for chunks relevant to the query.
        Returns list of dicts with text, chunk_id, metadata, and distance.
        """
        if self.collection.count() == 0:
            return []
        
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        
        hits = []
        if results and results["ids"]:
            for i, doc_id in enumerate(results["ids"][0]):
                hits.append({
                    "text": results["documents"][0][i],
                    "chunk_id": doc_id,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0,
                })
        
        return hits

    def get_all_chunks(self) -> List[Dict]:
        """Get all chunks from the collection."""
        if self.collection.count() == 0:
            return []
        
        results = self.collection.get(
            include=["documents", "metadatas"]
        )
        
        chunks = []
        for i, doc_id in enumerate(results["ids"]):
            chunks.append({
                "text": results["documents"][i],
                "chunk_id": doc_id,
                "metadata": results["metadatas"][i] if results["metadatas"] else {},
            })
        
        return chunks

    def count(self) -> int:
        """Return the number of chunks in the collection."""
        return self.collection.count()

    def clear(self):
        """Delete all chunks from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )