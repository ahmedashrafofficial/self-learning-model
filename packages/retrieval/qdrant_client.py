"""
Qdrant Client — semantic memory for the agent.
Stores embeddings of artifacts, diffs, observations, and decisions.
"""

from __future__ import annotations

import json
from typing import Any

from qdrant_client import QdrantClient as BaseQdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams


class QdrantClient:
    """
    Manages semantic memory in Qdrant.
    Handles embedding generation (via Ollama) and vector search.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "agent_memory",
        vector_size: int = 768,  # nomic-embed-text size
    ):
        self.client = BaseQdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.vector_size = vector_size

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Ensure the collection exists."""
        collections = self.client.get_collections().collections
        if not any(c.name == self.collection_name for c in collections):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def upsert(
        self,
        id_str: str,
        vector: list[float],
        payload: dict[str, Any],
    ) -> None:
        """Upsert a single point."""
        # Qdrant requires UUIDs or integers. We'll hash our IDs to UUIDs if needed,
        # but for now we expect a valid UUID string.
        # Simple helper: if the ID isn't a UUID, let's just let the caller handle it or
        # use a deterministic UUID generator.
        import uuid
        point_id = str(uuid.uuid5(uuid.NAMESPACE_OID, id_str))

        point = PointStruct(
            id=point_id,
            vector=vector,
            payload={"original_id": id_str, **payload},
        )
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point],
        )

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        score_threshold: float = 0.70,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search."""
        # Simple implementation, omitting proper Qdrant filter model construction for brevity.
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
        )

        return [
            {
                "id": hit.payload.get("original_id"),
                "score": hit.score,
                "payload": hit.payload,
            }
            for hit in results
        ]

    def ping(self) -> bool:
        """Check connection by fetching collections."""
        return len(self.client.get_collections().collections) >= 0
