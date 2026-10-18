from __future__ import annotations

from pathlib import Path

import httpx


class LocalEmbeddingService:
    """HTTP client for the Raspberry Pi's resident local embedding model."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimensions: int,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embedding_model = model
        self.embedding_dimensions = int(dimensions)
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=5.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def _embed(self, endpoint: str, text: str) -> list[float]:
        if not self.base_url:
            raise RuntimeError("Local embedding service URL is not configured")
        response = await self.client.post(
            f"{self.base_url}{endpoint}",
            json={"text": text, "model": self.embedding_model},
        )
        response.raise_for_status()
        payload = response.json()
        raw_embedding = payload.get("embedding") if isinstance(payload, dict) else None
        if not isinstance(raw_embedding, list):
            raise RuntimeError("Local embedding service returned no embedding")
        try:
            embedding = [float(value) for value in raw_embedding]
        except (TypeError, ValueError) as error:
            raise RuntimeError("Local embedding service returned an invalid embedding") from error
        if len(embedding) != self.embedding_dimensions:
            raise RuntimeError(
                "Local embedding dimension mismatch: "
                f"expected {self.embedding_dimensions}, got {len(embedding)}"
            )
        return embedding

    async def embed_document(self, content: str, title: str = "") -> list[float]:
        title_prefix = f"{title}\n" if title else ""
        return await self._embed(
            "/embed_document",
            f"passage: {title_prefix}{content[:60_000]}",
        )

    async def embed_query(self, query: str) -> list[float]:
        return await self._embed("/embed_query", f"query: {query[:20_000]}")

    async def embed_media(
        self,
        path: Path,
        mime_type: str,
        searchable_text: str,
    ) -> list[float]:
        del mime_type
        return await self.embed_document(searchable_text, path.name)
