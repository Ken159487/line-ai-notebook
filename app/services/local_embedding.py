from __future__ import annotations

from pathlib import Path

import httpx

# (document prefix, query prefix) the model was trained with. e5 wants
# "passage: "/"query: "; Qwen3-Embedding wants documents bare and queries
# behind a task instruction (its own format, "Instruct: ...\nQuery:" with no
# space before the query). The Chinese instruction was the one measured on
# the 38 real-note queries on 2026-12-07 (R@1 0.921 against e5's 0.842).
# r183. An unknown model keeps the e5 prefixes, as every model had before.
E5_PREFIXES = ("passage: ", "query: ")
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "multilingual-e5-small": E5_PREFIXES,
    "qwen3-embedding-0.6b-onnx-int8": ("", "Instruct: 找出能回答問題的筆記\nQuery:"),
}
# A 512-token chunk takes about 20 s on the Pi 4 with Qwen3 int8, and a
# search can be queued behind one; a document can also wait behind a search
# and another document. Queries keep the shorter limit.
DOCUMENT_TIMEOUT_SECONDS = 120.0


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

    @property
    def _prefixes(self) -> tuple[str, str]:
        return MODEL_PREFIXES.get(self.embedding_model, E5_PREFIXES)

    async def _embed(
        self, endpoint: str, text: str, timeout: float | None = None
    ) -> list[float]:
        if not self.base_url:
            raise RuntimeError("Local embedding service URL is not configured")
        extra = {} if timeout is None else {"timeout": httpx.Timeout(timeout, connect=5.0)}
        response = await self.client.post(
            f"{self.base_url}{endpoint}",
            json={"text": text, "model": self.embedding_model},
            **extra,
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
            f"{self._prefixes[0]}{title_prefix}{content[:60_000]}",
            timeout=DOCUMENT_TIMEOUT_SECONDS,
        )

    async def embed_query(self, query: str) -> list[float]:
        return await self._embed("/embed_query", f"{self._prefixes[1]}{query[:20_000]}")

    async def embed_media(
        self,
        path: Path,
        mime_type: str,
        searchable_text: str,
    ) -> list[float]:
        del mime_type
        return await self.embed_document(searchable_text, path.name)
