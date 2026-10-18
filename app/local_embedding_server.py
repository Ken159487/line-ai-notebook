from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("LOCAL_EMBEDDING_MODEL", "multilingual-e5-small")
MODEL_REPOSITORIES = {
    "multilingual-e5-small": "intfloat/multilingual-e5-small",
}
EXPECTED_DIMENSIONS = int(os.getenv("LOCAL_EMBEDDING_DIMENSIONS", "384"))
MODEL_DEVICE = os.getenv("LOCAL_EMBEDDING_DEVICE", "cpu")
# Cap inference threads so one embedding call cannot burst across every core
# on the Pi; systemd's CPUQuota only pulls the *average* back down after the
# fact and does not stop a single call from briefly saturating all 4 cores.
# Must be set before torch/sentence-transformers is imported anywhere in this
# process (env vars are read once at their native BLAS backend init time).
INFERENCE_THREADS = int(os.getenv("LOCAL_EMBEDDING_THREADS", "2"))
# OMP/MKL cover an x86 BLAS backend; a Pi's aarch64 build of torch/numpy
# links OpenBLAS instead (MKL has never shipped for ARM), so that is the
# knob that actually matters here -- OMP/MKL are kept too in case a future
# build ever links a different backend. TOKENIZERS_PARALLELISM disables the
# HF fast tokenizer's own Rayon thread pool, which is independent of
# torch/BLAS and otherwise defaults to using every core.
os.environ.setdefault("OMP_NUM_THREADS", str(INFERENCE_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(INFERENCE_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(INFERENCE_THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_model: Any = None
_encode_lock = asyncio.Lock()


class EmbeddingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    model: str | None = None


def _load_model() -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(INFERENCE_THREADS)
    model = SentenceTransformer(
        MODEL_REPOSITORIES.get(MODEL_NAME, MODEL_NAME),
        device=MODEL_DEVICE,
    )
    dimensions = int(model.get_sentence_embedding_dimension())
    if dimensions != EXPECTED_DIMENSIONS:
        raise RuntimeError(
            "configured dimensions "
            f"{EXPECTED_DIMENSIONS} do not match model dimensions {dimensions}"
        )
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    _model = await asyncio.to_thread(_load_model)
    app.state.model_name = MODEL_NAME
    app.state.embedding_dimensions = EXPECTED_DIMENSIONS
    try:
        yield
    finally:
        _model = None


app = FastAPI(
    title="LINE AI Notebook Local Embedding Service",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


async def _encode(request: EmbeddingRequest) -> list[float]:
    if request.model and request.model != MODEL_NAME:
        raise HTTPException(status_code=400, detail="Unsupported embedding model")
    if _model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready")
    async with _encode_lock:
        vectors = await asyncio.to_thread(
            _model.encode,
            [request.text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    embedding = [float(value) for value in vectors[0].tolist()]
    if len(embedding) != EXPECTED_DIMENSIONS:
        raise HTTPException(status_code=500, detail="Embedding dimension mismatch")
    return embedding


@app.get("/health")
async def health() -> dict[str, object]:
    if _model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready")
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "dimensions": EXPECTED_DIMENSIONS,
    }


@app.post("/embed_document")
async def embed_document(request: EmbeddingRequest) -> dict[str, object]:
    return {
        "embedding": await _encode(request),
        "model": MODEL_NAME,
        "dimensions": EXPECTED_DIMENSIONS,
    }


@app.post("/embed_query")
async def embed_query(request: EmbeddingRequest) -> dict[str, object]:
    return {
        "embedding": await _encode(request),
        "model": MODEL_NAME,
        "dimensions": EXPECTED_DIMENSIONS,
    }
