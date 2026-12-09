from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("LOCAL_EMBEDDING_MODEL", "multilingual-e5-small")
MODEL_REPOSITORIES = {
    "multilingual-e5-small": "intfloat/multilingual-e5-small",
}
# r183: models run through onnxruntime instead of sentence-transformers.
# Qwen3-Embedding-0.6B exported to ONNX on 2026-12-05 and quantized to int8
# (MatMul only, per channel, the 28 MLP down_proj MatMuls left in fp32 --
# quantizing those too dropped the vectors to cos 0.88-0.90 of fp32; without
# them 0.987-0.989, and the same ranking as fp32 on all 38 real-note queries).
# The name carries the quantization so a later switch to fp32 re-indexes.
# Its files live in LOCAL_EMBEDDING_MODEL_PATH, by default
# $HF_HOME/<model name>: the .onnx plus the model's own tokenizer files.
ONNX_MODELS: dict[str, dict[str, Any]] = {
    "qwen3-embedding-0.6b-onnx-int8": {
        "file": "model_int8_nodown.onnx",
        # The same 512-token cut e5 has; Qwen3's own limit is 32768 and a
        # 60,000-character note would take minutes and gigabytes uncut.
        "max_length": 512,
    },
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


class _SentenceTransformerEncoder:
    def __init__(self, model: Any) -> None:
        self.model = model

    def encode(self, text: str) -> list[float]:
        vectors = self.model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [float(value) for value in vectors[0].tolist()]


class _OnnxLastTokenEncoder:
    """A decoder-style embedding model (Qwen3-Embedding): the vector is the
    hidden state of the last token, normalized. Its tokenizer appends
    <|endoftext|> itself and keeps it when cutting at max_length (checked
    2026-12-05), so the last token is that one for a long text too."""

    def __init__(self, directory: Path, file: str, max_length: int) -> None:
        import onnxruntime
        from transformers import AutoTokenizer

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = INFERENCE_THREADS
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(directory / file), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory))
        self.max_length = max_length

    def encode(self, text: str) -> list[float]:
        import numpy

        encoded = self.tokenizer(
            [text], return_tensors="np", truncation=True, max_length=self.max_length
        )
        hidden = self.session.run(
            None,
            {
                "input_ids": encoded["input_ids"].astype(numpy.int64),
                "attention_mask": encoded["attention_mask"].astype(numpy.int64),
            },
        )[0]
        vector = hidden[0, -1].astype(numpy.float32)
        norm = float(numpy.linalg.norm(vector))
        if norm:
            vector = vector / norm
        return [float(value) for value in vector.tolist()]


def _onnx_model_directory() -> Path:
    configured = os.getenv("LOCAL_EMBEDDING_MODEL_PATH", "")
    if configured:
        return Path(configured)
    return Path(os.getenv("HF_HOME", ".")) / MODEL_NAME


def _load_model() -> Any:
    onnx_model = ONNX_MODELS.get(MODEL_NAME)
    if onnx_model is not None:
        encoder: Any = _OnnxLastTokenEncoder(
            _onnx_model_directory(),
            str(onnx_model["file"]),
            int(onnx_model["max_length"]),
        )
        # One real encode at start: the dimensions are only known from an
        # output, and it moves the first search's warm-up cost to start-up.
        dimensions = len(encoder.encode("warm-up"))
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(INFERENCE_THREADS)
        model = SentenceTransformer(
            MODEL_REPOSITORIES.get(MODEL_NAME, MODEL_NAME),
            device=MODEL_DEVICE,
        )
        dimensions = int(model.get_sentence_embedding_dimension())
        encoder = _SentenceTransformerEncoder(model)
    if dimensions != EXPECTED_DIMENSIONS:
        raise RuntimeError(
            "configured dimensions "
            f"{EXPECTED_DIMENSIONS} do not match model dimensions {dimensions}"
        )
    return encoder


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
        embedding = await asyncio.to_thread(_model.encode, request.text)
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
