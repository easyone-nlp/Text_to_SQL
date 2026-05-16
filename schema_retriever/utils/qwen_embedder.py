from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer


@dataclass
class QwenEmbeddingConfig:
    model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    device: str = "auto"
    batch_size: int = 8
    max_length: int = 512
    local_files_only: bool = False
    query_instruction: str = (
        "Given a natural language question, retrieve relevant database schema elements."
    )


class QwenEmbedder:
    def __init__(self, config: QwenEmbeddingConfig):
        self.config = config
        self.device = _resolve_device(config.device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        model_name_or_path = _resolve_model_name_or_path(config.model_name, config.local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=config.local_files_only,
        )
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            dtype=dtype,
            local_files_only=config.local_files_only,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode(self, texts: Iterable[str], is_query: bool = False) -> np.ndarray:
        prepared = [self._prepare_text(text, is_query=is_query) for text in texts]
        if not prepared:
            return np.empty((0, 0), dtype=np.float32)

        batches: list[np.ndarray] = []
        for start in range(0, len(prepared), self.config.batch_size):
            batch_texts = prepared[start : start + self.config.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            outputs = self.model(**encoded)
            embeddings = _last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
            embeddings = F.normalize(embeddings, p=2, dim=1)
            batches.append(embeddings.detach().cpu().float().numpy())

        return np.concatenate(batches, axis=0)

    def _prepare_text(self, text: str, is_query: bool) -> str:
        text = " ".join(text.split())
        if is_query and self.config.query_instruction:
            return f"Instruct: {self.config.query_instruction}\nQuery: {text}"
        return text


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_model_name_or_path(model_name: str, local_files_only: bool) -> str:
    if not local_files_only or "/" not in model_name:
        return model_name
    return snapshot_download(model_name, local_files_only=True)


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
