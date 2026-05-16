from __future__ import annotations

import re
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import snapshot_download


@dataclass
class SQLGenerationConfig:
    model_name: str = "seeklhy/codes-15b"
    device: str = "auto"
    torch_dtype: str = "auto"
    max_input_length: int = 8192
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    local_files_only: bool = False
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9


class CoderSQLGenerator:
    def __init__(self, config: SQLGenerationConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.device = _resolve_device(config.device)
        dtype = _resolve_dtype(config.torch_dtype, self.device)
        model_name_or_path = _resolve_model_name_or_path(config.model_name, config.local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=config.local_files_only,
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            dtype=dtype,
            local_files_only=config.local_files_only,
        ).to(self.device)
        self.model.eval()

    def generate_sql(self, prompts: Iterable[str]) -> list[str]:
        import torch

        prepared = [self._prepare_prompt(prompt) for prompt in prompts]
        if not prepared:
            return []

        with torch.inference_mode():
            inputs = self.tokenizer(
                prepared,
                padding=True,
                truncation=True,
                max_length=self.config.max_input_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            do_sample = self.config.temperature > 0
            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                generation_kwargs["temperature"] = self.config.temperature
                generation_kwargs["top_p"] = self.config.top_p

            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        generated: list[str] = []
        input_length = inputs["input_ids"].shape[1]
        for ids in output_ids:
            text = self.tokenizer.decode(ids[input_length:], skip_special_tokens=True)
            generated.append(clean_generated_sql(text))
        return generated

    def _prepare_prompt(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt


class VLLMSQLGenerator:
    def __init__(self, config: SQLGenerationConfig):
        if config.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from vllm import LLM
        except ImportError as exc:
            raise ImportError(
                "vLLM is not installed in this environment. Install vLLM or run with "
                "--backend transformers."
            ) from exc

        self.config = config
        model_name_or_path = _resolve_model_name_or_path(config.model_name, config.local_files_only)
        self.llm = LLM(
            model=model_name_or_path,
            trust_remote_code=True,
            dtype=_vllm_dtype(config.torch_dtype),
            max_model_len=config.max_input_length,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
        )

    def generate_sql(self, prompts: Iterable[str]) -> list[str]:
        from vllm import SamplingParams

        prepared = list(prompts)
        if not prepared:
            return []
        sampling_params = SamplingParams(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_new_tokens,
        )
        outputs = self.llm.generate(prepared, sampling_params)
        return [clean_generated_sql(output.outputs[0].text) for output in outputs]


def build_text_to_sql_prompt(
    row: dict[str, Any],
    schema_record: dict[str, Any] | None = None,
    table_top_k: int = 5,
    column_top_k: int = 20,
) -> str:
    schema_text = build_retrieved_schema_text(
        row=row,
        schema_record=schema_record,
        table_top_k=table_top_k,
        column_top_k=column_top_k,
    )
    evidence = row.get("evidence", "").strip()
    evidence_block = f"\nEvidence: {evidence}" if evidence else ""
    return "\n".join(
        [
            "You are an expert SQLite text-to-SQL generator.",
            "Return exactly one SQL query. Do not include markdown, explanations, or comments.",
            "Use original SQL identifiers shown inside backticks. Quote identifiers with backticks when needed.",
            "The retrieved schema may be incomplete; prefer the listed tables and columns, and use COUNT(*) when only a table is needed.",
            "",
            f"Database: {row['db_id']}",
            f"Question: {row['question']}{evidence_block}",
            "",
            "Retrieved schema:",
            schema_text,
            "",
            "SQL:",
        ]
    )


def build_retrieved_schema_text(
    row: dict[str, Any],
    schema_record: dict[str, Any] | None = None,
    table_top_k: int = 5,
    column_top_k: int = 20,
) -> str:
    table_candidates = sorted(
        row.get("table_candidates", []),
        key=lambda item: item.get("rank", 10**9),
    )[:table_top_k]
    selected_table_ids = {item["table_id"] for item in table_candidates}
    column_candidates = [
        item
        for item in sorted(row.get("column_candidates", []), key=lambda item: item.get("rank", 10**9))
        if item.get("table_id") in selected_table_ids
    ][:column_top_k]
    columns_by_table: dict[int, list[dict[str, Any]]] = {}
    for column in column_candidates:
        columns_by_table.setdefault(column["table_id"], []).append(column)

    lines: list[str] = []
    for table in table_candidates:
        table_id = table["table_id"]
        table_name_original = _table_name_original(table, schema_record)
        table_name = _table_name(table, schema_record)
        lines.append(f"- table rank {table.get('rank')}: `{_quote_identifier(table_name_original)}`")
        if table_name and table_name != table_name_original:
            lines.append(f"  semantic name: {table_name}")

        table_columns = columns_by_table.get(table_id, [])
        if table_columns:
            lines.append("  columns:")
            for column in table_columns:
                lines.append("  " + _format_column_line(column, schema_record))
        else:
            lines.append("  columns: none retrieved")

    foreign_keys = _format_foreign_keys(schema_record, selected_table_ids)
    if foreign_keys:
        lines.append("foreign keys among retrieved tables:")
        lines.extend(f"- {foreign_key}" for foreign_key in foreign_keys)

    return "\n".join(lines)


def clean_generated_sql(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:sql|sqlite)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^\s*(?:SQL|Query)\s*:\s*", "", text, flags=re.IGNORECASE)
    match = re.search(r"(?is)\b(WITH|SELECT)\b.+", text)
    if match:
        text = match.group(0).strip()
    semicolon = text.find(";")
    if semicolon >= 0:
        text = text[: semicolon + 1]
    return text.strip()


def _format_column_line(column: dict[str, Any], schema_record: dict[str, Any] | None) -> str:
    table_id = column["table_id"]
    column_id = column["column_id"]
    column_name_original = _column_name_original(column, schema_record)
    column_name = _column_name(column, schema_record)
    column_type = column.get("column_type") or _column_type(column_id, schema_record) or "unknown"
    pieces = [
        f"- rank {column.get('rank')}: `{_quote_identifier(column_name_original)}`",
        f"type: {column_type}",
    ]
    if column_name and column_name != column_name_original:
        pieces.append(f"semantic name: {column_name}")
    key_labels = _key_labels(table_id, column_id, schema_record)
    if key_labels:
        pieces.append("key: " + ", ".join(key_labels))
    return "; ".join(pieces)


def _format_foreign_keys(schema_record: dict[str, Any] | None, selected_table_ids: set[int]) -> list[str]:
    if not schema_record:
        return []
    column_names = schema_record.get("column_names_original", [])
    table_names = schema_record.get("table_names_original", [])
    formatted = []
    for left_id, right_id in schema_record.get("foreign_keys", []):
        left_table_id, left_name = column_names[left_id]
        right_table_id, right_name = column_names[right_id]
        if left_table_id not in selected_table_ids or right_table_id not in selected_table_ids:
            continue
        left_table = table_names[left_table_id]
        right_table = table_names[right_table_id]
        formatted.append(
            f"`{_quote_identifier(left_table)}`.`{_quote_identifier(left_name)}` = "
            f"`{_quote_identifier(right_table)}`.`{_quote_identifier(right_name)}`"
        )
    return formatted


def _key_labels(table_id: int, column_id: int, schema_record: dict[str, Any] | None) -> list[str]:
    if not schema_record:
        return []
    labels = []
    primary_keys = _normalize_primary_keys(schema_record.get("primary_keys", []))
    foreign_keys = {column for pair in schema_record.get("foreign_keys", []) for column in pair}
    if column_id in primary_keys:
        labels.append("primary key")
    if column_id in foreign_keys:
        labels.append("foreign key")
    return labels


def _normalize_primary_keys(primary_keys: list[Any]) -> set[int]:
    normalized: set[int] = set()
    for item in primary_keys:
        if isinstance(item, list):
            normalized.update(int(value) for value in item)
        else:
            normalized.add(int(item))
    return normalized


def _table_name_original(table: dict[str, Any], schema_record: dict[str, Any] | None) -> str:
    if schema_record:
        names = schema_record.get("table_names_original", [])
        if table["table_id"] < len(names):
            return names[table["table_id"]]
    return table["table_name_original"]


def _table_name(table: dict[str, Any], schema_record: dict[str, Any] | None) -> str:
    if schema_record:
        names = schema_record.get("table_names", [])
        if table["table_id"] < len(names):
            return names[table["table_id"]]
    return table.get("table_name", "")


def _column_name_original(column: dict[str, Any], schema_record: dict[str, Any] | None) -> str:
    if schema_record:
        names = schema_record.get("column_names_original", [])
        column_id = column["column_id"]
        if column_id < len(names):
            return names[column_id][1]
    return column["column_name_original"]


def _column_name(column: dict[str, Any], schema_record: dict[str, Any] | None) -> str:
    if schema_record:
        names = schema_record.get("column_names", [])
        column_id = column["column_id"]
        if column_id < len(names):
            return names[column_id][1]
    return column.get("column_name", "")


def _column_type(column_id: int, schema_record: dict[str, Any] | None) -> str | None:
    if not schema_record:
        return None
    types = schema_record.get("column_types", [])
    if column_id < len(types):
        return types[column_id]
    return None


def _quote_identifier(identifier: str) -> str:
    return identifier.replace("`", "``")


def _resolve_device(device: str) -> Any:
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_dtype(dtype: str, device: Any) -> Any:
    import torch

    if dtype == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype}")


def _vllm_dtype(dtype: str) -> str:
    if dtype == "float16":
        return "half"
    if dtype in {"auto", "bfloat16", "float32"}:
        return dtype
    raise ValueError(f"Unsupported torch dtype: {dtype}")


def _resolve_model_name_or_path(model_name: str, local_files_only: bool) -> str:
    model_path = Path(model_name)
    if model_path.exists():
        return model_name
    if model_path.is_absolute():
        raise FileNotFoundError(
            f"Model path does not exist: {model_name}. "
            "Pass the real local Coder-15B directory, or pass a Hugging Face model id."
        )
    if not local_files_only or "/" not in model_name:
        return model_name
    return snapshot_download(model_name, local_files_only=True)
