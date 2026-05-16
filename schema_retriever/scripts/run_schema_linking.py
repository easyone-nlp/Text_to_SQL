from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schema_retriever.utils.gold_labels import build_gold_schema
from schema_retriever.utils.qwen_embedder import QwenEmbedder, QwenEmbeddingConfig
from schema_retriever.utils.schema_io import (
    DatasetSpec,
    SchemaDocument,
    dataset_specs,
    load_examples,
    load_schema_documents,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run table-first column schema linking for BIRD and Spider."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=["all", "bird", "spider"], default="all")
    parser.add_argument("--split", choices=["all", "train", "dev"], default="all")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "schema_retriever" / "data" / "schema_linking",
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--table-top-k", type=int, default=5)
    parser.add_argument("--column-top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--query-instruction",
        default="Given a natural language question, retrieve relevant database schema elements.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = _select_specs(dataset_specs(args.project_root), args.dataset, args.split)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    embedder = QwenEmbedder(
        QwenEmbeddingConfig(
            model_name=args.model_name,
            device=args.device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            local_files_only=args.local_files_only,
            query_instruction=args.query_instruction,
        )
    )

    for spec in specs:
        output_path = args.output_dir / f"{spec.dataset}_{spec.split}.json"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"{output_path} already exists. Pass --overwrite to replace it.")
        run_split(
            spec=spec,
            output_path=output_path,
            embedder=embedder,
            table_top_k=args.table_top_k,
            column_top_k=args.column_top_k,
            limit=args.limit,
        )


def run_split(
    spec: DatasetSpec,
    output_path: Path,
    embedder: QwenEmbedder,
    table_top_k: int,
    column_top_k: int,
    limit: int | None,
) -> None:
    examples = load_examples(spec, limit=limit)
    schema_docs = load_schema_documents(spec)
    indexes = _build_schema_indexes(schema_docs, embedder)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8") as f:
        f.write("[\n")
        wrote_row = False
        for start in tqdm(
            range(0, len(examples), embedder.config.batch_size),
            desc=f"{spec.dataset}/{spec.split}",
        ):
            batch = examples[start : start + embedder.config.batch_size]
            query_embeddings = embedder.encode([_retrieval_query(item) for item in batch], is_query=True)
            for item, query_embedding in zip(batch, query_embeddings):
                db_id = item["db_id"]
                if db_id not in indexes:
                    raise KeyError(f"Missing schema for db_id={db_id!r} in {spec.dataset}/{spec.split}")
                row = _link_one(
                    item=item,
                    query_embedding=query_embedding,
                    db_index=indexes[db_id],
                    table_top_k=table_top_k,
                    column_top_k=column_top_k,
                )
                if wrote_row:
                    f.write(",\n")
                f.write(json.dumps(row, ensure_ascii=False, indent=2))
                wrote_row = True
        f.write("\n]\n")

    tmp_path.replace(output_path)


def _select_specs(
    specs: dict[tuple[str, str], DatasetSpec],
    dataset: str,
    split: str,
) -> list[DatasetSpec]:
    selected = []
    for (spec_dataset, spec_split), spec in specs.items():
        if dataset != "all" and spec_dataset != dataset:
            continue
        if split != "all" and spec_split != split:
            continue
        selected.append(spec)
    return selected


def _build_schema_indexes(
    schema_docs: dict[str, dict[str, list[SchemaDocument]]],
    embedder: QwenEmbedder,
) -> dict[str, dict[str, Any]]:
    indexes: dict[str, dict[str, Any]] = {}
    for db_id, docs in tqdm(schema_docs.items(), desc="schema embeddings"):
        table_docs = docs["tables"]
        column_docs = docs["columns"]
        indexes[db_id] = {
            "tables": table_docs,
            "columns": column_docs,
            "table_embeddings": embedder.encode([doc.text for doc in table_docs], is_query=False),
            "column_embeddings": embedder.encode([doc.text for doc in column_docs], is_query=False),
        }
    return indexes


def _link_one(
    item: dict[str, Any],
    query_embedding: np.ndarray,
    db_index: dict[str, Any],
    table_top_k: int,
    column_top_k: int,
) -> dict[str, Any]:
    table_docs: list[SchemaDocument] = db_index["tables"]
    column_docs: list[SchemaDocument] = db_index["columns"]
    table_scores = db_index["table_embeddings"] @ query_embedding
    table_indices = _topk_indices(table_scores, table_top_k)
    selected_table_ids = {table_docs[index].table_id for index in table_indices}

    column_pool = [
        (idx, column_docs[idx])
        for idx in range(len(column_docs))
        if column_docs[idx].table_id in selected_table_ids
    ]
    if column_pool:
        column_pool_indices = np.array([idx for idx, _doc in column_pool], dtype=np.int64)
        column_scores = db_index["column_embeddings"][column_pool_indices] @ query_embedding
        ordered_column_pool = _topk_indices(column_scores, column_top_k)
        column_candidates = [
            _column_candidate(column_pool[int(pool_rank)][1], rank + 1, float(column_scores[pool_rank]))
            for rank, pool_rank in enumerate(ordered_column_pool)
        ]
    else:
        column_candidates = []

    return {
        **item,
        "retrieval_query": _retrieval_query(item),
        "gold_schema": build_gold_schema(item["sql"], table_docs, column_docs),
        "table_candidates": [
            _table_candidate(table_docs[index], rank + 1, float(table_scores[index]))
            for rank, index in enumerate(table_indices)
        ],
        "column_candidates": column_candidates,
    }


def _topk_indices(scores: np.ndarray, k: int) -> list[int]:
    if len(scores) == 0 or k <= 0:
        return []
    k = min(k, len(scores))
    top = np.argpartition(-scores, kth=k - 1)[:k]
    return top[np.argsort(-scores[top])].tolist()


def _retrieval_query(item: dict[str, Any]) -> str:
    question = item["question"].strip()
    evidence = item.get("evidence", "").strip()
    if item.get("dataset") == "bird" and evidence:
        return f"Question: {question}\nEvidence: {evidence}"
    return question


def _table_candidate(doc: SchemaDocument, rank: int, score: float) -> dict[str, Any]:
    return {
        "rank": rank,
        "table_id": doc.table_id,
        "table_name": doc.table_name,
        "table_name_original": doc.table_name_original,
        "score": score,
    }


def _column_candidate(doc: SchemaDocument, rank: int, score: float) -> dict[str, Any]:
    data = asdict(doc)
    return {
        "rank": rank,
        "table_id": data["table_id"],
        "table_name": data["table_name"],
        "table_name_original": data["table_name_original"],
        "column_id": data["column_id"],
        "column_name": data["column_name"],
        "column_name_original": data["column_name_original"],
        "column_type": data["column_type"],
        "score": score,
    }


if __name__ == "__main__":
    main()
