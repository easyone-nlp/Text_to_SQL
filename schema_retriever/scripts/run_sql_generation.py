from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schema_retriever.utils.schema_io import dataset_specs, read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SQL from schema-linking outputs with a Coder model."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=["bird", "spider"], required=True)
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    parser.add_argument(
        "--schema-linking-path",
        type=Path,
        default=None,
        help="Input JSON from run_schema_linking.py. Defaults to schema_retriever/data/schema_linking/{dataset}_{split}.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "schema_retriever" / "data" / "sql_generation",
    )
    parser.add_argument("--model-name", default="seeklhy/codes-15b")
    parser.add_argument(
        "--backend",
        choices=["vllm", "transformers"],
        default="vllm",
        help="Generation backend. vLLM is recommended for 15B-scale batch generation.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-input-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="vLLM tensor parallel size.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="vLLM GPU memory utilization target.",
    )
    parser.add_argument("--table-top-k", type=int, default=5)
    parser.add_argument("--column-top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--include-prompt",
        action="store_true",
        help="Include the full prompt in the output JSON for debugging.",
    )
    return parser.parse_args()


def main() -> None:
    started_at = time.perf_counter()
    args = parse_args()
    schema_linking_path = args.schema_linking_path or (
        args.project_root
        / "schema_retriever"
        / "data"
        / "schema_linking"
        / f"{args.dataset}_{args.split}.json"
    )
    output_path = args.output_dir / f"{args.dataset}_{args.split}_predictions.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} already exists. Pass --overwrite to replace it.")

    _log(started_at, f"Loading schema-linking rows from {schema_linking_path}...")
    rows = read_json(schema_linking_path)
    if args.limit is not None:
        rows = rows[: args.limit]
    _log(started_at, f"Loaded {len(rows)} schema-linking rows.")

    _log(started_at, "Loading dataset schemas...")
    specs = dataset_specs(args.project_root)
    spec = specs[(args.dataset, args.split)]
    schemas_by_db = _load_schemas_by_db(spec.tables_path)
    _log(started_at, f"Loaded {len(schemas_by_db)} database schemas from {spec.tables_path}.")

    _log(started_at, "Importing generation utilities...")
    from schema_retriever.utils.sql_generator import (
        CoderSQLGenerator,
        SQLGenerationConfig,
        VLLMSQLGenerator,
        build_retrieved_schema_text,
        build_text_to_sql_prompt,
    )

    _log(started_at, f"Loading model {args.model_name} with {args.backend} backend...")
    generator_class = VLLMSQLGenerator if args.backend == "vllm" else CoderSQLGenerator
    generator = generator_class(
        SQLGenerationConfig(
            model_name=args.model_name,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_input_length=args.max_input_length,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            local_files_only=args.local_files_only,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    )
    _log(started_at, "Model loaded.")

    _log(started_at, "Generating SQL...")
    predictions: list[dict[str, Any]] = []
    progress = tqdm(range(0, len(rows), args.batch_size), desc=f"{args.dataset}/{args.split} SQL")
    for start in progress:
        batch_started_at = time.perf_counter()
        batch = rows[start : start + args.batch_size]
        prompts = [
            build_text_to_sql_prompt(
                row=row,
                schema_record=schemas_by_db.get(row["db_id"]),
                table_top_k=args.table_top_k,
                column_top_k=args.column_top_k,
            )
            for row in batch
        ]
        generated_sql = generator.generate_sql(prompts)
        progress.set_postfix(batch_seconds=f"{time.perf_counter() - batch_started_at:.2f}")
        for row, prompt, predicted_sql in zip(batch, prompts, generated_sql):
            prediction = {
                "dataset": row["dataset"],
                "split": row["split"],
                "question_id": row["question_id"],
                "db_id": row["db_id"],
                "question": row["question"],
                "evidence": row.get("evidence", ""),
                "predicted_sql": predicted_sql,
                "gold_sql": row.get("sql", ""),
                "retrieved_schema": build_retrieved_schema_text(
                    row=row,
                    schema_record=schemas_by_db.get(row["db_id"]),
                    table_top_k=args.table_top_k,
                    column_top_k=args.column_top_k,
                ),
            }
            if args.include_prompt:
                prediction["prompt"] = prompt
            predictions.append(prediction)

    _log(started_at, f"Generated {len(predictions)} SQL predictions.")
    _log(started_at, f"Writing predictions to {output_path}...")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
        f.write("\n")
    _log(started_at, f"Wrote {len(predictions)} predictions to {output_path}.")


def _load_schemas_by_db(tables_path: Path) -> dict[str, dict[str, Any]]:
    return {schema["db_id"]: schema for schema in read_json(tables_path)}


def _log(started_at: float, message: str) -> None:
    elapsed = int(time.perf_counter() - started_at)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] {message}", flush=True)


if __name__ == "__main__":
    main()
