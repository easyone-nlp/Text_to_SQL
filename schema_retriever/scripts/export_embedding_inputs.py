from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schema_retriever.utils.schema_io import (
    DatasetSpec,
    SchemaDocument,
    dataset_specs,
    load_schema_documents,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export table and column embedding input texts as JSON files."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=["all", "bird", "spider"], default="all")
    parser.add_argument("--split", choices=["all", "train", "dev"], default="all")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "schema_retriever" / "data" / "embedding_inputs",
    )
    parser.add_argument(
        "--kind",
        choices=["all", "tables", "columns"],
        default="all",
        help="Which schema documents to export.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Write compact JSON instead of indented JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = _select_specs(dataset_specs(args.project_root), args.dataset, args.split)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        output_path = args.output_dir / _output_filename(spec, args.kind)
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"{output_path} already exists. Pass --overwrite to replace it.")

        rows = export_split(spec=spec, kind=args.kind)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(
                rows,
                f,
                ensure_ascii=False,
                indent=None if args.compact else 2,
            )
            f.write("\n")
        print(f"Wrote {len(rows)} rows to {output_path}")


def export_split(spec: DatasetSpec, kind: str) -> list[dict[str, Any]]:
    schema_docs = load_schema_documents(spec)
    rows: list[dict[str, Any]] = []

    for db_id in tqdm(sorted(schema_docs), desc=f"{spec.dataset}/{spec.split}"):
        docs = schema_docs[db_id]
        if kind in ("all", "tables"):
            rows.extend(_export_doc(spec, doc) for doc in docs["tables"])
        if kind in ("all", "columns"):
            rows.extend(_export_doc(spec, doc) for doc in docs["columns"])

    return rows


def _export_doc(spec: DatasetSpec, doc: SchemaDocument) -> dict[str, Any]:
    data = asdict(doc)
    return {
        "dataset": spec.dataset,
        "split": spec.split,
        "db_id": data["db_id"],
        "kind": data["kind"],
        "table_id": data["table_id"],
        "table_name": data["table_name"],
        "table_name_original": data["table_name_original"],
        "column_id": data["column_id"],
        "column_name": data["column_name"],
        "column_name_original": data["column_name_original"],
        "column_type": data["column_type"],
        "text": data["text"],
    }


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


def _output_filename(spec: DatasetSpec, kind: str) -> str:
    suffix = "embedding_inputs" if kind == "all" else f"{kind}_embedding_inputs"
    return f"{spec.dataset}_{spec.split}_{suffix}.json"


if __name__ == "__main__":
    main()
