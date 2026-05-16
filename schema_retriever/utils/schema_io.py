from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    split: str
    examples_path: Path
    tables_path: Path
    db_root: Path | None


@dataclass(frozen=True)
class SchemaDocument:
    db_id: str
    kind: str
    text: str
    table_id: int
    table_name: str
    table_name_original: str
    column_id: int | None = None
    column_name: str | None = None
    column_name_original: str | None = None
    column_type: str | None = None


def dataset_specs(project_root: Path) -> dict[tuple[str, str], DatasetSpec]:
    datasets = project_root / "datasets"
    bird_train = datasets / "bird" / "train"
    bird_dev = datasets / "bird" / "dev_20240627"
    spider = datasets / "spider"

    return {
        ("bird", "train"): DatasetSpec(
            dataset="bird",
            split="train",
            examples_path=bird_train / "train.json",
            tables_path=bird_train / "train_tables.json",
            db_root=bird_train / "train_databases",
        ),
        ("bird", "dev"): DatasetSpec(
            dataset="bird",
            split="dev",
            examples_path=bird_dev / "dev.json",
            tables_path=bird_dev / "dev_tables.json",
            db_root=bird_dev / "dev_databases",
        ),
        ("spider", "train"): DatasetSpec(
            dataset="spider",
            split="train",
            examples_path=spider / "train" / "train_spider.json",
            tables_path=spider / "dev" / "tables.json",
            db_root=spider / "train" / "database",
        ),
        ("spider", "dev"): DatasetSpec(
            dataset="spider",
            split="dev",
            examples_path=spider / "dev" / "dev.json",
            tables_path=spider / "dev" / "tables.json",
            db_root=spider / "dev" / "database",
        ),
    }


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_examples(spec: DatasetSpec, limit: int | None = None) -> list[dict[str, Any]]:
    raw_examples = read_json(spec.examples_path)
    if limit is not None:
        raw_examples = raw_examples[:limit]

    examples: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_examples):
        if spec.dataset == "bird":
            question_id = item.get("question_id", idx)
            sql = item.get("SQL", "")
            evidence = item.get("evidence", "")
        else:
            question_id = item.get("question_id", idx)
            sql = item.get("query", "")
            evidence = item.get("evidence", "")

        examples.append(
            {
                "dataset": spec.dataset,
                "split": spec.split,
                "question_id": question_id,
                "db_id": item["db_id"],
                "question": item["question"],
                "evidence": evidence,
                "sql": sql,
            }
        )
    return examples


def load_schema_documents(spec: DatasetSpec) -> dict[str, dict[str, list[SchemaDocument]]]:
    schemas = read_json(spec.tables_path)
    docs_by_db: dict[str, dict[str, list[SchemaDocument]]] = {}

    for schema in schemas:
        db_id = schema["db_id"]
        table_names = schema["table_names"]
        table_names_original = schema["table_names_original"]
        column_names = schema["column_names"]
        column_names_original = schema["column_names_original"]
        column_types = schema["column_types"]
        primary_keys = _normalize_primary_keys(schema.get("primary_keys", []))
        foreign_keys = {tuple(pair) for pair in schema.get("foreign_keys", [])}
        descriptions = _load_bird_descriptions(spec.db_root, db_id, table_names_original)

        columns_by_table: dict[int, list[int]] = {i: [] for i in range(len(table_names))}
        for col_id, (table_id, _column_name) in enumerate(column_names_original):
            if table_id >= 0:
                columns_by_table.setdefault(table_id, []).append(col_id)

        table_docs: list[SchemaDocument] = []
        column_docs: list[SchemaDocument] = []
        for table_id, table_name_original in enumerate(table_names_original):
            table_name = table_names[table_id]
            table_columns = [
                _format_column_summary(
                    col_id,
                    column_names[col_id][1],
                    column_names_original[col_id][1],
                    column_types[col_id],
                    col_id in primary_keys,
                    _is_foreign_key(col_id, foreign_keys),
                    descriptions.get(table_name_original, {}).get(column_names_original[col_id][1], {}),
                )
                for col_id in columns_by_table.get(table_id, [])
            ]
            table_text = "\n".join(
                part
                for part in [
                    f"Database: {db_id}",
                    f"Table: {table_name_original}",
                    f"Table alias: {table_name}",
                    "Columns: " + "; ".join(table_columns),
                ]
                if part
            )
            table_docs.append(
                SchemaDocument(
                    db_id=db_id,
                    kind="table",
                    text=table_text,
                    table_id=table_id,
                    table_name=table_name,
                    table_name_original=table_name_original,
                )
            )

            for col_id in columns_by_table.get(table_id, []):
                column_name_original = column_names_original[col_id][1]
                column_name = column_names[col_id][1]
                column_type = column_types[col_id]
                desc = descriptions.get(table_name_original, {}).get(column_name_original, {})
                column_docs.append(
                    SchemaDocument(
                        db_id=db_id,
                        kind="column",
                        text=_build_column_text(
                            db_id=db_id,
                            table_name=table_name,
                            table_name_original=table_name_original,
                            column_name=column_name,
                            column_name_original=column_name_original,
                            column_type=column_type,
                            is_primary_key=col_id in primary_keys,
                            is_foreign_key=_is_foreign_key(col_id, foreign_keys),
                            description=desc,
                        ),
                        table_id=table_id,
                        table_name=table_name,
                        table_name_original=table_name_original,
                        column_id=col_id,
                        column_name=column_name,
                        column_name_original=column_name_original,
                        column_type=column_type,
                    )
                )

        docs_by_db[db_id] = {"tables": table_docs, "columns": column_docs}

    return docs_by_db


def _load_bird_descriptions(
    db_root: Path | None,
    db_id: str,
    table_names_original: list[str],
) -> dict[str, dict[str, dict[str, str]]]:
    if db_root is None:
        return {}

    desc_root = db_root / db_id / "database_description"
    if not desc_root.exists():
        return {}

    available = {p.stem.lower(): p for p in desc_root.glob("*.csv")}
    descriptions: dict[str, dict[str, dict[str, str]]] = {}
    for table_name in table_names_original:
        csv_path = desc_root / f"{table_name}.csv"
        if not csv_path.exists():
            csv_path = available.get(table_name.lower(), csv_path)
        if not csv_path.exists():
            continue

        descriptions[table_name] = _read_description_csv(csv_path)
    return descriptions


def _read_description_csv(csv_path: Path) -> dict[str, dict[str, str]]:
    for encoding in ("utf-8-sig", "cp949", "latin-1"):
        try:
            with csv_path.open(newline="", encoding=encoding) as f:
                reader = csv.DictReader(f)
                table_desc: dict[str, dict[str, str]] = {}
                for row in reader:
                    original_name = _clean_csv_value(row.get("original_column_name"))
                    if not original_name:
                        continue
                    table_desc[original_name] = {
                        "column_name": _clean_csv_value(row.get("column_name")),
                        "column_description": _clean_csv_value(row.get("column_description")),
                        "data_format": _clean_csv_value(row.get("data_format")),
                        "value_description": _clean_csv_value(row.get("value_description")),
                    }
                return table_desc
        except UnicodeDecodeError:
            continue
    return {}


def _clean_csv_value(value: str | None) -> str:
    return "" if value is None else str(value).strip()


def _is_foreign_key(column_id: int, foreign_keys: set[tuple[int, int]]) -> bool:
    return any(column_id in pair for pair in foreign_keys)


def _normalize_primary_keys(primary_keys: list[Any]) -> set[int]:
    normalized: set[int] = set()
    for item in primary_keys:
        if isinstance(item, list):
            normalized.update(int(value) for value in item)
        else:
            normalized.add(int(item))
    return normalized


def _format_column_summary(
    column_id: int,
    column_name: str,
    column_name_original: str,
    column_type: str,
    is_primary_key: bool,
    is_foreign_key: bool,
    description: dict[str, str],
) -> str:
    flags = []
    if is_primary_key:
        flags.append("primary key")
    if is_foreign_key:
        flags.append("foreign key")

    pieces = [f"{column_name_original}"]
    if column_name and column_name != column_name_original:
        pieces.append(f"alias {column_name}")
    pieces.append(f"type {column_type}")
    if flags:
        pieces.append(", ".join(flags))
    if description.get("column_description"):
        pieces.append(description["column_description"])
    return f"{column_id}: " + ", ".join(pieces)


def _build_column_text(
    db_id: str,
    table_name: str,
    table_name_original: str,
    column_name: str,
    column_name_original: str,
    column_type: str,
    is_primary_key: bool,
    is_foreign_key: bool,
    description: dict[str, str],
) -> str:
    parts = [
        f"Database: {db_id}",
        f"Table: {table_name_original}",
        f"Table alias: {table_name}",
        f"Column: {column_name_original}",
    ]
    if column_name and column_name != column_name_original:
        parts.append(f"Column alias: {column_name}")
    parts.append(f"Type: {column_type}")
    if is_primary_key:
        parts.append("Key: primary key")
    if is_foreign_key:
        parts.append("Key: foreign key")
    if description.get("column_description"):
        parts.append(f"Description: {description['column_description']}")
    if description.get("data_format"):
        parts.append(f"Data format: {description['data_format']}")
    if description.get("value_description"):
        parts.append(f"Value description: {description['value_description']}")
    if description.get("column_name") and description["column_name"] != column_name:
        parts.append(f"Readable name: {description['column_name']}")
    return "\n".join(parts)
