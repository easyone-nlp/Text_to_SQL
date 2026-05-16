from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

import sqlglot
from sqlglot import exp

from schema_retriever.utils.schema_io import SchemaDocument


def build_gold_schema(sql: str, table_docs: list[SchemaDocument], column_docs: list[SchemaDocument]) -> dict[str, Any]:
    table_lookup = _build_table_lookup(table_docs)
    column_lookup = _build_column_lookup(column_docs)
    table_ids_by_name = _build_table_id_lookup(table_docs)

    try:
        expressions = sqlglot.parse(sql, read="sqlite")
    except Exception as exc:
        return _empty_gold_schema(parse_success=False, error=str(exc))

    gold_table_ids: set[int] = set()
    gold_column_ids: set[int] = set()
    unmatched_tables: set[str] = set()
    unmatched_columns: set[str] = set()

    for expression in expressions:
        ignored_names = _collect_ignored_names(expression)
        alias_to_table = _extract_tables(
            expression,
            table_lookup,
            ignored_names,
            gold_table_ids,
            unmatched_tables,
        )
        _extract_columns(
            expression=expression,
            sql=sql,
            alias_to_table=alias_to_table,
            ignored_names=ignored_names,
            table_ids_by_name=table_ids_by_name,
            column_lookup=column_lookup,
            gold_table_ids=gold_table_ids,
            gold_column_ids=gold_column_ids,
            unmatched_columns=unmatched_columns,
        )

    return {
        "parse_success": True,
        "tables": [
            _gold_table(doc)
            for doc in sorted(table_docs, key=lambda item: item.table_id)
            if doc.table_id in gold_table_ids
        ],
        "columns": [
            _gold_column(doc)
            for doc in sorted(column_docs, key=lambda item: item.column_id or -1)
            if doc.column_id in gold_column_ids
        ],
        "unmatched_tables": sorted(unmatched_tables),
        "unmatched_columns": sorted(unmatched_columns),
    }


def _empty_gold_schema(parse_success: bool, error: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "parse_success": parse_success,
        "tables": [],
        "columns": [],
        "unmatched_tables": [],
        "unmatched_columns": [],
    }
    if error:
        result["error"] = error
    return result


def _build_table_lookup(table_docs: list[SchemaDocument]) -> dict[str, SchemaDocument]:
    lookup: dict[str, SchemaDocument] = {}
    for doc in table_docs:
        lookup[doc.table_name_original.lower()] = doc
        lookup[doc.table_name.lower()] = doc
        lookup[_normalize_name(doc.table_name_original)] = doc
        lookup[_normalize_name(doc.table_name)] = doc
    return lookup


def _build_column_lookup(column_docs: list[SchemaDocument]) -> dict[tuple[int | None, str], list[SchemaDocument]]:
    lookup: dict[tuple[int | None, str], list[SchemaDocument]] = {}
    for doc in column_docs:
        names = {doc.column_name_original or "", doc.column_name or ""}
        for name in names:
            if not name:
                continue
            lookup.setdefault((doc.table_id, name.lower()), []).append(doc)
            lookup.setdefault((None, name.lower()), []).append(doc)
            lookup.setdefault((doc.table_id, _normalize_name(name)), []).append(doc)
            lookup.setdefault((None, _normalize_name(name)), []).append(doc)
    return lookup


def _build_table_id_lookup(table_docs: list[SchemaDocument]) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for doc in table_docs:
        for name in (doc.table_name_original, doc.table_name):
            lookup[name.lower()] = doc.table_id
            lookup[_normalize_name(name)] = doc.table_id
    return lookup


def _extract_tables(
    expression: exp.Expression,
    table_lookup: dict[str, SchemaDocument],
    ignored_names: set[str],
    gold_table_ids: set[int],
    unmatched_tables: set[str],
) -> dict[str, str]:
    alias_to_table: dict[str, str] = {}
    for table in expression.find_all(exp.Table):
        table_name = table.name
        if _is_ignored_name(table_name, ignored_names):
            continue
        table_doc = table_lookup.get(table_name.lower()) or table_lookup.get(_normalize_name(table_name))
        if table_doc is None:
            unmatched_tables.add(table_name)
            continue
        gold_table_ids.add(table_doc.table_id)
        alias_to_table[table_name.lower()] = table_doc.table_name_original
        alias = table.alias
        if alias:
            alias_to_table[alias.lower()] = table_doc.table_name_original
    return alias_to_table


def _extract_columns(
    expression: exp.Expression,
    sql: str,
    alias_to_table: dict[str, str],
    ignored_names: set[str],
    table_ids_by_name: dict[str, int],
    column_lookup: dict[tuple[int | None, str], list[SchemaDocument]],
    gold_table_ids: set[int],
    gold_column_ids: set[int],
    unmatched_columns: set[str],
) -> None:
    for column in expression.find_all(exp.Column):
        column_name = column.name
        if column_name == "*":
            continue
        if _is_ignored_name(column_name, ignored_names):
            continue

        table_qualifier = column.table
        if table_qualifier and _is_ignored_name(table_qualifier, ignored_names):
            continue

        matched_docs: list[SchemaDocument] = []
        if table_qualifier:
            table_name = alias_to_table.get(table_qualifier.lower(), table_qualifier)
            table_id = table_ids_by_name.get(table_name.lower()) or table_ids_by_name.get(
                _normalize_name(table_name)
            )
            if table_id is not None:
                matched_docs = _lookup_columns(column_lookup, table_id, column_name)
        else:
            if gold_table_ids:
                for table_id in gold_table_ids:
                    matched_docs.extend(_lookup_columns(column_lookup, table_id, column_name))
            else:
                matched_docs = _lookup_columns(column_lookup, None, column_name)

        if not matched_docs and _looks_like_quoted_value(sql, column_name):
            continue

        if not matched_docs and table_qualifier:
            matched_docs = _fallback_lookup_qualified_column(
                column_lookup,
                gold_table_ids,
                column_name,
            )

        if not matched_docs:
            unmatched_columns.add(_format_unmatched_column(table_qualifier, column_name))
            continue

        for doc in matched_docs:
            if doc.column_id is not None:
                gold_column_ids.add(doc.column_id)
                gold_table_ids.add(doc.table_id)


def _collect_ignored_names(expression: exp.Expression) -> set[str]:
    ignored: set[str] = set()
    for cte in expression.find_all(exp.CTE):
        if cte.alias:
            ignored.add(cte.alias.lower())
            ignored.add(_normalize_name(cte.alias))
    for subquery in expression.find_all(exp.Subquery):
        if subquery.alias:
            ignored.add(subquery.alias.lower())
            ignored.add(_normalize_name(subquery.alias))
    for alias in expression.find_all(exp.Alias):
        if alias.alias:
            ignored.add(alias.alias.lower())
            ignored.add(_normalize_name(alias.alias))
    return ignored


def _lookup_columns(
    column_lookup: dict[tuple[int | None, str], list[SchemaDocument]],
    table_id: int | None,
    column_name: str,
) -> list[SchemaDocument]:
    exact = column_lookup.get((table_id, column_name.lower()), [])
    if exact:
        return exact
    return column_lookup.get((table_id, _normalize_name(column_name)), [])


def _fallback_lookup_qualified_column(
    column_lookup: dict[tuple[int | None, str], list[SchemaDocument]],
    gold_table_ids: set[int],
    column_name: str,
) -> list[SchemaDocument]:
    candidates: list[SchemaDocument] = []
    for table_id in gold_table_ids:
        candidates.extend(_lookup_columns(column_lookup, table_id, column_name))
    if candidates:
        return candidates

    global_candidates = _lookup_columns(column_lookup, None, column_name)
    unique_by_column_id = {doc.column_id: doc for doc in global_candidates}
    if len(unique_by_column_id) == 1:
        return list(unique_by_column_id.values())
    return []


def _looks_like_quoted_value(sql: str, value: str) -> bool:
    escaped = re.escape(value)
    return bool(re.search(rf'(?<![`\\w])["\']{escaped}["\'](?![`\\w])', sql))


def _is_ignored_name(name: str, ignored_names: set[str]) -> bool:
    return name.lower() in ignored_names or _normalize_name(name) in ignored_names


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _format_unmatched_column(table_name: str, column_name: str) -> str:
    return f"{table_name}.{column_name}" if table_name else column_name


def _gold_table(doc: SchemaDocument) -> dict[str, Any]:
    return {
        "table_id": doc.table_id,
        "table_name": doc.table_name,
        "table_name_original": doc.table_name_original,
    }


def _gold_column(doc: SchemaDocument) -> dict[str, Any]:
    data = asdict(doc)
    return {
        "table_id": data["table_id"],
        "table_name": data["table_name"],
        "table_name_original": data["table_name_original"],
        "column_id": data["column_id"],
        "column_name": data["column_name"],
        "column_name_original": data["column_name_original"],
        "column_type": data["column_type"],
    }
