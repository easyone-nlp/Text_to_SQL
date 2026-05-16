from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schema_retriever.utils.schema_io import dataset_specs, read_json
from schema_retriever.utils.sql_generator import (
    build_text_to_sql_prompt,
    clean_generated_sql,
    _resolve_device,
    _resolve_dtype,
    _resolve_model_name_or_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate SQL for a few schema-linking examples and inspect generated "
            "token log-probabilities."
        )
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dataset", choices=["bird", "spider"], required=True)
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    parser.add_argument(
        "--schema-linking-path",
        type=Path,
        default=None,
        help=(
            "Input JSON from run_schema_linking.py. Defaults to "
            "schema_retriever/data/schema_linking/{dataset}_{split}.json."
        ),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help=(
            "Where to write the detailed JSON report. Defaults to "
            "schema_retriever/data/logprob_inspection/{dataset}_{split}_logprobs.json."
        ),
    )
    parser.add_argument("--model-name", default="seeklhy/codes-15b")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument("--max-input-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--table-top-k", type=int, default=5)
    parser.add_argument("--column-top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=None,
        help="Specific 0-based row indices from the schema-linking file.",
    )
    parser.add_argument(
        "--question-ids",
        nargs="+",
        default=None,
        help="Specific question_id values from the schema-linking file.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--include-prompt", action="store_true")
    parser.add_argument(
        "--top-k-logprobs",
        type=int,
        default=5,
        help="Number of top next-token candidates to store for each generated token.",
    )
    parser.add_argument(
        "--low-logprob-threshold",
        type=float,
        default=-2.0,
        help="Mark tokens with logprob <= this value as low confidence.",
    )
    parser.add_argument(
        "--low-margin-threshold",
        type=float,
        default=0.5,
        help="Mark tokens whose top1-top2 logprob margin <= this value as low confidence.",
    )
    parser.add_argument(
        "--print-lowest",
        type=int,
        default=12,
        help="Number of lowest-confidence tokens to print per example.",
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
    output_path = args.output_path or (
        args.project_root
        / "schema_retriever"
        / "data"
        / "logprob_inspection"
        / f"{args.dataset}_{args.split}_logprobs.json"
    )

    _log(started_at, f"Loading rows from {schema_linking_path}...")
    rows = _select_rows(read_json(schema_linking_path), args)
    _log(started_at, f"Selected {len(rows)} rows.")

    _log(started_at, "Loading dataset schemas...")
    specs = dataset_specs(args.project_root)
    spec = specs[(args.dataset, args.split)]
    schemas_by_db = {schema["db_id"]: schema for schema in read_json(spec.tables_path)}

    _log(started_at, f"Loading model {args.model_name}...")
    model_bundle = _load_model(args)
    _log(started_at, "Model loaded.")

    reports: list[dict[str, Any]] = []
    for position, row in enumerate(rows, start=1):
        prompt = build_text_to_sql_prompt(
            row=row,
            schema_record=schemas_by_db.get(row["db_id"]),
            table_top_k=args.table_top_k,
            column_top_k=args.column_top_k,
        )
        _log(
            started_at,
            f"[{position}/{len(rows)}] Generating qid={row['question_id']} db={row['db_id']}...",
        )
        report = _generate_with_logprobs(
            row=row,
            prompt=prompt,
            model_bundle=model_bundle,
            args=args,
        )
        if args.include_prompt:
            report["prompt"] = prompt
        reports.append(report)
        _print_summary(report, args.print_lowest)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
        f.write("\n")
    _log(started_at, f"Wrote logprob report to {output_path}.")


def _select_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.indices:
        return [rows[index] for index in args.indices]
    if args.question_ids:
        wanted = {str(question_id) for question_id in args.question_ids}
        selected = [row for row in rows if str(row.get("question_id")) in wanted]
        if len(selected) != len(wanted):
            found = {str(row.get("question_id")) for row in selected}
            missing = sorted(wanted - found)
            raise ValueError(f"Question ids not found: {missing}")
        return selected
    return rows[: args.limit]


def _load_model(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.torch_dtype, device)
    model_name_or_path = _resolve_model_name_or_path(args.model_name, args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "local_files_only": args.local_files_only,
    }
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    except TypeError:
        model_kwargs.pop("dtype", None)
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    model.to(device)
    model.eval()
    return {"model": model, "tokenizer": tokenizer, "device": device}


def _generate_with_logprobs(
    row: dict[str, Any],
    prompt: str,
    model_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    model = model_bundle["model"]
    tokenizer = model_bundle["tokenizer"]
    device = model_bundle["device"]
    prepared_prompt = _prepare_prompt(tokenizer, prompt)
    inputs = tokenizer(
        prepared_prompt,
        truncation=True,
        max_length=args.max_input_length,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    do_sample = args.temperature > 0
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    if do_sample:
        generation_kwargs["temperature"] = args.temperature
        generation_kwargs["top_p"] = args.top_p

    with torch.inference_mode():
        outputs = model.generate(**inputs, **generation_kwargs)

    input_length = inputs["input_ids"].shape[1]
    generated_ids = outputs.sequences[0, input_length:]
    raw_generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    generated_sql = clean_generated_sql(_strip_post_sql_text(raw_generated_text))
    token_reports = _build_token_reports(
        tokenizer=tokenizer,
        generated_ids=generated_ids,
        scores=outputs.scores,
        top_k=args.top_k_logprobs,
        low_logprob_threshold=args.low_logprob_threshold,
        low_margin_threshold=args.low_margin_threshold,
    )

    low_confidence_tokens = [
        token for token in token_reports if token["is_low_confidence"]
    ]
    clause_summary = _summarize_by_clause(token_reports)
    mean_logprob = (
        sum(token["logprob"] for token in token_reports) / len(token_reports)
        if token_reports
        else None
    )
    min_logprob = min((token["logprob"] for token in token_reports), default=None)
    return {
        "dataset": row["dataset"],
        "split": row["split"],
        "question_id": row["question_id"],
        "db_id": row["db_id"],
        "question": row["question"],
        "evidence": row.get("evidence", ""),
        "gold_sql": row.get("sql", ""),
        "raw_generated_text": raw_generated_text,
        "predicted_sql": generated_sql,
        "mean_logprob": mean_logprob,
        "min_logprob": min_logprob,
        "num_generated_tokens": len(token_reports),
        "num_low_confidence_tokens": len(low_confidence_tokens),
        "clause_summary": clause_summary,
        "low_confidence_tokens": low_confidence_tokens,
        "tokens": token_reports,
    }


def _prepare_prompt(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def _strip_post_sql_text(text: str) -> str:
    return re.split(
        r"\n\s*(?:Explanation|Reasoning|Question|Answer)\s*:",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]


def _build_token_reports(
    tokenizer: Any,
    generated_ids: torch.Tensor,
    scores: tuple[torch.Tensor, ...],
    top_k: int,
    low_logprob_threshold: float,
    low_margin_threshold: float,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    cumulative_text = ""
    num_steps = min(len(generated_ids), len(scores))
    for step in range(num_steps):
        token_id = int(generated_ids[step].item())
        token_text = tokenizer.decode([token_id], skip_special_tokens=False)
        cumulative_text += token_text

        step_logprobs = torch.log_softmax(scores[step][0].float(), dim=-1)
        token_logprob = float(step_logprobs[token_id].item())
        top_logprobs, top_ids = torch.topk(step_logprobs, k=min(top_k, step_logprobs.shape[-1]))
        top_candidates = [
            {
                "token_id": int(candidate_id.item()),
                "token": tokenizer.decode([int(candidate_id.item())], skip_special_tokens=False),
                "logprob": float(candidate_logprob.item()),
                "prob": float(math.exp(candidate_logprob.item())),
            }
            for candidate_logprob, candidate_id in zip(top_logprobs, top_ids)
        ]
        margin = (
            float((top_logprobs[0] - top_logprobs[1]).item())
            if len(top_logprobs) > 1
            else None
        )
        entropy = _entropy_from_logprobs(step_logprobs)
        reports.append(
            {
                "step": step,
                "token_id": token_id,
                "token": token_text,
                "text_so_far": cumulative_text,
                "clause": _infer_clause(cumulative_text),
                "logprob": token_logprob,
                "prob": float(math.exp(token_logprob)),
                "top1_top2_logprob_margin": margin,
                "entropy": entropy,
                "top_candidates": top_candidates,
                "is_low_confidence": token_logprob <= low_logprob_threshold
                or (margin is not None and margin <= low_margin_threshold),
            }
        )
    return reports


def _entropy_from_logprobs(logprobs: torch.Tensor) -> float:
    probs = torch.exp(logprobs)
    entropy = -(probs * logprobs).sum()
    return float(entropy.item())


def _infer_clause(text_so_far: str) -> str:
    upper_text = text_so_far.upper()
    if re.search(r"\b(?:EXPLANATION|REASONING|QUESTION|ANSWER)\s*:", upper_text):
        return "POST_SQL"
    clause_positions: dict[str, int] = {}
    for clause, pattern in [
        ("WITH", r"\bWITH\b"),
        ("SELECT", r"\bSELECT\b"),
        ("FROM", r"\bFROM\b"),
        ("JOIN", r"\bJOIN\b"),
        ("ON", r"\bON\b"),
        ("WHERE", r"\bWHERE\b"),
        ("GROUP BY", r"\bGROUP\s+BY\b"),
        ("HAVING", r"\bHAVING\b"),
        ("ORDER BY", r"\bORDER\s+BY\b"),
        ("LIMIT", r"\bLIMIT\b"),
    ]:
        matches = list(re.finditer(pattern, upper_text))
        clause_positions[clause] = matches[-1].start() if matches else -1
    clause, position = max(clause_positions.items(), key=lambda item: item[1])
    return clause if position >= 0 else "PREFIX"


def _summarize_by_clause(token_reports: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for token in token_reports:
        grouped.setdefault(token["clause"], []).append(token)
    summary: dict[str, dict[str, Any]] = {}
    for clause, tokens in grouped.items():
        logprobs = [token["logprob"] for token in tokens]
        summary[clause] = {
            "num_tokens": len(tokens),
            "mean_logprob": sum(logprobs) / len(logprobs),
            "min_logprob": min(logprobs),
            "num_low_confidence_tokens": sum(
                1 for token in tokens if token["is_low_confidence"]
            ),
        }
    return summary


def _print_summary(report: dict[str, Any], print_lowest: int) -> None:
    print("\n" + "=" * 88)
    print(f"qid={report['question_id']} db={report['db_id']}")
    print(f"Q: {report['question']}")
    if report.get("evidence"):
        print(f"Evidence: {report['evidence']}")
    print(f"Gold: {report['gold_sql']}")
    print(f"Pred: {report['predicted_sql']}")
    print(
        "Token stats: "
        f"n={report['num_generated_tokens']}, "
        f"mean_logprob={_fmt(report['mean_logprob'])}, "
        f"min_logprob={_fmt(report['min_logprob'])}, "
        f"low_conf={report['num_low_confidence_tokens']}"
    )
    print("Lowest-confidence generated tokens:")
    lowest = sorted(report["tokens"], key=lambda item: item["logprob"])[:print_lowest]
    for token in lowest:
        candidates = ", ".join(
            f"{candidate['token']!r}:{candidate['logprob']:.2f}"
            for candidate in token["top_candidates"][:3]
        )
        print(
            f"  step={token['step']:>3} "
            f"clause={token['clause']:<8} "
            f"token={token['token']!r:<14} "
            f"logprob={token['logprob']:>7.2f} "
            f"prob={token['prob']:.4f} "
            f"margin={_fmt(token['top1_top2_logprob_margin'])} "
            f"top={candidates}"
        )


def _fmt(value: float | None) -> str:
    return "None" if value is None else f"{value:.2f}"


def _log(started_at: float, message: str) -> None:
    elapsed = int(time.perf_counter() - started_at)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] {message}", flush=True)


if __name__ == "__main__":
    main()
