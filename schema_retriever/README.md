# Schema Retriever

Build table-first schema linking files for BIRD and Spider.

```bash
conda run -n t2s python schema_retriever/scripts/run_schema_linking.py \
  --dataset all \
  --split all \
  --local-files-only \
  --overwrite
```

For a smoke test:

```bash
conda run -n t2s python schema_retriever/scripts/run_schema_linking.py \
  --dataset bird \
  --split train \
  --limit 5 \
  --local-files-only \
  --overwrite
```

Outputs are written as indented JSON arrays to `schema_retriever/data/schema_linking/*.json`.

BIRD retrieval queries include both the question and evidence. Spider has no evidence
field, so retrieval uses the question only. Each row also includes `gold_schema`,
parsed from the gold SQL with table and column labels.

To export the exact table/column texts used as embedding inputs:

```bash
conda run -n t2s python schema_retriever/scripts/export_embedding_inputs.py \
  --dataset bird \
  --split dev \
  --overwrite
```

Outputs are JSON arrays under `schema_retriever/data/embedding_inputs/*.json`.
Each row includes `dataset`, `split`, `db_id`, `kind`, schema metadata, and
the `text` field that is passed to the embedding model.

## SQL generation

After schema linking, generate SQL with a Coder model. The default backend is
vLLM and the default model is `seeklhy/codes-15b`:

```bash
cd /home/dilab/Desktop/Jiwon/Text-to-SQL
conda run --no-capture-output -n t2s python -c "import vllm; print(vllm.__version__)"
conda run --no-capture-output -n t2s python schema_retriever/scripts/run_sql_generation.py \
  --dataset bird \
  --split dev \
  --overwrite
```

For a quick smoke test:

```bash
cd /home/dilab/Desktop/Jiwon/Text-to-SQL
conda run --no-capture-output -n t2s python schema_retriever/scripts/run_sql_generation.py \
  --dataset bird \
  --split dev \
  --limit 2 \
  --overwrite \
  --include-prompt
```

Outputs are written to `schema_retriever/data/sql_generation/*_predictions.json`.
Each row includes `predicted_sql`, `gold_sql`, and the compact `retrieved_schema`
block used for generation.

By default, generation uses `seeklhy/codes-15b`. Override `--model-name` with a
local directory that contains `config.json` and tokenizer files if you already
downloaded the model. Add `--local-files-only` only when the model is already
cached or stored locally.

If vLLM is unavailable or you need the previous Hugging Face generation path,
pass `--backend transformers --batch-size 1`. For multi-GPU vLLM runs, set
`--tensor-parallel-size` to the number of GPUs.

The generator prompt passes retrieved schema as a compact table-grouped block:

- original table and column identifiers are wrapped in backticks;
- semantic aliases are included as metadata, not as SQL identifiers;
- columns are grouped under their retrieved tables;
- primary/foreign-key metadata and foreign-key relations are included when they
  are available from the dataset `tables.json`;
- retrieval scores are omitted from the prompt to avoid distracting the decoder.

This format is usually better for code models than passing the raw schema-linking
JSON because it looks closer to a database specification while staying short
enough for a 15B decoder context window.
