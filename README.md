# Neural Extraction Framework (NEF)

Hybrid pipeline: **LLM extraction** → optional **Redis entity linking** → predicate handling (FAISS over the full DBpedia ontology in **canonical** mode, or ontology-constrained IDs in **eval** mode) → **LLM disambiguation** over candidate sets.

## Setup

```bash
pipenv install
pipenv shell   # or: pipenv run python …
```

Optional: copy `.env` and set variables below. `run.py` loads `.env` via `python-dotenv`; you can `export` the same vars for `nef.py`.

## Environment (common)

| Variable | Purpose |
|----------|---------|
| `OPENAI_MODEL` | Chat model, e.g. `local/gpt-4o-mini` or `openai/gpt-4o-mini` (see [`llm.py`](llm.py)). |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` | Required when model prefix is `local/…`. |
| `OPENROUTER_API_KEY` | Required for non-`local/` models (OpenRouter). |
| `REDIS_HOST`, `REDIS_PORT` | Required with `--ground`. |
| `REDIS_PASSWORD` | Optional. |
| `NEF_GROUND_CANDIDATES` | Max Redis candidates per surface (default `5`). |
| `NEF_REDIRECT_CAP` | Redirect fan-out cap (default `20`). |

**Canonical mode only** (query embeddings for predicate retrieval):

| Variable | Purpose |
|----------|---------|
| `GEMINI_API_KEY` | Or pass `--gemini-api-key` to [`nef.py`](nef.py). Used by `google-genai` for `gemini-embedding-001`. |

**Benchmark data** ([`run.py`](run.py), [`score.py`](score.py)):

| Variable | Purpose |
|----------|---------|
| `TEXT2KGBENCH_PATH` | Root of the cloned Text2KGBench repo (same as `run.py --data`). |

---

## Canonical mode (default): one sentence, full DBpedia ontology

- **Input:** natural language; predicates are **phrases** (not ontology IDs).
- **Predicates:** FAISS cosine search over [`embeddings.npy`](embeddings.npy) + [`predicates.csv`](predicates.csv), with metadata from [`dbpedia-20250806.owl.rdf`](dbpedia-20250806.owl.rdf).
- **Disambiguation:** joint choice of predicate URI + subject/object URIs from Redis candidates.

```bash
pipenv run python nef.py \
  -s "Apple was founded by Steve Jobs." \
  --ground --completeness
```

Useful flags: `-v` / `--verbose`, `--trace-file path.log` (with verbose, writes stderr trace to that file), `--predicate-threshold`, `--top-k-predicates`, paths `--embeddings`, `--predicates`, `--owl`.

**Stdout JSON** (single object):

```json
{
  "input": "…",
  "triples": [ { "subject": "http://…", "predicate": "http://…", "object": "http://…", "meta": { … } } ],
  "retrieval_report": [ { "input_predicate_phrase": "…", "subject_text": "…", "object_text": "…" } ]
}
```

Without `--ground`, entities are not linked; output is still JSON but surfaces may be ungrounded depending on pipeline exit.

---

## Eval mode (single sentence): Text2KGBench-style, one ontology JSON

Predicates must be **IDs from that ontology**; disambiguation is **entity-only** over Redis (same shared `extract()` path as the benchmark).

```bash
pipenv run python nef.py --eval \
  --ontology-json /path/to/Text2KGBench/.../ontologies/ont_1_university.json \
  -s "Your test sentence." \
  --ground --completeness
```

**Stdout JSON:**

```json
{ "input": "…", "triples": [ { "sub": "…", "rel": "…", "obj": "…" } ] }
```

(`triples` shape matches Text2KGBench / `run.py` predictions.)

---

## Benchmark: full DBpedia–WebNLG test set

[`run.py`](run.py) always requires **`--eval`**. It walks Text2KGBench test JSONL files, calls `extract()` with retrieved few-shot examples, and writes **JSONL** under `--out` (default `predictions/`).

```bash
export TEXT2KGBENCH_PATH=/path/to/Text2KGBench
pipenv run python run.py --eval --ground
# one domain, dry run size:
pipenv run python run.py --eval --domain 1_university --limit 10 --ground
```

See `pipenv run python run.py --help` for `--shots`, `--parallel`, `--retrieval`, `--mmr-lambda`, etc.

**Scoring** ([`score.py`](score.py)): expects prediction JSONL per domain next to ground truth under `TEXT2KGBENCH_PATH` (or override in `score.py`).

```bash
export TEXT2KGBENCH_PATH=/path/to/Text2KGBench
pipenv run python score.py predictions_full
```

---

## Help

```bash
pipenv run python nef.py --help
pipenv run python run.py --help
```

## Related files

| File | Role |
|------|------|
| [`nef.py`](nef.py) | CLI: canonical vs `--eval`; shared `extract()` for eval. |
| [`canonical.py`](canonical.py) | Canonical-only orchestration (FAISS + joint disambiguation). |
| [`predicate_index.py`](predicate_index.py) | Embeddings index + Gemini query embeddings. |
| [`redis_index.py`](redis_index.py) | Redis surface → URI candidates. |
| [`Emeddings.py`](Emeddings.py) | Reference script to regenerate predicate embeddings (optional). |
