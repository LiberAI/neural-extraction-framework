"""Run NEF over the Text2KGBench DBpedia-WebNLG test set (benchmark / eval mode).

Usage:
    python run.py --eval                       # all 19 domains
    python run.py --eval --domain 1_university # one domain
    python run.py --eval --domain 1_university --limit 5 --ground

Canonical (non-benchmark) single-sentence runs: `python nef.py -s \"...\" --ground` (see nef.py -h).
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from tqdm import tqdm

from fewshot import BM25Retriever, load_training_examples, sample_examples
from nef import extract
from ontology_index import load_all_ontologies
from redis_index import RedisEntityLinking


DBPEDIA_SUBDIR = Path("data") / "dbpedia_webnlg"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NEF on Text2KGBench DBpedia-WebNLG test set.")
    p.add_argument(
        "--eval",
        action="store_true",
        required=True,
        help="Required: run in benchmark/eval mode (Text2KGBench). For single-sentence canonical mode use nef.py without --eval.",
    )
    p.add_argument(
        "--data",
        default=os.environ.get("TEXT2KGBENCH_PATH"),
        help="Path to the cloned Text2KGBench repo root (or set TEXT2KGBENCH_PATH).",
    )
    p.add_argument("--domain", help='e.g. "1_university". Default: all 19 domains.')
    p.add_argument("--limit", type=int, default=None, help="Cap test sentences per domain.")
    p.add_argument("--ids", help="Comma-separated test IDs (or just numeric suffixes) to run; overrides --limit.")
    p.add_argument("--shots", type=int, default=int(os.environ.get("NEF_SHOTS", "6")))
    p.add_argument("--seed", type=int, default=42, help="Few-shot sampling seed.")
    p.add_argument("--out", default="predictions", help="Output dir for JSONL predictions.")
    p.add_argument("--ground", action="store_true", help="Ground entities via Redis.")
    p.add_argument(
        "--completeness",
        action="store_true",
        default=os.environ.get("NEF_COMPLETENESS_CHECK", "").lower() in ("1", "true", "yes"),
        help="Run a second LLM pass to find triples missed by the first extraction.",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=int(os.environ.get("NEF_PARALLEL", "8")),
        help="Number of concurrent extraction workers (default 8).",
    )
    p.add_argument(
        "--retrieval",
        choices=("random", "bm25"),
        default=os.environ.get("NEF_RETRIEVAL", "bm25"),
        help="How to pick few-shot examples: random sample or BM25 per sentence.",
    )
    p.add_argument(
        "--mmr-lambda",
        type=float,
        default=float(os.environ.get("NEF_MMR_LAMBDA", "0.5")),
        help="MMR diversity blend for BM25 retrieval. 1.0 = pure relevance, 0.5 = balanced (default).",
    )
    return p.parse_args()


def make_redis() -> RedisEntityLinking:
    return RedisEntityLinking(
        host=os.environ["REDIS_HOST"],
        port=int(os.environ["REDIS_PORT"]),
        password=os.environ.get("REDIS_PASSWORD") or None,
        redirect_cap=int(os.environ.get("NEF_REDIRECT_CAP", "20")),
    )


def domain_from_test_filename(path: Path) -> str:
    # ont_1_university_test.jsonl -> 1_university
    return path.stem.removeprefix("ont_").removesuffix("_test")


def main() -> int:
    load_dotenv()
    args = parse_args()

    if not args.data:
        print("error: --data or TEXT2KGBENCH_PATH must be set", file=sys.stderr)
        return 2

    base = Path(args.data) / DBPEDIA_SUBDIR
    if not base.exists():
        print(f"error: {base} does not exist", file=sys.stderr)
        return 2

    ontologies = load_all_ontologies(base / "ontologies")

    redis: Optional[RedisEntityLinking] = make_redis() if args.ground else None

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_files = sorted((base / "test").glob("ont_*_test.jsonl"))
    if args.domain:
        test_files = [f for f in test_files if f.name == f"ont_{args.domain}_test.jsonl"]
        if not test_files:
            print(f"error: no test file for domain {args.domain!r}", file=sys.stderr)
            return 2

    for test_file in test_files:
        domain = domain_from_test_filename(test_file)
        ont_id = f"ont_{domain}"
        ontology = ontologies[ont_id]

        train_file = base / "train" / f"ont_{domain}_train.jsonl"
        train_examples = load_training_examples(train_file)
        if args.retrieval == "bm25":
            retriever = BM25Retriever(train_examples, mmr_lambda=args.mmr_lambda)
            pick_examples = lambda sent: retriever.retrieve(sent, k=args.shots)
        else:
            sampled = sample_examples(train_examples, k=args.shots, seed=args.seed)
            pick_examples = lambda sent: sampled

        with open(test_file) as f:
            tests = [json.loads(line) for line in f if line.strip()]
        if args.ids:
            wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
            tests = [
                t for t in tests
                if t["id"] in wanted or t["id"].rsplit("_", 1)[-1] in wanted
            ]
        elif args.limit:
            tests = tests[: args.limit]

        out_path = out_dir / f"ont_{domain}_predictions.jsonl"
        print(f"[{domain}] {len(tests)} sentences -> {out_path} (workers={args.parallel}, retrieval={args.retrieval})")

        def _do(t):
            try:
                triples = extract(
                    sentence=t["sent"],
                    ontology=ontology,
                    examples=pick_examples(t["sent"]),
                    redis=redis,
                    ground=args.ground,
                    completeness=args.completeness,
                )
                return t["id"], triples, None
            except Exception as e:
                return t["id"], [], repr(e)

        results: dict[str, list] = {}
        errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
            futures = [ex.submit(_do, t) for t in tests]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"[{domain}]"):
                tid, triples, err = fut.result()
                results[tid] = triples
                if err:
                    errors[tid] = err

        # Write in original test-file order so output is deterministic.
        with open(out_path, "w") as f_out:
            for t in tests:
                f_out.write(
                    json.dumps(
                        {"id": t["id"], "sent": t["sent"], "triples": results.get(t["id"], [])},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        if errors:
            print(f"  {len(errors)} sentence(s) errored; first: {next(iter(errors.items()))}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
