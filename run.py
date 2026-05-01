"""Run NEF over the Text2KGBench DBpedia-WebNLG test set.

Usage:
    python run.py                       # all 19 domains
    python run.py --domain 1_university # one domain
    python run.py --domain 1_university --limit 5 --ground
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from fewshot import load_training_examples, sample_examples
from nef import extract
from ontology_index import load_all_ontologies
from redis_index import RedisEntityLinking


DBPEDIA_SUBDIR = Path("data") / "dbpedia_webnlg"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NEF on Text2KGBench DBpedia-WebNLG test set.")
    p.add_argument(
        "--data",
        default=os.environ.get("TEXT2KGBENCH_PATH"),
        help="Path to the cloned Text2KGBench repo root (or set TEXT2KGBENCH_PATH).",
    )
    p.add_argument("--domain", help='e.g. "1_university". Default: all 19 domains.')
    p.add_argument("--limit", type=int, default=None, help="Cap test sentences per domain.")
    p.add_argument("--shots", type=int, default=int(os.environ.get("NEF_SHOTS", "6")))
    p.add_argument("--seed", type=int, default=42, help="Few-shot sampling seed.")
    p.add_argument("--out", default="predictions", help="Output dir for JSONL predictions.")
    p.add_argument("--ground", action="store_true", help="Ground entities via Redis.")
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
        examples = sample_examples(
            load_training_examples(train_file), k=args.shots, seed=args.seed
        )

        with open(test_file) as f:
            tests = [json.loads(line) for line in f if line.strip()]
        if args.limit:
            tests = tests[: args.limit]

        out_path = out_dir / f"ont_{domain}_predictions.jsonl"
        print(f"[{domain}] {len(tests)} sentences -> {out_path}")
        with open(out_path, "w") as f_out:
            for t in tests:
                triples = extract(
                    sentence=t["sent"],
                    ontology=ontology,
                    examples=examples,
                    redis=redis,
                    ground=args.ground,
                )
                f_out.write(
                    json.dumps(
                        {"id": t["id"], "sent": t["sent"], "triples": triples},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                print(f"  {t['id']}: {len(triples)} triples")

    return 0


if __name__ == "__main__":
    sys.exit(main())
