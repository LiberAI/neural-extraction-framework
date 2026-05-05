"""Neural Extraction Framework — agentic RDF extraction pipeline.

Per sentence:
  1. Build a constrained prompt: ontology predicates + 6-shot examples.
  2. LLM emits candidate triples in JSON.
  3. Filter triples whose `rel` is not in the ontology.
  4. Optionally ground entity-typed sub/obj via Redis (top-N candidates) +
     a second LLM call that disambiguates each surface form against the
     original sentence.
"""

import argparse
import contextlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm import get_model, get_temperature, is_local_model, make_client
from ontology_index import Ontology, load_ontology
from redis_index import RedisEntityLinking


SYSTEM_PROMPT = (
    "You are an information extraction system that extracts RDF-style triples from natural language.\n"
    "You MUST use ONLY predicates from the provided ontology. Each triple has:\n"
    "  - sub: subject entity, an underscore-joined surface form (e.g. \"AWH_Engineering_College\")\n"
    "  - rel: predicate id, MUST be one of the listed ontology predicates\n"
    "  - obj: either an entity surface form (underscore-joined) or a literal in double quotes\n"
    "When multiple predicates could apply, choose the MOST SPECIFIC one. Prefer\n"
    "  city / state / country / region over a generic \"location\" when the object\n"
    "  clearly is a city/state/country. Prefer the typed predicate over a generic one.\n"
    "Return ONLY a JSON object of the form {\"triples\": [{\"sub\": \"...\", \"rel\": \"...\", \"obj\": \"...\"}]}.\n"
    "No prose, no markdown — JSON only."
)


def _reasoning_kwargs() -> Dict[str, Any]:
    """Build kwargs for chat.completions.create from NEF_REASONING_EFFORT.

    Only applied for local models (where Ollama maps it to its `think` flag).
    Sending it to remote OpenRouter providers like gpt-4o would error.
    """
    effort = os.environ.get("NEF_REASONING_EFFORT", "").strip()
    if not effort or not is_local_model():
        return {}
    return {"reasoning_effort": effort}


def build_user_prompt(
    ontology: Ontology,
    examples: List[Dict[str, Any]],
    sentence: str,
) -> str:
    lines: List[str] = []
    lines.append(f"# Ontology: {ontology.title}")
    lines.append("")
    lines.append("## Concepts")
    for c in ontology.concepts:
        lines.append(f"- {c.qid}")
    lines.append("")
    lines.append("## Predicates (rel must be one of these)")
    for r in ontology.relations:
        lines.append(f"- {r.pid}  (domain={r.domain}, range={r.range})")
    lines.append("")
    lines.append("## Examples")
    for ex in examples:
        lines.append(f"Sentence: {ex['sent']}")
        lines.append(f"Output: {json.dumps({'triples': ex['triples']}, ensure_ascii=False)}")
        lines.append("")
    lines.append("## Now extract triples for this sentence")
    lines.append(f"Sentence: {sentence}")
    lines.append("Output:")
    return "\n".join(lines)


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json_response(text: str) -> Dict[str, Any]:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    return json.loads(cleaned)


def filter_predicates(
    triples: List[Dict[str, Any]],
    ontology: Ontology,
) -> List[Dict[str, Any]]:
    pids = set(ontology.relation_pids)
    return [t for t in triples if t.get("rel") in pids]


def _strip_quotes(obj: str) -> str:
    if len(obj) >= 2 and obj[0] == '"' and obj[-1] == '"':
        return obj[1:-1]
    return obj


def _redis_candidates(surface: str, redis: RedisEntityLinking, top_n: int) -> List[str]:
    raw = redis.lookup(surface.replace("_", " "), top_k=top_n)
    return [name for name, _score in raw]


DISAMBIG_SYSTEM_PROMPT = (
    "You are a strict entity-disambiguation assistant.\n"
    "Given a sentence and, for each surface form, a list of candidate entity names,\n"
    "pick the ONE candidate that best matches what the sentence refers to.\n"
    "Return ONLY a JSON object mapping each surface form to the chosen candidate.\n"
    "No prose, no markdown — JSON only."
)


REFORMULATE_SYSTEM_PROMPT = (
    "You are an entity-correction assistant.\n"
    "Each input surface form failed to match any DBpedia entity. Re-read the\n"
    "original sentence and propose a corrected, underscore-joined surface form\n"
    "that is more likely to be a real DBpedia entity. Typical corrections:\n"
    "  - drop prepositional qualifiers (e.g. \"X_at_Y\" -> \"X\")\n"
    "  - drop honorifics or titles (\"Dr._J._Smith\" -> \"J._Smith\")\n"
    "  - fix obvious capitalization or spelling\n"
    "If no correction seems plausible, return the original form unchanged.\n"
    "Return ONLY JSON: {\"<original>\": \"<corrected>\"}. No prose, no markdown."
)


def reformulate_failed_surfaces(
    sentence: str,
    failed: Dict[str, List[str]],
) -> Dict[str, str]:
    """Ask the LLM to propose corrected surface forms for ones Redis couldn't match.

    `failed` maps original surface form -> list of role descriptions
    (e.g. ["sub of academicStaffSize"]). Returns sf -> proposed correction
    (may equal the original if the model declined).
    """
    if not failed:
        return {}
    lines = [f"Sentence: {sentence}", ""]
    lines.append("Failed surface forms (with their role in the extracted triples):")
    for sf, roles in failed.items():
        lines.append(f'- "{sf}"  ({"; ".join(roles)})')
    lines.append("")
    lines.append('Return JSON: {"<original>": "<corrected underscore-joined form>"}')

    client = make_client()
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": REFORMULATE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = parse_json_response(raw)
    except json.JSONDecodeError:
        parsed = {}

    out: Dict[str, str] = {}
    for sf in failed:
        v = parsed.get(sf) if isinstance(parsed, dict) else None
        if isinstance(v, str) and v.strip():
            out[sf] = v.strip()
        else:
            out[sf] = sf
    return out


def disambiguate_entities(
    sentence: str,
    candidates: Dict[str, List[str]],
) -> Dict[str, str]:
    """Resolve each surface form to one entity name from its candidate list.

    Skips the LLM call when a surface form has 0 or 1 candidates. Returns a
    map covering every surface form: empty-candidate forms map to themselves.
    """
    needs_llm: Dict[str, List[str]] = {}
    chosen: Dict[str, str] = {}
    for sf, cands in candidates.items():
        if not cands:
            chosen[sf] = sf
        elif len(cands) == 1:
            chosen[sf] = cands[0]
        else:
            needs_llm[sf] = cands

    if not needs_llm:
        return chosen

    lines = [f'Sentence: "{sentence}"', ""]
    lines.append("For each surface form, pick the entity name that best matches what is referred to in the sentence.")
    lines.append("Choose strictly from the listed candidates.")
    lines.append("")
    for sf, cands in needs_llm.items():
        lines.append(f'"{sf}":')
        for c in cands:
            lines.append(f"  - {c}")
        lines.append("")
    lines.append('Return ONLY JSON, e.g. {"<surface form>": "<chosen candidate>"}.')
    user = "\n".join(lines)

    client = make_client()
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": DISAMBIG_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = parse_json_response(raw)
    except json.JSONDecodeError:
        parsed = {}

    for sf, cands in needs_llm.items():
        v = parsed.get(sf) if isinstance(parsed, dict) else None
        chosen[sf] = v if isinstance(v, str) and v in cands else cands[0]
    return chosen


COMPLETENESS_SYSTEM_PROMPT = (
    "You are a completeness checker for triple extraction.\n"
    "Given the original sentence, the ontology predicates, and the triples\n"
    "already extracted, identify ADDITIONAL triples that are clearly stated in\n"
    "the sentence but missing from the list. Use only predicates from the\n"
    "ontology. Be CONSERVATIVE — only add triples explicitly supported by the\n"
    "sentence. If nothing is missing, return an empty list.\n"
    "Return ONLY JSON: {\"missing_triples\": [{\"sub\": ..., \"rel\": ..., \"obj\": ...}]}.\n"
    "No prose, no markdown."
)


def completeness_check(
    sentence: str,
    ontology: Ontology,
    examples: List[Dict[str, Any]],
    extracted: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Ask the LLM to find triples that should have been extracted but weren't."""
    lines: List[str] = []
    lines.append(f"# Ontology: {ontology.title}")
    lines.append("")
    lines.append("## Predicates (rel must be one of these)")
    for r in ontology.relations:
        lines.append(f"- {r.pid}  (domain={r.domain}, range={r.range})")
    lines.append("")
    lines.append("## Reference examples (sentence -> full triple set)")
    for ex in examples:
        lines.append(f"Sentence: {ex['sent']}")
        lines.append(f"Triples : {json.dumps(ex['triples'], ensure_ascii=False)}")
        lines.append("")
    lines.append("## Sentence to check")
    lines.append(f"Sentence: {sentence}")
    lines.append(f"Already extracted: {json.dumps(extracted, ensure_ascii=False)}")
    lines.append("")
    lines.append('Return ONLY JSON: {"missing_triples": [...]}')

    client = make_client()
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": COMPLETENESS_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = parse_json_response(raw)
    except json.JSONDecodeError:
        return []
    return parsed.get("missing_triples", []) or []


def ground_triples(
    triples: List[Dict[str, Any]],
    ontology: Ontology,
    redis: RedisEntityLinking,
    sentence: str,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Ground entity-typed sub/obj via Redis candidates + LLM disambiguation.

    Per Text2KGBench convention: an entity-typed object whose surface form has
    no Redis hit (i.e. no DBpedia entity) is emitted as a quoted string literal
    with spaces, not an underscored entity name. Subjects always remain entities.
    """
    if not redis.available:
        return triples

    # Collect unique surface forms with their role contexts (for the reformulator).
    sf_roles: Dict[str, List[str]] = {}
    for t in triples:
        rel = ontology.relation(t["rel"])
        if rel is None:
            continue
        sf_roles.setdefault(t["sub"], []).append(f"sub of {t['rel']}")
        if not rel.is_literal:
            sf_roles.setdefault(_strip_quotes(t["obj"]), []).append(f"obj of {t['rel']}")

    # Initial Redis lookup, one per unique surface form.
    redis_results: Dict[str, List[str]] = {
        sf: _redis_candidates(sf, redis, top_n) for sf in sf_roles
    }

    # Self-correction: ask the agent to reformulate any surface form Redis missed.
    failed = {sf: roles for sf, roles in sf_roles.items() if not redis_results[sf]}
    corrections = reformulate_failed_surfaces(sentence, failed)

    # Preferred form per surface: the corrected form if it gained Redis hits, else original.
    preferred: Dict[str, str] = {sf: sf for sf in sf_roles}
    for orig, new_sf in corrections.items():
        if new_sf == orig:
            continue
        new_hits = _redis_candidates(new_sf, redis, top_n)
        if new_hits:
            redis_results[orig] = new_hits
            preferred[orig] = new_sf

    # Disambiguation candidate set. When reformulation succeeded the original is
    # known-bad (not in DBpedia), so we drop it — otherwise the LLM tends to
    # re-pick it because the sentence's literal text matches.
    candidates: Dict[str, List[str]] = {}
    for sf in sf_roles:
        if preferred[sf] != sf:
            candidates[sf] = list(dict.fromkeys([preferred[sf], *redis_results[sf]]))
        else:
            candidates[sf] = list(dict.fromkeys([sf, *redis_results[sf]]))

    chosen = disambiguate_entities(sentence, candidates)

    out: List[Dict[str, Any]] = []
    for t in triples:
        rel = ontology.relation(t["rel"])
        if rel is None:
            continue
        sub = chosen.get(t["sub"], t["sub"])
        if rel.is_literal:
            obj = t["obj"]
        else:
            obj_sf = _strip_quotes(t["obj"])
            if not redis_results.get(obj_sf):
                # Entity-typed obj with no DBpedia evidence → emit as string literal.
                obj = f'"{obj_sf.replace("_", " ")}"'
            else:
                obj = chosen.get(obj_sf, obj_sf)
        out.append({"sub": sub, "rel": t["rel"], "obj": obj})
    return out


def extract(
    sentence: str,
    ontology: Ontology,
    examples: List[Dict[str, Any]],
    redis: Optional[RedisEntityLinking] = None,
    ground: bool = False,
    completeness: bool = False,
) -> List[Dict[str, Any]]:
    """Run one extraction pass on a sentence; returns a list of triples."""
    client = make_client()
    user_prompt = build_user_prompt(ontology, examples, sentence)
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = parse_json_response(raw)
    except json.JSONDecodeError:
        return []
    triples = parsed.get("triples", []) or []
    triples = filter_predicates(triples, ontology)

    if completeness and triples:
        missing = completeness_check(sentence, ontology, examples, triples)
        missing = filter_predicates(missing, ontology)
        seen = {(t["sub"], t["rel"], t["obj"]) for t in triples}
        for m in missing:
            key = (m.get("sub"), m.get("rel"), m.get("obj"))
            if None in key or key in seen:
                continue
            triples.append({"sub": m["sub"], "rel": m["rel"], "obj": m["obj"]})
            seen.add(key)

    if ground and redis is not None:
        top_n = int(os.environ.get("NEF_GROUND_CANDIDATES", "5"))
        triples = ground_triples(triples, ontology, redis, sentence, top_n=top_n)
    return triples


def _make_redis_from_env(*, verbose: bool = True) -> RedisEntityLinking:
    return RedisEntityLinking(
        host=os.environ["REDIS_HOST"],
        port=int(os.environ["REDIS_PORT"]),
        password=os.environ.get("REDIS_PASSWORD") or None,
        redirect_cap=int(os.environ.get("NEF_REDIRECT_CAP", "20")),
        verbose=verbose,
    )


def _parse_cli(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "NEF: default (canonical) = one sentence, FAISS predicate retrieval + joint disambiguation. "
            "Use --eval for Text2KGBench-style extraction from a single ontology JSON."
        )
    )
    p.add_argument(
        "--eval",
        action="store_true",
        help="Benchmark-style extraction: predicates from ontology JSON, entity-only disambiguation.",
    )
    p.add_argument(
        "-s",
        "--sentence",
        required=True,
        help="Single input sentence to process.",
    )
    p.add_argument(
        "--ground",
        action="store_true",
        help="Ground entities via Redis (canonical: strongly recommended; eval: same as run.py).",
    )
    p.add_argument(
        "--completeness",
        action="store_true",
        help="Optional second LLM pass for missed triples (canonical or eval).",
    )
    p.add_argument(
        "--ontology-json",
        type=str,
        default=None,
        help="With --eval: path to a Text2KGBench *_ontology.json file.",
    )
    p.add_argument(
        "--embeddings",
        type=str,
        default="embeddings.npy",
        help="Path to predicate embeddings (canonical mode).",
    )
    p.add_argument(
        "--predicates",
        type=str,
        default="predicates.csv",
        help="Path to predicates.csv aligned with embeddings (canonical mode).",
    )
    p.add_argument(
        "--owl",
        type=str,
        default="dbpedia-20250806.owl.rdf",
        help="DBpedia OWL/RDF for predicate domain/range metadata (canonical mode).",
    )
    p.add_argument(
        "--gemini-api-key",
        type=str,
        default=None,
        help="Gemini API key for query embeddings (or set GEMINI_API_KEY).",
    )
    p.add_argument(
        "--predicate-threshold",
        type=float,
        default=0.5,
        help="Cosine similarity threshold for keeping retrieved predicates (canonical).",
    )
    p.add_argument(
        "--top-k-predicates",
        type=int,
        default=10,
        help="Top-k predicates from FAISS (canonical).",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log pipeline stages (extraction, Redis, FAISS, joint disambiguation) to stderr.",
    )
    p.add_argument(
        "--trace-file",
        type=str,
        default=None,
        help="With --verbose: write stderr trace to this path (UTF-8).",
    )
    return p.parse_args(argv)


@contextlib.contextmanager
def _stderr_trace_ctx(args: argparse.Namespace):
    if not args.verbose:
        yield
        return
    trace_path: Optional[Path] = None
    if args.trace_file:
        trace_path = Path(args.trace_file)
    if trace_path is None:
        yield
        return
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as f:
        with contextlib.redirect_stderr(f):
            yield
    print(f"[trace] verbose log written to {trace_path}", file=sys.stderr)


def main_cli(argv: Optional[List[str]] = None) -> int:
    args = _parse_cli(argv)
    sentence = (args.sentence or "").strip()
    if not sentence:
        print("error: empty --sentence", file=sys.stderr)
        return 2

    with _stderr_trace_ctx(args):
        if args.eval:
            if not args.ontology_json:
                print("error: --eval requires --ontology-json", file=sys.stderr)
                return 2
            ontology = load_ontology(Path(args.ontology_json))
            redis: Optional[RedisEntityLinking] = None
            if args.ground:
                redis = _make_redis_from_env(verbose=args.verbose)
            if args.verbose:
                print(
                    f"[VERBOSE] eval mode ontology={ontology.id!r} ground={args.ground} "
                    f"completeness={args.completeness}",
                    file=sys.stderr,
                )
            triples = extract(
                sentence=sentence,
                ontology=ontology,
                examples=[],
                redis=redis,
                ground=args.ground,
                completeness=args.completeness,
            )
            if args.verbose:
                print(f"[VERBOSE] extract returned {len(triples)} triple(s)", file=sys.stderr)
            out_obj: Dict[str, Any] = {"input": sentence, "triples": triples}
            print(json.dumps(out_obj, ensure_ascii=False, indent=2))
            return 0

        from canonical import run_canonical_sentence
        from predicate_index import PredicateRetriever

        root = Path(__file__).resolve().parent
        emb = Path(args.embeddings)
        pred_csv = Path(args.predicates)
        owl = Path(args.owl)
        if not emb.is_absolute():
            emb = root / emb
        if not pred_csv.is_absolute():
            pred_csv = root / pred_csv
        if not owl.is_absolute():
            owl = root / owl

        redis_c: Optional[RedisEntityLinking] = None
        if args.ground:
            redis_c = _make_redis_from_env(verbose=args.verbose)

        try:
            retriever = PredicateRetriever(
                embeddings_path=emb,
                predicates_path=pred_csv,
                ontology_path=owl,
                api_key=args.gemini_api_key,
                verbose=args.verbose,
            )
        except Exception as e:
            print(f"error: failed to load predicate index: {e}", file=sys.stderr)
            return 2

        out = run_canonical_sentence(
            sentence=sentence,
            retriever=retriever,
            redis=redis_c,
            ground=args.ground,
            completeness=args.completeness,
            top_k_predicates=args.top_k_predicates,
            predicate_threshold=args.predicate_threshold,
            ground_candidates=int(os.environ.get("NEF_GROUND_CANDIDATES", "5")),
            verbose=args.verbose,
        )
        out_obj = {
            "input": sentence,
            "triples": out.get("triples", []),
            "retrieval_report": out.get("retrieval_report", []),
        }
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    sys.exit(main_cli())
