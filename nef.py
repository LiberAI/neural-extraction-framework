"""Neural Extraction Framework — agentic RDF extraction pipeline.

Per sentence:
  1. Build a constrained prompt: ontology predicates + 6-shot examples.
  2. LLM emits candidate triples in JSON.
  3. Filter triples whose `rel` is not in the ontology.
  4. Optionally ground entity-typed sub/obj via Redis (top-N candidates) +
     a second LLM call that disambiguates each surface form against the
     original sentence.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

from llm import get_model, get_temperature, make_client
from ontology_index import Ontology
from redis_index import RedisEntityLinking


SYSTEM_PROMPT = (
    "You are an information extraction system that extracts RDF-style triples from natural language.\n"
    "You MUST use ONLY predicates from the provided ontology. Each triple has:\n"
    "  - sub: subject entity, an underscore-joined surface form (e.g. \"AWH_Engineering_College\")\n"
    "  - rel: predicate id, MUST be one of the listed ontology predicates\n"
    "  - obj: either an entity surface form (underscore-joined) or a literal in double quotes\n"
    "Return ONLY a JSON object of the form {\"triples\": [{\"sub\": \"...\", \"rel\": \"...\", \"obj\": \"...\"}]}.\n"
    "No prose, no markdown — JSON only."
)


def _reasoning_kwargs() -> Dict[str, Any]:
    """Build kwargs for chat.completions.create from NEF_REASONING_EFFORT."""
    effort = os.environ.get("NEF_REASONING_EFFORT", "").strip()
    if not effort:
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


def ground_triples(
    triples: List[Dict[str, Any]],
    ontology: Ontology,
    redis: RedisEntityLinking,
    sentence: str,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Ground entity-typed sub/obj via Redis candidates + LLM disambiguation.

    The LLM's original surface form is always included as a candidate, so the
    LLM can vote against a wrong Redis hit. Triples whose entities have no
    candidates at all keep the LLM's original output (lenient default).
    """
    if not redis.available:
        return triples

    surfaces: set[str] = set()
    for t in triples:
        rel = ontology.relation(t["rel"])
        if rel is None:
            continue
        surfaces.add(t["sub"])
        if not rel.is_literal:
            surfaces.add(_strip_quotes(t["obj"]))

    candidates: Dict[str, List[str]] = {}
    for sf in surfaces:
        # Always include the LLM's surface form first; dedupe while preserving order.
        cands = list(dict.fromkeys([sf, *_redis_candidates(sf, redis, top_n)]))
        candidates[sf] = cands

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
            obj = chosen.get(obj_sf, obj_sf)
        out.append({"sub": sub, "rel": t["rel"], "obj": obj})
    return out


def extract(
    sentence: str,
    ontology: Ontology,
    examples: List[Dict[str, Any]],
    redis: Optional[RedisEntityLinking] = None,
    ground: bool = False,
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
    if ground and redis is not None:
        top_n = int(os.environ.get("NEF_GROUND_CANDIDATES", "5"))
        triples = ground_triples(triples, ontology, redis, sentence, top_n=top_n)
    return triples
