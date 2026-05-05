"""Canonical-mode pipeline: NL predicates, FAISS retrieval, joint predicate+entity disambiguation."""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from llm import get_model, get_temperature, make_client
from predicate_index import PredicateRetriever
from redis_index import RedisEntityLinking

from nef import (
    _reasoning_kwargs,
    parse_json_response,
    reformulate_failed_surfaces,
)


def _vprint(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, flush=True, file=sys.stderr)

_YEAR = re.compile(r"^\d{4}$")


def _year_uri(y: str) -> str:
    return f"http://dbpedia.org/resource/{y}"


def _json_array_from_model(text: str) -> Any:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.IGNORECASE | re.MULTILINE).strip()
    m = re.search(r"\[.*\]", t, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON array found in model output.")
    return json.loads(m.group(0))


def _lc_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _valid_predicate(p: str) -> bool:
    w = re.sub(r"\s+", " ", (p or "").strip()).split()
    return 1 <= len(w) <= 4


def _is_likely_literal(text: str) -> bool:
    if not text:
        return False
    t = text.strip().lower()
    text_no_spaces = t.replace(" ", "")
    text_no_commas = text_no_spaces.replace(",", "")
    if text_no_commas.replace(".", "", 1).isdigit():
        return True
    date_patterns = [
        r"^\d{4}-\d{2}-\d{2}$",
        r"^\d{4}/\d{2}/\d{2}$",
        r"^\d{4}\.\d{2}\.\d{2}$",
        r"^\d{2}-\d{2}-\d{4}$",
        r"^\d{2}/\d{2}/\d{4}$",
    ]
    for pat in date_patterns:
        if re.match(pat, t):
            return True
    month_names = [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    ]
    for month in month_names:
        if t.startswith(month) and re.search(r"\b\d{4}\b", t):
            return True
    if re.match(r"^\d{4}\s*[-/\.]\s*\d{1,2}\s*[-/\.]\s*\d{1,2}$", t):
        return True
    if re.match(r"^\d{4}$", t):
        return True
    return False


CANONICAL_SYSTEM_PROMPT = (
    "You are an information extraction system that extracts RDF-style triples from natural language.\n"
    "Predicates MUST be natural-language phrases of 1–4 words (e.g. \"founded in\", \"is the capital of\"). "
    "Do NOT use ontology IDs or URIs as predicates.\n"
    "Each triple has subject, predicate, and object as they appear in the text (preserve capitalization).\n"
    "Optionally include object_type: entity | literal | number | date.\n"
    "Return ONLY a JSON array (no prose, no markdown).\n"
    "Schema: [{\"subject\":\"...\", \"predicate\":\"...\", \"object\":\"...\", "
    "\"object_type\":\"entity|literal|number|date\", \"confidence\": 0.0}, ...]\n"
    "Include only triples with confidence >= 0.5. At most 5 triples."
)


def extract_canonical(
    sentence: str,
    max_triples: int = 5,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """LLM extraction with free-form 1–4 word predicates."""
    _vprint(verbose, "[VERBOSE] Step extract: calling chat LLM for NL triples")
    prompt = f"""Text:
{sentence}

Return ONLY a JSON array of triples."""
    client = make_client()
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    if verbose:
        preview = (raw[:500] + "…") if len(raw) > 500 else raw
        _vprint(verbose, f"[VERBOSE] Step extract: raw response ({len(raw)} chars) preview:\n{preview}")
    try:
        items = _json_array_from_model(raw)
    except (json.JSONDecodeError, ValueError) as e:
        _vprint(verbose, f"[VERBOSE] Step extract: parse failed: {e}")
        return []
    if not isinstance(items, list):
        return []

    out: List[Dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        s_raw = (it.get("subject") or "").strip()
        p_raw = (it.get("predicate") or "").strip()
        o_raw = (it.get("object") or "").strip()
        obj_type = (it.get("object_type") or "").strip().lower()
        try:
            conf = float(it.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 0.0
        if not s_raw or not p_raw or not o_raw or conf < 0.5:
            continue
        if not _valid_predicate(_lc_space(p_raw)):
            continue
        s_n = _lc_space(s_raw)
        p_n = _lc_space(p_raw)
        o_n = _lc_space(o_raw)
        is_literal = obj_type in ("literal", "number", "date") or (
            not obj_type and _is_likely_literal(o_raw)
        )
        if _YEAR.fullmatch(o_raw.strip()):
            is_literal = False
        if (s_n, p_n, o_n) in seen:
            continue
        seen.add((s_n, p_n, o_n))
        out.append(
            {
                "subject": s_n,
                "predicate": p_n,
                "object": o_n,
                "_subject_raw": s_raw,
                "_predicate_raw": p_raw,
                "_object_raw": o_raw,
                "_is_literal": bool(is_literal),
                "_object_type": obj_type,
                "confidence": conf,
            }
        )
        if len(out) >= max_triples:
            break
    _vprint(verbose, f"[VERBOSE] Step extract: kept {len(out)} triple(s) after validation")
    return out


CANONICAL_COMPLETENESS_SYSTEM = (
    "You are a completeness checker for triple extraction.\n"
    "Given the sentence and triples already extracted (natural-language predicates, 1–4 words each), "
    "list ADDITIONAL triples clearly stated in the sentence but missing from the list.\n"
    "Use the same JSON object shape as extraction: sub as underscore_joined entity hint or words from text, "
    "predicate as 1–4 words, obj as entity or quoted literal.\n"
    "Actually output schema matching extraction array items: "
    "{\"subject\", \"predicate\", \"object\", optional \"object_type\", \"confidence\"}.\n"
    "Be conservative. Return ONLY JSON: {\"missing_triples\": [ ... ]}. No markdown."
)


def canonical_completeness_check(
    sentence: str,
    extracted: List[Dict[str, Any]],
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Second pass: find missing triples in canonical (NL predicate) form."""
    # Rehydrate a readable triple list for the prompt
    snap = []
    for t in extracted:
        snap.append(
            {
                "subject": t.get("_subject_raw", t.get("subject")),
                "predicate": t.get("_predicate_raw", t.get("predicate")),
                "object": t.get("_object_raw", t.get("object")),
            }
        )
    user = (
        f"Sentence: {sentence}\n\n"
        f"Already extracted: {json.dumps(snap, ensure_ascii=False)}\n\n"
        'Return ONLY JSON: {"missing_triples": [...]}'
    )
    _vprint(verbose, "[VERBOSE] Step completeness: calling LLM for missing triples")
    client = make_client()
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": CANONICAL_COMPLETENESS_SYSTEM},
            {"role": "user", "content": user},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = parse_json_response(raw)
    except json.JSONDecodeError:
        return []
    missing = parsed.get("missing_triples", []) or []
    if not isinstance(missing, list):
        return []
    # Normalize through same validation as extract_canonical
    merged: List[Dict[str, Any]] = []
    for it in missing:
        if not isinstance(it, dict):
            continue
        s_raw = (it.get("subject") or "").strip()
        p_raw = (it.get("predicate") or "").strip()
        o_raw = (it.get("object") or "").strip()
        obj_type = (it.get("object_type") or "").strip().lower()
        try:
            conf = float(it.get("confidence", 0.8))
        except (TypeError, ValueError):
            conf = 0.0
        if not s_raw or not p_raw or not o_raw or conf < 0.5:
            continue
        if not _valid_predicate(_lc_space(p_raw)):
            continue
        is_literal = obj_type in ("literal", "number", "date") or (
            not obj_type and _is_likely_literal(o_raw)
        )
        merged.append(
            {
                "subject": _lc_space(s_raw),
                "predicate": _lc_space(p_raw),
                "object": _lc_space(o_raw),
                "_subject_raw": s_raw,
                "_predicate_raw": p_raw,
                "_object_raw": o_raw,
                "_is_literal": bool(is_literal),
                "_object_type": obj_type,
                "confidence": conf,
            }
        )
    _vprint(verbose, f"[VERBOSE] Step completeness: added {len(merged)} candidate triple(s)")
    return merged


def _surface_for_redis(raw: str, underscore_form: bool = False) -> str:
    """Redis keys use surface strings; benchmarks use underscores."""
    s = (raw or "").strip()
    if underscore_form:
        return s.replace("_", " ")
    return s


def _surface_for_redis_lookup(surface: str) -> str:
    """Normalize surfaces for Redis lookup (underscores → spaces, matches reformulation probes)."""
    return (surface or "").strip().replace("_", " ")


def _redis_candidates_chain(
    surface_key: str,
    preferred_map: Dict[str, str],
    redis_results: Dict[str, List[str]],
    redis: RedisEntityLinking,
    top_n: int,
) -> List[Tuple[str, float]]:
    """Lookup Redis scores; fall back to URIs gathered during reformulation if lookups disagree."""
    pref = preferred_map.get(surface_key, surface_key)
    for probe in (_surface_for_redis_lookup(surface_key), _surface_for_redis_lookup(pref)):
        pairs = _redis_pairs(probe, redis, top_n)
        if pairs:
            return pairs
    uris = redis_results.get(surface_key) or []
    if uris:
        return [(u, 1.0) for u in uris[:top_n]]
    return []


def _redis_pairs(surface: str, redis: RedisEntityLinking, top_n: int) -> List[Tuple[str, float]]:
    if not redis.available or not surface.strip():
        return []
    raw = redis.lookup(surface, top_k=top_n)
    fixed: List[Tuple[str, float]] = []
    for uri, score in raw:
        u = str(uri)
        if not (u.startswith("http://") or u.startswith("https://")):
            u = f"http://dbpedia.org/resource/{u}"
        fixed.append((u, float(score)))
    return fixed


def _canonical_prepare_entities(
    sentence: str,
    triples: List[Dict[str, Any]],
    redis: RedisEntityLinking,
    top_n: int,
    verbose: bool = False,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Populate Redis candidate URIs + reformulation; sets _sub_cands, _obj_cands on each triple."""
    if not redis.available:
        return [], False

    _vprint(verbose, "[VERBOSE] Step entities: collecting unique surfaces for Redis")
    sf_roles: Dict[str, List[str]] = {}
    for t in triples:
        sub_k = t["_subject_raw"]
        sf_roles.setdefault(sub_k, []).append(f"sub ({t.get('predicate', '')})")
        if not t.get("_is_literal"):
            obj_k = t["_object_raw"]
            sf_roles.setdefault(obj_k, []).append(f"obj ({t.get('predicate', '')})")

    redis_results: Dict[str, List[str]] = {
        sf: [u for u, _ in _redis_pairs(_surface_for_redis_lookup(sf), redis, top_n)]
        for sf in sf_roles
    }

    failed = {sf: roles for sf, roles in sf_roles.items() if not redis_results[sf]}
    corrections = reformulate_failed_surfaces(sentence, failed)

    if verbose:
        _vprint(verbose, f"[VERBOSE] Step entities: {len(sf_roles)} unique surface(s)")
        if failed:
            _vprint(verbose, f"[VERBOSE] Step entities: Redis miss on {len(failed)} surface(s): {list(failed.keys())!r}")
    preferred: Dict[str, str] = {sf: sf for sf in sf_roles}
    for orig, new_sf in corrections.items():
        if new_sf == orig:
            continue
        new_hits = [u for u, _ in _redis_pairs(_surface_for_redis_lookup(new_sf), redis, top_n)]
        if new_hits:
            redis_results[orig] = new_hits
            preferred[orig] = new_sf
            _vprint(
                verbose,
                f"[VERBOSE] Step entities: reformulated {orig!r} → {new_sf!r} ({len(new_hits)} uri(s))",
            )

    triples_out: List[Dict[str, Any]] = []
    for t in triples:
        sub_raw = t["_subject_raw"]
        sub_cands = _redis_candidates_chain(sub_raw, preferred, redis_results, redis, top_n)

        if t.get("_is_literal"):
            obj_cands: List[Tuple[str, float]] = []
        elif _YEAR.fullmatch((t["_object_raw"] or "").strip()):
            y = (t["_object_raw"] or "").strip()
            obj_cands = [(_year_uri(y), 1.0)]
        else:
            obj_raw = t["_object_raw"]
            obj_cands = _redis_candidates_chain(obj_raw, preferred, redis_results, redis, top_n)

        triples_out.append(
            {
                **t,
                "_sub_cands": sub_cands,
                "_obj_cands": obj_cands,
            }
        )

    return triples_out, True


def _safe_idx(n: int, v: Any) -> Optional[int]:
    if n <= 0:
        return None
    try:
        i = int(v)
    except (TypeError, ValueError):
        i = 0
    return max(0, min(i, n - 1))


JOINT_DISAMBIG_SYSTEM = (
    "You align an extracted triple to DBpedia URIs. "
    "Pick one subject URI from the subject candidate list (by index), "
    "one predicate URI from the allowed predicate list (exact string), "
    "and one object URI from the object candidate list (by index). "
    "Return ONLY strict JSON: {\"subject_index\": 0, \"predicate\": \"URI\", \"object_index\": 0}."
)


def joint_disambiguate_triple(
    context: str,
    subject_candidates: List[Tuple[str, float]],
    predicate_candidates: List[Tuple[str, float]],
    object_candidates: List[Tuple[str, float]],
    predicate_metadata: Dict[str, Dict[str, str]],
    threshold: float = 0.5,
    verbose: bool = False,
) -> Tuple[str, Optional[str], str, Dict[str, Any]]:
    """Joint predicate + entity disambiguation (port of reference LLMDisambiguator.disambiguate_triple)."""
    above = [(u, s) for u, s in predicate_candidates if s is not None and float(s) >= threshold]
    total_k = len(predicate_candidates)
    sim_map = {u: (s, i) for i, (u, s) in enumerate(predicate_candidates)}
    _vprint(
        verbose,
        f"[VERBOSE] Step joint: threshold={threshold} predicate_cands={total_k} "
        f"above_threshold={len(above)} subj_cands={len(subject_candidates)} obj_cands={len(object_candidates)}",
    )

    if not above:
        s_uri = subject_candidates[0][0] if subject_candidates else ""
        o_uri = object_candidates[0][0] if object_candidates else ""
        _vprint(verbose, "[VERBOSE] Step joint: no predicate above threshold — fallback top-1 S/O")
        return (
            s_uri,
            None,
            o_uri,
            {"label": "no_predicate_above_threshold", "topk": total_k, "threshold": threshold},
        )

    allowed = [u for u, _ in above]
    pred_lines: List[str] = []
    for uri in allowed:
        meta = predicate_metadata.get(uri, {})
        label = meta.get("label", uri.split("/")[-1] if "/" in uri else uri)
        domain = meta.get("domain", "")
        range_type = meta.get("range", "")
        parts = [f"label: {label}"]
        if domain:
            parts.append(f"domain: {domain}")
        if range_type:
            parts.append(f"range: {range_type}")
        desc = f" ({', '.join(parts)})"
        pred_lines.append(f'- "{uri}"{desc}')
    pred_list_text = "\n".join(pred_lines)

    def _fmt_indexed(lst: List[Tuple[str, float]]) -> str:
        if not lst:
            return "(empty)"
        return "\n".join(f'{i}. "{u}" (sim={s:.3f})' for i, (u, s) in enumerate(lst))

    subj_list_text = _fmt_indexed(subject_candidates)
    obj_list_text = _fmt_indexed(object_candidates)

    user = f"""Pick the best RDF triple using ONLY these options.

Allowed predicate URIs (with semantic information):
{pred_list_text}

Subject candidates (choose by INDEX):
{subj_list_text}

Object candidates (choose by INDEX):
{obj_list_text}

Context (helps decide, but does NOT add new options):
{context}

Return ONLY strict JSON on one line (no prose):
{{"subject_index": 0, "predicate": "URI", "object_index": 0}}
Rules:
- "predicate" MUST be exactly one URI from Allowed predicate URIs.
- "subject_index" MUST be an integer index from Subject candidates.
- "object_index" MUST be an integer index from Object candidates.
- Consider domain and range when selecting the predicate.
"""

    client = make_client()
    resp = client.chat.completions.create(
        model=get_model(),
        temperature=get_temperature(),
        messages=[
            {"role": "system", "content": JOINT_DISAMBIG_SYSTEM},
            {"role": "user", "content": user},
        ],
        **_reasoning_kwargs(),
    )
    raw = resp.choices[0].message.content or ""
    if verbose:
        pr = (raw[:400] + "…") if len(raw) > 400 else raw
        _vprint(verbose, f"[VERBOSE] Step joint: LLM reply ({len(raw)} chars): {pr!r}")
    try:
        data = parse_json_response(raw)
    except json.JSONDecodeError:
        data = {}

    pred_uri = str(data.get("predicate", "")).strip()
    if pred_uri not in allowed:
        _vprint(verbose, f"[VERBOSE] Step joint: invalid predicate from LLM {pred_uri!r} → fallback {allowed[0]!r}")
        pred_uri = allowed[0]

    si = _safe_idx(len(subject_candidates), data.get("subject_index", 0))
    oi = _safe_idx(len(object_candidates), data.get("object_index", 0))

    s_uri = subject_candidates[si][0] if subject_candidates and si is not None else ""
    o_uri = object_candidates[oi][0] if object_candidates and oi is not None else ""

    subj_pool = {u for u, _ in subject_candidates}
    obj_pool = {u for u, _ in object_candidates}
    if s_uri in obj_pool and o_uri in subj_pool and s_uri not in subj_pool:
        s_uri, o_uri = o_uri, s_uri
    if subj_pool and obj_pool and s_uri == o_uri and len(obj_pool) > 1 and object_candidates:
        o_uri = object_candidates[0][0]

    chosen_sim, rank0 = sim_map.get(pred_uri, (None, None))
    meta = {
        "label": "candidate",
        "chosen_similarity": float(chosen_sim) if chosen_sim is not None else None,
        "rank_in_topk": (rank0 + 1) if rank0 is not None else None,
        "topk": total_k,
        "threshold": threshold,
    }
    _vprint(
        verbose,
        f"[VERBOSE] Step joint: chosen predicate={pred_uri} subject_idx={si} object_idx={oi} "
        f"rank={meta.get('rank_in_topk')}/{total_k} sim={meta.get('chosen_similarity')}",
    )
    return s_uri, pred_uri, o_uri, meta


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _is_year_like(text: str) -> bool:
    return bool(_YEAR.fullmatch((text or "").strip()))


def _rank_year_compat(meta: Dict[str, str]) -> bool:
    r = (meta.get("range") or "").lower()
    l = (meta.get("label") or "").lower()
    return any(
        k in r or k in l
        for k in ("year", "date", "time")
    )


def _lexical_overlap_score(phrase: str, label: str, uri: str) -> float:
    q_toks = set(_tokenize(phrase))
    cand_text = f"{label} {_split_uri_tokens(uri)}"
    c_toks = set(_tokenize(cand_text))
    if not q_toks or not c_toks:
        return 0.0
    inter = len(q_toks & c_toks)
    return inter / max(1, len(q_toks))


def _split_uri_tokens(uri: str) -> str:
    tail = uri.split("/")[-1]
    tail = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tail)
    tail = tail.replace("_", " ")
    return tail.lower()


def _award_like_literal_context(phrase_l: str, *, year_like_object: bool, is_literal_object: bool) -> bool:
    if not (year_like_object or is_literal_object):
        return False
    return any(k in phrase_l for k in ("award", "awarded", "prize", "nobel", "laureate", "medal"))


def _filter_and_rerank_predicates(
    phrase: str,
    candidates: List[Tuple[str, float]],
    predicate_metadata: Dict[str, Dict[str, str]],
    *,
    is_literal_object: bool,
    year_like_object: bool,
    top_n: int,
    verbose: bool = False,
) -> List[Tuple[str, float]]:
    if not candidates:
        return []

    scored: List[Tuple[str, float]] = []
    phrase_l = (phrase or "").lower()

    for uri, sim in candidates:
        meta = predicate_metadata.get(uri, {})
        label = (meta.get("label") or _split_uri_tokens(uri)).lower()
        rng = (meta.get("range") or "").lower()
        score = float(sim)

        # lexical bonus
        score += 0.08 * _lexical_overlap_score(phrase_l, label, uri)

        # type/range compatibility gates
        if is_literal_object:
            if any(k in rng for k in ("person", "place", "location", "organisation", "company", "city")):
                score -= 0.08
            if _rank_year_compat(meta):
                score += 0.08
        else:
            if any(k in rng for k in ("date", "year", "time", "number", "float", "int", "decimal")):
                score -= 0.06

        # low-information relation demotion
        if any(k in label for k in ("linked to", "link", "related", "relation")):
            score -= 0.07

        # phrase-specific penalties for known noisy mismatches
        if "award" in phrase_l and "contract" in label:
            score -= 0.12
        if "move" in phrase_l and "linked" in label:
            score -= 0.10
        if year_like_object and "office" in label:
            score -= 0.12

        blob = f"{label} {_split_uri_tokens(uri)}"
        if _award_like_literal_context(phrase_l, year_like_object=year_like_object, is_literal_object=is_literal_object):
            if any(k in blob for k in ("award", "nobel", "laureate", "prize")):
                score += 0.06
            if "publication" in label and "publication" not in phrase_l:
                score -= 0.08
            if "discovered" in label and "discover" not in phrase_l:
                score -= 0.06
            if "eruption" in label and "volcan" not in phrase_l:
                score -= 0.06

        scored.append((uri, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    # hard-ish prune for literal/date facts to keep noisy tails out
    if is_literal_object:
        pruned = [(u, s) for (u, s) in scored if s >= (scored[0][1] - 0.22)]
    else:
        pruned = scored
    if not pruned:
        pruned = scored

    out = pruned[: max(1, top_n)]
    top_uri, top_sim = candidates[0]
    if top_uri not in {u for u, _ in out}:
        rest = list(out)
        if len(rest) >= top_n:
            rest = rest[:-1]
        out = [(top_uri, top_sim)] + rest
    out = out[: max(1, top_n)]

    if verbose:
        _vprint(verbose, f"[VERBOSE]   rerank: before={len(candidates)} after={len(out)}")
        for i, (u, s) in enumerate(out[:6], start=1):
            _vprint(verbose, f"[VERBOSE]     rerank#{i}: {s:.4f} {u}")
    return out


def run_canonical_sentence(
    sentence: str,
    retriever: PredicateRetriever,
    redis: Optional[RedisEntityLinking],
    ground: bool = True,
    completeness: bool = False,
    top_k_predicates: int = 10,
    predicate_threshold: float = 0.5,
    ground_candidates: int = 5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Full canonical pipeline for one sentence.
    Returns list of dicts: subject_uri, predicate_uri, object (uri or literal string), meta.
    """
    _vprint(verbose, f"[VERBOSE] Canonical pipeline: sentence={sentence!r} ground={ground} completeness={completeness}")
    triples = extract_canonical(sentence, verbose=verbose)
    if completeness and triples:
        extra = canonical_completeness_check(sentence, triples, verbose=verbose)
        seen = {(x["subject"], x["predicate"], x["object"]) for x in triples}
        for e in extra:
            k = (e["subject"], e["predicate"], e["object"])
            if k not in seen:
                triples.append(e)
                seen.add(k)

    results: List[Dict[str, Any]] = []
    retrieval_report: List[Dict[str, Any]] = []
    if not triples:
        _vprint(verbose, "[VERBOSE] No triples after extract/completeness; done")
        return {"triples": results, "retrieval_report": retrieval_report}

    if not ground or redis is None or not redis.available:
        _vprint(
            verbose,
            "[VERBOSE] Ungrounded exit: ground=False or Redis unavailable — returning surface forms only",
        )
        results = [
            {
                "subject": t["_subject_raw"],
                "predicate": t["_predicate_raw"],
                "object": t["_object_raw"],
                "meta": {"label": "ungrounded"},
            }
            for t in triples
        ]
        return {"triples": results, "retrieval_report": retrieval_report}

    if ground and redis is not None:
        triples, ok = _canonical_prepare_entities(
            sentence, triples, redis, ground_candidates, verbose=verbose
        )
        if not ok:
            ground = False

    for idx, t in enumerate(triples, start=1):
        p_phrase = t["_predicate_raw"]
        sub_cands = list(t.get("_sub_cands") or [])
        obj_cands = list(t.get("_obj_cands") or [])
        is_literal = bool(t.get("_is_literal"))
        _vprint(
            verbose,
            f"[VERBOSE] Triple {idx}/{len(triples)}: {t.get('_subject_raw')!r} — {p_phrase!r} — {t.get('_object_raw')!r} "
            f"(literal={is_literal}) sub_cands={len(sub_cands)} obj_cands={len(obj_cands)}",
        )

        if is_literal:
            obj_for_joint: List[Tuple[str, float]] = [(t["_object_raw"], 1.0)]
        else:
            obj_for_joint = obj_cands

        if ground and redis is not None:
            if not sub_cands:
                _vprint(verbose, "[VERBOSE]   skip: no subject Redis candidates")
                continue
            if not is_literal and not obj_for_joint:
                _vprint(verbose, "[VERBOSE]   skip: no object Redis candidates")
                continue

        obj_text = t.get("_object_raw", "")
        year_like_object = _is_year_like(obj_text)
        obj_kind = "date" if year_like_object else ("literal" if is_literal else "entity")
        pred_cands = retriever.retrieve_predicates(
            p_phrase,
            top_k=top_k_predicates,
            context={
                "subject_text": t.get("_subject_raw", ""),
                "object_text": obj_text,
                "object_type": obj_kind,
                "year_like": year_like_object,
            },
        )
        pred_meta_rows = retriever.metadata_rows(pred_cands)
        pred_cands_ranked = _filter_and_rerank_predicates(
            p_phrase,
            pred_cands,
            pred_meta_rows,
            is_literal_object=(is_literal or year_like_object),
            year_like_object=year_like_object,
            top_n=min(5, top_k_predicates),
            verbose=verbose,
        )

        if not pred_cands_ranked:
            if ground and redis is not None and sub_cands:
                _vprint(verbose, "[VERBOSE]   no FAISS predicate candidates — partial result")
                lit_val = t["_object_raw"] if is_literal else (obj_for_joint[0][0] if obj_for_joint else "")
                results.append(
                    {
                        "subject": sub_cands[0][0],
                        "predicate": None,
                        "object": lit_val,
                        "meta": {"label": "no_predicate_candidates"},
                    }
                )
            continue

        s_u, p_u, o_u, meta = joint_disambiguate_triple(
            sentence,
            sub_cands,
            pred_cands_ranked,
            obj_for_joint,
            retriever.metadata_rows(pred_cands_ranked),
            threshold=predicate_threshold,
            verbose=verbose,
        )
        retrieval_report.append(
            {
                "input_predicate_phrase": p_phrase,
                "subject_text": t.get("_subject_raw", ""),
                "object_text": obj_text,
            }
        )
        if meta is None:
            meta = {}
        if is_literal:
            o_u = t["_object_raw"]
        results.append({"subject": s_u, "predicate": p_u, "object": o_u, "meta": meta})

    _vprint(verbose, f"[VERBOSE] Canonical pipeline: {len(results)} grounded triple(s) emitted")
    return {"triples": results, "retrieval_report": retrieval_report}
