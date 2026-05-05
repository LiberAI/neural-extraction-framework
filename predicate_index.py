"""FAISS cosine retrieval over precomputed DBpedia predicate embeddings + OWL metadata."""

from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rdflib import Graph

try:
    from google import genai
    from google.genai import types
except ImportError as e:
    raise ImportError("google-genai is required for predicate embeddings") from e


def load_predicates_csv(path: str | Path) -> List[str]:
    """Load predicate URIs from CSV with header row `predicate`; rows align with embeddings.npy."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, [])
        if not header:
            return []
        if header[0].strip().lower() == "predicate":
            return [row[0].strip() for row in r if row and row[0].strip()]
        # No header — first column of first line is a URI
        first = header[0].strip()
        out = [first] if first else []
        out.extend(row[0].strip() for row in r if row and row[0].strip())
        return out


def _localname(uri: str) -> str:
    u = str(uri)
    if "#" in u:
        return u.split("#")[-1]
    return u.rstrip("/").split("/")[-1]


def _split_camel(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r" \1", name)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def load_predicate_metadata_from_owl(owl_path: str | Path) -> Dict[str, Dict[str, str]]:
    """Map predicate URI -> label, domain, range (string values for prompts)."""
    owl_path = Path(owl_path)
    g = Graph()
    g.parse(owl_path)

    query = """
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX owl: <http://www.w3.org/2002/07/owl#>

    SELECT ?p ?domain ?range WHERE {
      { ?p a rdf:Property }
      UNION { ?p a owl:ObjectProperty }
      UNION { ?p a owl:DatatypeProperty }
      OPTIONAL { ?p rdfs:domain ?domain }
      OPTIONAL { ?p rdfs:range ?range }
    }
    """

    domains: Dict[str, List[str]] = {}
    ranges: Dict[str, List[str]] = {}
    labels: Dict[str, List[str]] = {}

    qres = g.query(query)
    for row in qres:
        p = str(row.p)
        if row.domain is not None:
            domains.setdefault(p, []).append(str(row.domain))
        if row.range is not None:
            ranges.setdefault(p, []).append(str(row.range))

    # English rdfs:label
    lq = """
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?p ?label WHERE {
      ?p rdfs:label ?label .
      FILTER(LANG(?label) = "en" || LANG(?label) = "")
    }
    """
    for row in g.query(lq):
        p = str(row.p)
        lab = str(row.label)
        if lab:
            labels.setdefault(p, []).append(lab)

    out: Dict[str, Dict[str, str]] = {}
    all_ps = set(domains) | set(ranges) | set(labels)
    for p in all_ps:
        lab_list = labels.get(p, [])
        label = lab_list[0] if lab_list else _localname(p)

        def _fmt_uris(uris: List[str]) -> str:
            parts = [_localname(u) for u in uris]
            return ", ".join(sorted(set(parts)))

        out[p] = {
            "label": label,
            "domain": _fmt_uris(domains.get(p, [])),
            "range": _fmt_uris(ranges.get(p, [])),
        }
    return out


def build_faiss_ip_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """L2-normalize rows and build IndexFlatIP for cosine similarity."""
    e = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    e_norm = (e / norms).astype(np.float32)
    dim = e_norm.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(e_norm)
    return index


class PredicateRetriever:
    """
    Row i of embeddings.npy aligns with row i of predicates.csv (after header).
    Query embeddings use gemini-embedding-001 with output_dimensionality matching index D.
    """

    def __init__(
        self,
        embeddings_path: str | Path,
        predicates_path: str | Path,
        ontology_path: str | Path,
        api_key: Optional[str] = None,
        embed_model: str = "gemini-embedding-001",
        verbose: bool = False,
    ):
        emb_path = Path(embeddings_path)
        pred_path = Path(predicates_path)
        ont_path = Path(ontology_path)

        self.embed_model = embed_model
        self._verbose = verbose
        self._dim: int = 0

        E = np.load(emb_path)
        if E.dtype != np.float32:
            E = E.astype(np.float32)
        self._predicates = load_predicates_csv(pred_path)
        if E.shape[0] != len(self._predicates):
            raise ValueError(
                f"Row count mismatch: embeddings {E.shape[0]} vs predicates.csv {len(self._predicates)}"
            )
        self._index = build_faiss_ip_index(E)
        self._dim = int(E.shape[1])
        if self._verbose:
            print(
                f"[VERBOSE] PredicateRetriever: embeddings {emb_path} shape={tuple(E.shape)}, "
                f"predicates={len(self._predicates)}, dim={self._dim}",
                flush=True,
                file=sys.stderr,
            )

        key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is required for predicate query embeddings")
        self._client = genai.Client(api_key=key)

        if not ont_path.exists():
            raise FileNotFoundError(f"Ontology file not found: {ont_path}")
        self._metadata = load_predicate_metadata_from_owl(ont_path)
        if self._verbose:
            print(
                f"[VERBOSE] Loaded OWL metadata for {len(self._metadata)} uris from {ont_path}",
                flush=True,
                file=sys.stderr,
            )

    @property
    def predicates(self) -> List[str]:
        return self._predicates

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def _embed_query(self, text: str) -> np.ndarray:
        cfg = types.EmbedContentConfig(output_dimensionality=self._dim)
        resp = self._client.models.embed_content(
            model=self.embed_model,
            contents=text,
            config=cfg,
        )
        vals = None
        embs = getattr(resp, "embeddings", None)
        if embs and len(embs) > 0:
            vals = getattr(embs[0], "values", None)
        if vals is None:
            emb = getattr(resp, "embedding", None)
            if emb is not None:
                vals = getattr(emb, "values", None)
        if vals is None:
            raise RuntimeError(f"Unexpected embed response: {resp!r}")
        vec = np.asarray(vals, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec)) or 1e-12
        return (vec / n).astype(np.float32)

    def _format_query_text(self, query: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Build a query string closer to index entry style:
        "predicate: ... . label: ... . comment: ..."
        while injecting lightweight runtime hints.
        """
        q = (query or "").strip()
        q_clean = _split_camel(q)
        parts = [f"predicate: {q_clean}"]
        parts.append(f"label: {q_clean}")
        if context:
            subj = (context.get("subject_text") or "").strip()
            obj = (context.get("object_text") or "").strip()
            obj_type = (context.get("object_type") or "").strip().lower()
            if subj:
                parts.append(f"subject hint: {subj}")
            if obj:
                parts.append(f"object hint: {obj}")
            if obj_type:
                parts.append(f"object type: {obj_type}")
            if context.get("year_like"):
                parts.append("comment: relation likely associated with year or date")
        return ". ".join(parts)

    def retrieve_predicates(
        self,
        query: str,
        top_k: int = 10,
        context: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float]]:
        """Return top-k (predicate_uri, cosine_similarity) via inner product on L2-normalized vectors."""
        q_text = self._format_query_text(query, context=context)
        if self._verbose:
            print(
                f"[VERBOSE] FAISS retrieve query={query!r} top_k={top_k}",
                flush=True,
                file=sys.stderr,
            )
            print(
                f"  [VERBOSE] query_template={q_text!r}",
                flush=True,
                file=sys.stderr,
            )
        q = self._embed_query(q_text)
        if q.shape[0] != self._dim:
            raise ValueError(f"Query dim {q.shape[0]} != index dim {self._dim}")
        scores, idx = self._index.search(q.reshape(1, -1), min(top_k, len(self._predicates)))
        out: List[Tuple[str, float]] = []
        for j in range(scores.shape[1]):
            i = int(idx[0, j])
            if i < 0:
                continue
            out.append((self._predicates[i], float(scores[0, j])))
        if self._verbose:
            for rank, (u, s) in enumerate(out[:8], start=1):
                print(f"  [VERBOSE]   {rank}. sim={s:.4f} {u}", flush=True, file=sys.stderr)
            if len(out) > 8:
                print(f"  [VERBOSE]   ... +{len(out) - 8} more", flush=True, file=sys.stderr)
        return out

    def metadata_for(self, uri: str) -> Dict[str, str]:
        return self._metadata.get(
            uri,
            {"label": _localname(uri), "domain": "", "range": ""},
        )

    def metadata_rows(self, candidates: List[Tuple[str, float]]) -> Dict[str, Dict[str, str]]:
        """Build predicate_metadata dict for joint disambiguation (uri -> label, domain, range)."""
        return {u: self.metadata_for(u) for u, _ in candidates}
