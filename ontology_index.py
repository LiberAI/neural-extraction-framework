"""Predicate / concept index loaded from Text2KGBench ontology JSONs."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


LITERAL_RANGES = {"string", "number", "date"}


@dataclass(frozen=True)
class Concept:
    qid: str
    label: str


@dataclass(frozen=True)
class Relation:
    pid: str
    label: str
    domain: str
    range: str

    @property
    def is_literal(self) -> bool:
        return self.range in LITERAL_RANGES


@dataclass
class Ontology:
    id: str
    title: str
    concepts: List[Concept]
    relations: List[Relation]

    @property
    def relation_pids(self) -> List[str]:
        return [r.pid for r in self.relations]

    def relation(self, pid: str) -> Optional[Relation]:
        for r in self.relations:
            if r.pid == pid:
                return r
        return None


def load_ontology(path: Path) -> Ontology:
    data = json.loads(Path(path).read_text())
    return Ontology(
        id=data["id"],
        title=data["title"],
        concepts=[Concept(**c) for c in data["concepts"]],
        relations=[Relation(**r) for r in data["relations"]],
    )


def load_all_ontologies(ontologies_dir: Path) -> Dict[str, Ontology]:
    out: Dict[str, Ontology] = {}
    for f in sorted(Path(ontologies_dir).glob("*_ontology.json")):
        ont = load_ontology(f)
        out[ont.id] = ont
    return out
