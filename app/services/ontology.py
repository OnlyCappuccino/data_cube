from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json

from app.domain import ConceptRef, UnresolvedAtom
from app.services.semantic_graph import normalize_token

try:
    import yaml
except Exception as exc:  # pragma: no cover - dependency/runtime issue.
    yaml = None  # type: ignore[assignment]
    _YAML_IMPORT_ERROR: Exception | None = exc
else:
    _YAML_IMPORT_ERROR = None


@dataclass
class OntologyConcept:
    name: str
    concept_type: str | None = None
    negative: bool = False
    aliases: list[str] = field(default_factory=list)
    allowed_relations: set[str] = field(default_factory=set)


@dataclass
class Ontology:
    concepts: dict[str, OntologyConcept]
    alias_to_name: dict[str, str]
    allowed_relations: set[str]
    weak_relations: set[str] = field(default_factory=set)
    future_geometric_relations: set[str] = field(default_factory=set)
    relation_rule_targets: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    constrained_relations: set[str] = field(default_factory=set)

    def resolve(self, term: str) -> ConceptRef | UnresolvedAtom:
        normalized = normalize_token(term)
        if not normalized:
            return UnresolvedAtom(term=term, reason="empty")
        concept_name = self.alias_to_name.get(normalized)
        if concept_name is None:
            return UnresolvedAtom(term=term, reason="not_in_ontology")
        concept = self.concepts[concept_name]
        return ConceptRef(
            name=concept.name,
            concept_type=concept.concept_type,
            negative=concept.negative,
            aliases=list(concept.aliases),
        )

    def list_concept_names(self) -> list[str]:
        return sorted(self.concepts.keys())

    def get(self, concept_name: str) -> OntologyConcept | None:
        return self.concepts.get(concept_name)

    def relation_allowed(self, source_concept: str, relation: str, target_concept: str) -> bool:
        source_norm = normalize_token(source_concept)
        target_norm = normalize_token(target_concept)
        relation_norm = normalize_token(relation)
        source = self.concepts.get(source_norm)
        target = self.concepts.get(target_norm)
        if source is None or target is None or not relation_norm:
            return False
        if relation_norm not in self.allowed_relations:
            return False
        if source.allowed_relations and relation_norm not in source.allowed_relations:
            return False
        if relation_norm in self.constrained_relations:
            rule_targets = self.relation_rule_targets.get((source_norm, relation_norm))
            if rule_targets is None:
                return False
            return target_norm in rule_targets
        return True


def load_ontology(path: str) -> Ontology:
    ontology_path = Path(path).resolve()
    if not ontology_path.exists():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
    text = ontology_path.read_text(encoding="utf-8-sig")
    if yaml is None:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "PyYAML is not installed and ontology file is not valid JSON."
            ) from (_YAML_IMPORT_ERROR or exc)
    else:
        raw = yaml.safe_load(text)  # type: ignore[union-attr]
    if not isinstance(raw, dict):
        raise ValueError("Ontology file must be a mapping object.")

    concepts_raw = raw.get("concepts")
    if not isinstance(concepts_raw, list):
        raise ValueError("Ontology must contain `concepts` as a list.")
    relation_raw = raw.get("relations")
    if relation_raw is None:
        weak_relations: set[str] = set()
        future_geometric_relations: set[str] = set()
    elif isinstance(relation_raw, list):
        weak_relations = {normalize_token(item) for item in relation_raw if normalize_token(item)}
        future_geometric_relations = set()
    elif isinstance(relation_raw, dict):
        weak_entries = relation_raw.get("weak_semantic") or relation_raw.get("current_weak")
        future_entries = relation_raw.get("future_geometric")
        if not isinstance(weak_entries, list):
            weak_entries = []
        if not isinstance(future_entries, list):
            future_entries = []
        weak_relations = {normalize_token(item) for item in weak_entries if normalize_token(item)}
        future_geometric_relations = {
            normalize_token(item)
            for item in future_entries
            if normalize_token(item)
        }
    else:
        raise ValueError("Ontology `relations` must be a list or mapping.")
    allowed_relations = set(weak_relations)

    relation_rules_raw = raw.get("relation_rules")
    relation_rule_targets: dict[tuple[str, str], set[str]] = {}
    constrained_relations: set[str] = set()
    if isinstance(relation_rules_raw, list):
        for item in relation_rules_raw:
            if not isinstance(item, dict):
                continue
            src = normalize_token(item.get("source"))
            rel = normalize_token(item.get("relation"))
            tgt = normalize_token(item.get("target"))
            if not src or not rel or not tgt:
                continue
            key = (src, rel)
            if key not in relation_rule_targets:
                relation_rule_targets[key] = set()
            relation_rule_targets[key].add(tgt)
            constrained_relations.add(rel)

    concepts: dict[str, OntologyConcept] = {}
    alias_to_name: dict[str, str] = {}
    for item in concepts_raw:
        if not isinstance(item, dict):
            continue
        name = normalize_token(item.get("name"))
        if not name:
            continue
        aliases_raw = item.get("aliases") or []
        aliases: list[str] = []
        if isinstance(aliases_raw, list):
            aliases = [normalize_token(alias) for alias in aliases_raw if normalize_token(alias)]
        allowed = item.get("allowed_relations") or []
        allowed_set = (
            {normalize_token(rel) for rel in allowed if normalize_token(rel)}
            if isinstance(allowed, list)
            else set()
        )
        concept = OntologyConcept(
            name=name,
            concept_type=str(item.get("type")) if item.get("type") is not None else None,
            negative=bool(item.get("negative", False)),
            aliases=aliases,
            allowed_relations=allowed_set,
        )
        concepts[name] = concept
        alias_to_name[name] = name
        for alias in aliases:
            alias_to_name.setdefault(alias, name)
    if not concepts:
        raise ValueError("Ontology has no valid concepts.")
    return Ontology(
        concepts=concepts,
        alias_to_name=alias_to_name,
        allowed_relations=allowed_relations,
        weak_relations=weak_relations,
        future_geometric_relations=future_geometric_relations,
        relation_rule_targets=relation_rule_targets,
        constrained_relations=constrained_relations,
    )
