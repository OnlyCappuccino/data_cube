from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import re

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
    fusion_policy: str = "atomic_visual"


@dataclass
class DerivedDependency:
    kind: str  # concept | meta | relation
    weight: float
    concept: str | None = None
    field: str | None = None
    source: str | None = None
    relation: str | None = None
    target: str | None = None
    threshold: float | None = None


@dataclass
class DerivedConceptRule:
    concept: str
    supports: list[DerivedDependency] = field(default_factory=list)
    inhibitors: list[DerivedDependency] = field(default_factory=list)
    present_threshold: float = 0.7
    uncertain_threshold: float = 0.45
    source: str = "derived_rule"


@dataclass
class MetadataCondition:
    field: str
    equals: Any | None = None
    truthy: bool | None = None
    contains_any: list[str] = field(default_factory=list)
    regex: str | None = None


@dataclass
class MetadataSignalRule:
    concept: str
    value: float = 1.0
    all_of: list[MetadataCondition] = field(default_factory=list)
    any_of: list[MetadataCondition] = field(default_factory=list)
    absent_value: float | None = None


@dataclass
class QueryConceptMatches:
    required: set[str] = field(default_factory=set)
    excluded: set[str] = field(default_factory=set)


@dataclass
class Ontology:
    concepts: dict[str, OntologyConcept]
    alias_to_name: dict[str, str]
    allowed_relations: set[str]
    weak_relations: set[str] = field(default_factory=set)
    future_geometric_relations: set[str] = field(default_factory=set)
    relation_rule_targets: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    constrained_relations: set[str] = field(default_factory=set)
    derived_rules: list[DerivedConceptRule] = field(default_factory=list)
    metadata_signal_rules: list[MetadataSignalRule] = field(default_factory=list)
    probe_label_columns: dict[str, str] = field(default_factory=dict)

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
        return self.concepts.get(normalize_token(concept_name))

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

    def match_query_text(self, text: str) -> QueryConceptMatches:
        """Generic ontology alias matching for query text.

        This is deliberately concept-agnostic: concrete task phrases live in ontology aliases.
        A concept is marked excluded only when its alias appears near a negative cue.
        """
        raw = text or ""
        raw_lower = raw.lower()
        negative_cues = (
            "\u6392\u9664",
            "\u4e0d\u8981",
            "\u4e0d\u5305\u542b",
            "\u53bb\u9664",
            "\u5254\u9664",
            "\u907f\u514d",
            "\u8fc7\u6ee4",
            "\u5ffd\u7565",
            "\u6ca1\u6709",
            "exclude",
            "without",
            "not ",
            "no ",
        )
        required: set[str] = set()
        excluded: set[str] = set()
        alias_items: list[tuple[str, str]] = []
        for concept in self.concepts.values():
            alias_items.append((concept.name, concept.name))
            for alias in concept.aliases:
                alias_items.append((alias, concept.name))
        # Longer aliases first so compound task concepts win over component words.
        alias_items.sort(key=lambda item: len(item[0]), reverse=True)
        consumed_spans: list[tuple[int, int]] = []

        def _overlaps_existing(start: int, end: int) -> bool:
            return any(start < prev_end and end > prev_start for prev_start, prev_end in consumed_spans)

        for alias, concept_name in alias_items:
            alias_text = str(alias or "").strip()
            if not alias_text:
                continue
            alias_norm = alias_text.lower()
            spans: list[tuple[int, int]] = []
            if re.search(r"[\u4e00-\u9fff]", alias_text):
                start = 0
                while True:
                    pos = raw_lower.find(alias_norm, start)
                    if pos < 0:
                        break
                    spans.append((pos, pos + len(alias_norm)))
                    start = pos + len(alias_norm)
            else:
                pattern = re.compile(r"(?<![a-z0-9_])" + re.escape(alias_norm) + r"(?![a-z0-9_])", re.I)
                spans = [(m.start(), m.end()) for m in pattern.finditer(raw_lower)]
            for pos, end in spans:
                if _overlaps_existing(pos, end):
                    continue
                consumed_spans.append((pos, end))
                left = raw_lower[max(0, pos - 16) : pos]
                if any(cue in left for cue in negative_cues):
                    excluded.add(concept_name)
                else:
                    required.add(concept_name)
        required -= excluded
        return QueryConceptMatches(required=required, excluded=excluded)


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _parse_dependency(item: Any, *, default_weight: float = 1.0) -> DerivedDependency | None:
    if isinstance(item, str):
        key = item.strip()
        weight = default_weight
    elif isinstance(item, dict):
        weight_raw = item.get("weight", default_weight)
        try:
            weight = float(weight_raw)
        except (TypeError, ValueError):
            return None
        if item.get("concept") is not None:
            concept = normalize_token(item.get("concept"))
            if not concept:
                return None
            threshold = _safe_float(item.get("threshold"))
            return DerivedDependency(kind="concept", concept=concept, weight=abs(weight), threshold=threshold)
        if item.get("field") is not None or item.get("meta") is not None:
            field_name = normalize_token(item.get("field") or item.get("meta"))
            if not field_name:
                return None
            threshold = _safe_float(item.get("threshold"))
            return DerivedDependency(kind="meta", field=field_name, weight=abs(weight), threshold=threshold)
        if item.get("relation") is not None:
            source = normalize_token(item.get("source") or item.get("source_concept"))
            relation = normalize_token(item.get("relation"))
            target = normalize_token(item.get("target") or item.get("target_concept"))
            if not source or not relation or not target:
                return None
            threshold = _safe_float(item.get("threshold"))
            return DerivedDependency(
                kind="relation",
                source=source,
                relation=relation,
                target=target,
                weight=abs(weight),
                threshold=threshold,
            )
        key = str(item.get("key") or "").strip()
    else:
        return None

    if not key:
        return None
    if key.lower().startswith("meta:"):
        field_name = normalize_token(key[5:])
        if not field_name:
            return None
        return DerivedDependency(kind="meta", field=field_name, weight=abs(weight))
    concept = normalize_token(key)
    if not concept:
        return None
    return DerivedDependency(kind="concept", concept=concept, weight=abs(weight))


def _parse_dependency_mapping(weights_raw: Any) -> tuple[list[DerivedDependency], list[DerivedDependency]]:
    supports: list[DerivedDependency] = []
    inhibitors: list[DerivedDependency] = []
    if not isinstance(weights_raw, dict):
        return supports, inhibitors
    for dep_key_raw, dep_weight_raw in weights_raw.items():
        try:
            weight = float(dep_weight_raw)
        except (TypeError, ValueError):
            continue
        dep = _parse_dependency(str(dep_key_raw), default_weight=abs(weight))
        if dep is None:
            continue
        if weight < 0:
            inhibitors.append(dep)
        else:
            supports.append(dep)
    return supports, inhibitors


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in {float("inf"), float("-inf")}:
        return None
    return max(0.0, min(1.0, out))


def _parse_condition(item: Any) -> MetadataCondition | None:
    if not isinstance(item, dict):
        return None
    field_name = str(item.get("field") or "").strip()
    if not field_name:
        return None
    contains = item.get("contains_any") or item.get("contains") or []
    if isinstance(contains, str):
        contains = [contains]
    if not isinstance(contains, list):
        contains = []
    truthy_raw = item.get("truthy")
    truthy = bool(truthy_raw) if isinstance(truthy_raw, bool) else None
    return MetadataCondition(
        field=field_name,
        equals=item.get("equals"),
        truthy=truthy,
        contains_any=[str(x).lower() for x in contains],
        regex=str(item.get("regex")) if item.get("regex") is not None else None,
    )


def _parse_metadata_rules(raw: Any) -> list[MetadataSignalRule]:
    rules: list[MetadataSignalRule] = []
    if not isinstance(raw, list):
        return rules
    for item in raw:
        if not isinstance(item, dict):
            continue
        concept = normalize_token(item.get("concept"))
        if not concept:
            continue
        value = _safe_float(item.get("value"))
        if value is None:
            value = 1.0
        absent_value = _safe_float(item.get("absent_value"))
        all_of = [_parse_condition(x) for x in _as_list(item.get("all_of") or item.get("all"))]
        any_of = [_parse_condition(x) for x in _as_list(item.get("any_of") or item.get("any"))]
        rules.append(
            MetadataSignalRule(
                concept=concept,
                value=value,
                all_of=[x for x in all_of if x is not None],
                any_of=[x for x in any_of if x is not None],
                absent_value=absent_value,
            )
        )
    return rules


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
        weak_entries = relation_raw.get("weak_semantic") or relation_raw.get("current_weak") or []
        future_entries = relation_raw.get("future_geometric") or []
        weak_relations = {normalize_token(item) for item in _as_list(weak_entries) if normalize_token(item)}
        future_geometric_relations = {normalize_token(item) for item in _as_list(future_entries) if normalize_token(item)}
    else:
        raise ValueError("Ontology `relations` must be a list or mapping.")
    allowed_relations = set(weak_relations)

    relation_rule_targets: dict[tuple[str, str], set[str]] = {}
    constrained_relations: set[str] = set()
    for item in _as_list(raw.get("relation_rules")):
        if not isinstance(item, dict):
            continue
        src = normalize_token(item.get("source"))
        rel = normalize_token(item.get("relation"))
        tgt = normalize_token(item.get("target"))
        if not src or not rel or not tgt:
            continue
        relation_rule_targets.setdefault((src, rel), set()).add(tgt)
        constrained_relations.add(rel)

    concepts: dict[str, OntologyConcept] = {}
    alias_to_name: dict[str, str] = {}
    for item in concepts_raw:
        if not isinstance(item, dict):
            continue
        name = normalize_token(item.get("name"))
        if not name:
            continue
        aliases_raw = item.get("aliases")
        aliases = [str(alias).strip() for alias in aliases_raw] if isinstance(aliases_raw, list) else []
        allowed_raw = item.get("allowed_relations")
        allowed = {normalize_token(rel) for rel in allowed_raw} if isinstance(allowed_raw, list) else set()
        concept_type = str(item.get("concept_type") or item.get("type") or "visual_atomic").strip()
        fusion_policy = str(item.get("fusion_policy") or "atomic_visual").strip() or "atomic_visual"
        concept = OntologyConcept(
            name=name,
            concept_type=concept_type,
            negative=bool(item.get("negative", False)),
            aliases=aliases,
            allowed_relations=allowed,
            fusion_policy=fusion_policy,
        )
        concepts[name] = concept
        alias_to_name[name] = name
        for alias in aliases:
            normalized_alias = normalize_token(alias)
            if normalized_alias:
                alias_to_name[normalized_alias] = name

    derived_rules: list[DerivedConceptRule] = []
    for item in _as_list(raw.get("derived_rules")):
        if not isinstance(item, dict):
            continue
        concept = normalize_token(item.get("concept"))
        if not concept:
            continue
        supports = [_parse_dependency(x) for x in _as_list(item.get("supports"))]
        inhibitors = [_parse_dependency(x) for x in _as_list(item.get("inhibitors"))]
        supports = [x for x in supports if x is not None]
        inhibitors = [x for x in inhibitors if x is not None]
        # Backward-compatible mapping: positive weights are supports, negative weights are inhibitors.
        compat_supports, compat_inhibitors = _parse_dependency_mapping(item.get("weights"))
        supports.extend(compat_supports)
        inhibitors.extend(compat_inhibitors)
        if not supports:
            continue
        present_threshold = _safe_float(item.get("present_threshold"))
        uncertain_threshold = _safe_float(item.get("uncertain_threshold"))
        if present_threshold is None:
            present_threshold = 0.7
        if uncertain_threshold is None:
            uncertain_threshold = 0.45
        if uncertain_threshold > present_threshold:
            uncertain_threshold = present_threshold
        source = str(item.get("source") or "derived_rule").strip() or "derived_rule"
        derived_rules.append(
            DerivedConceptRule(
                concept=concept,
                supports=supports,
                inhibitors=inhibitors,
                present_threshold=present_threshold,
                uncertain_threshold=uncertain_threshold,
                source=source,
            )
        )

    return Ontology(
        concepts=concepts,
        alias_to_name=alias_to_name,
        allowed_relations=allowed_relations,
        weak_relations=weak_relations,
        future_geometric_relations=future_geometric_relations,
        relation_rule_targets=relation_rule_targets,
        constrained_relations=constrained_relations,
        derived_rules=derived_rules,
        metadata_signal_rules=_parse_metadata_rules(raw.get("metadata_rules")),
        probe_label_columns={normalize_token(k): str(v) for k, v in dict(raw.get("probe_label_columns") or {}).items()},
    )
