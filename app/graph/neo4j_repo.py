from __future__ import annotations

import json
from typing import Any

from neo4j import GraphDatabase

from app.domain import AtomRelation, CandidatePatch, PatchRecord, SemanticAtomMatch


class Neo4jGraphRepository:
    def __init__(self, uri: str, user: str, password: str, database: str):
        self._database = database
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def ensure_schema(self) -> None:
        with self._driver.session(database=self._database) as session:
            session.run(
                "CREATE CONSTRAINT patch_id_unique IF NOT EXISTS FOR (p:Patch) REQUIRE p.patch_id IS UNIQUE"
            )
            session.run(
                "CREATE CONSTRAINT atom_name_unique IF NOT EXISTS FOR (a:SemanticAtom) REQUIRE a.name IS UNIQUE"
            )
            session.run(
                """
                CREATE VECTOR INDEX patch_embedding_index IF NOT EXISTS
                FOR (p:Patch) ON (p.embedding)
                OPTIONS {
                  indexConfig: {
                    `vector.dimensions`: 512,
                    `vector.similarity_function`: 'cosine'
                  }
                }
                """
            )
            session.run(
                """
                CREATE VECTOR INDEX atom_embedding_index IF NOT EXISTS
                FOR (a:SemanticAtom) ON (a.embedding)
                OPTIONS {
                  indexConfig: {
                    `vector.dimensions`: 512,
                    `vector.similarity_function`: 'cosine'
                  }
                }
                """
            )

    def upsert_patch(self, patch: PatchRecord) -> None:
        atoms = [
            {
                "name": atom_name,
                "embedding": patch.atom_embeddings.get(atom_name),
            }
            for atom_name in patch.atoms
        ]
        params = {
            "patch_id": patch.patch_id,
            "image_uri": patch.image_uri,
            "tensor_uri": patch.tensor_uri,
            "metadata_json": json.dumps(patch.metadata, ensure_ascii=False),
            "embedding": patch.embedding,
            "atoms": atoms,
            "relations": [
                {
                    "source_atom": rel.source_atom,
                    "relation": rel.relation,
                    "target_atom": rel.target_atom,
                    "confidence": rel.confidence,
                    "provenance": rel.provenance,
                }
                for rel in patch.atom_relations
            ],
        }
        query = """
        MERGE (p:Patch {patch_id: $patch_id})
        SET p.image_uri = $image_uri,
            p.tensor_uri = $tensor_uri,
            p.metadata_json = $metadata_json,
            p.embedding = $embedding
        WITH p
        OPTIONAL MATCH (p)-[r:HAS_ATOM]->(:SemanticAtom)
        DELETE r
        WITH p
        OPTIONAL MATCH ()-[sr:ATOM_SPATIAL_REL {patch_id: $patch_id}]->()
        DELETE sr
        WITH p
        UNWIND $atoms AS atom
            MERGE (a:SemanticAtom {name: atom.name})
            SET a.embedding = CASE
                WHEN atom.embedding IS NULL THEN a.embedding
                ELSE atom.embedding
            END
            MERGE (p)-[:HAS_ATOM]->(a)
        WITH p
        UNWIND $relations AS rel
            MATCH (src:SemanticAtom {name: rel.source_atom})
            MATCH (dst:SemanticAtom {name: rel.target_atom})
            CREATE (src)-[:ATOM_SPATIAL_REL {
                patch_id: $patch_id,
                relation: rel.relation,
                confidence: rel.confidence,
                provenance: rel.provenance
            }]->(dst)
        """
        with self._driver.session(database=self._database) as session:
            session.run(query, params)

    def get_known_atoms(self) -> set[str]:
        query = "MATCH (a:SemanticAtom) RETURN a.name AS name"
        with self._driver.session(database=self._database) as session:
            records = list(session.run(query))
        return {r["name"] for r in records if r["name"]}

    def search_similar_atoms(
        self,
        query_embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[SemanticAtomMatch]:
        query = """
        CALL db.index.vector.queryNodes('atom_embedding_index', $limit, $query_embedding)
        YIELD node, score
        WHERE score >= $min_score
        RETURN node.name AS atom_name, score
        ORDER BY score DESC
        """
        params = {
            "query_embedding": query_embedding,
            "limit": limit,
            "min_score": min_score,
        }
        with self._driver.session(database=self._database) as session:
            rows = list(session.run(query, params))
        return [
            SemanticAtomMatch(
                atom_name=row["atom_name"],
                score=float(row["score"]),
            )
            for row in rows
            if row["atom_name"]
        ]

    def query_candidates(
        self,
        required_atom_groups: list[list[str]],
        excluded_atom_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        excluded_relation_groups: list[dict[str, list[str]]],
        query_embedding: list[float],
        prefetch_limit: int,
        limit: int,
        filters: dict[str, object] | None = None,
    ) -> list[CandidatePatch]:
        del filters
        query = """
        CALL db.index.vector.queryNodes('patch_embedding_index', $prefetch, $query_embedding)
        YIELD node, score
        WITH node AS p, score
        WHERE all(group IN $required_atom_groups WHERE EXISTS {
            MATCH (p)-[:HAS_ATOM]->(a:SemanticAtom)
            WHERE a.name IN group
        })
        AND none(group IN $excluded_atom_groups WHERE EXISTS {
            MATCH (p)-[:HAS_ATOM]->(a:SemanticAtom)
            WHERE a.name IN group
        })
        AND all(relc IN $required_relation_groups WHERE EXISTS {
            MATCH (src:SemanticAtom)-[sr:ATOM_SPATIAL_REL {patch_id: p.patch_id}]->(dst:SemanticAtom)
            WHERE src.name IN relc.source_atoms
              AND dst.name IN relc.target_atoms
              AND sr.relation IN relc.relations
        })
        AND none(relc IN $excluded_relation_groups WHERE EXISTS {
            MATCH (src:SemanticAtom)-[sr:ATOM_SPATIAL_REL {patch_id: p.patch_id}]->(dst:SemanticAtom)
            WHERE src.name IN relc.source_atoms
              AND dst.name IN relc.target_atoms
              AND sr.relation IN relc.relations
        })
        OPTIONAL MATCH (src2:SemanticAtom)-[sr2:ATOM_SPATIAL_REL {patch_id: p.patch_id}]->(dst2:SemanticAtom)
        OPTIONAL MATCH (p)-[:HAS_ATOM]->(a:SemanticAtom)
        RETURN p.patch_id AS patch_id,
               p.image_uri AS image_uri,
               p.tensor_uri AS tensor_uri,
               p.metadata_json AS metadata_json,
               p.embedding AS embedding,
               collect(DISTINCT a.name) AS atoms,
               collect(DISTINCT {
                   source_atom: src2.name,
                   relation: sr2.relation,
                   target_atom: dst2.name,
                   confidence: sr2.confidence,
                   provenance: sr2.provenance
               }) AS atom_relations,
               score AS vector_score
        LIMIT $limit
        """
        params: dict[str, Any] = {
            "required_atom_groups": required_atom_groups,
            "excluded_atom_groups": excluded_atom_groups,
            "required_relation_groups": required_relation_groups,
            "excluded_relation_groups": excluded_relation_groups,
            "query_embedding": query_embedding,
            "prefetch": max(prefetch_limit, limit),
            "limit": limit,
        }
        with self._driver.session(database=self._database) as session:
            rows = list(session.run(query, params))

        result: list[CandidatePatch] = []
        for row in rows:
            metadata_raw = row.get("metadata_json")
            metadata = json.loads(metadata_raw) if metadata_raw else {}
            result.append(
                CandidatePatch(
                    patch_id=row["patch_id"],
                    image_uri=row["image_uri"],
                    tensor_uri=row["tensor_uri"],
                    metadata=metadata,
                    embedding=list(row["embedding"] or []),
                    atoms=[a for a in row["atoms"] if a],
                    atom_relations=self._parse_relation_rows(row.get("atom_relations")),
                    vector_score=float(row["vector_score"]) if row["vector_score"] is not None else None,
                )
            )
        return result

    @staticmethod
    def _parse_relation_rows(raw_rows: Any) -> list[AtomRelation]:
        if not isinstance(raw_rows, list):
            return []
        result: list[AtomRelation] = []
        seen: set[tuple[str, str, str]] = set()
        for row in raw_rows:
            if not isinstance(row, dict):
                continue
            source_atom = row.get("source_atom")
            relation = row.get("relation")
            target_atom = row.get("target_atom")
            if not isinstance(source_atom, str) or not isinstance(relation, str) or not isinstance(target_atom, str):
                continue
            key = (source_atom, relation, target_atom)
            if key in seen:
                continue
            seen.add(key)
            confidence_raw = row.get("confidence")
            confidence = float(confidence_raw) if isinstance(confidence_raw, (int, float)) else None
            provenance_raw = row.get("provenance")
            provenance = str(provenance_raw) if provenance_raw is not None else None
            result.append(
                AtomRelation(
                    source_atom=source_atom,
                    relation=relation,
                    target_atom=target_atom,
                    confidence=confidence,
                    provenance=provenance,
                )
            )
        return result

    def delete_patch(self, patch_id: str, delete_orphan_atoms: bool = True) -> dict[str, object]:
        query = """
        OPTIONAL MATCH (p:Patch {patch_id: $patch_id})
        WITH p, CASE WHEN p IS NULL THEN false ELSE true END AS patch_exists
        OPTIONAL MATCH ()-[sr:ATOM_SPATIAL_REL {patch_id: $patch_id}]->()
        WITH p, patch_exists, collect(sr) AS rel_edges
        FOREACH (r IN rel_edges | DELETE r)
        WITH p, patch_exists, size(rel_edges) AS rel_deleted
        OPTIONAL MATCH (p)-[har:HAS_ATOM]->(a:SemanticAtom)
        WITH p, patch_exists, rel_deleted, collect(DISTINCT a) AS linked_atoms, collect(har) AS atom_edges
        FOREACH (r IN atom_edges | DELETE r)
        WITH p, patch_exists, rel_deleted, size(atom_edges) AS atom_edges_deleted, linked_atoms
        FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END | DETACH DELETE p)
        WITH patch_exists, rel_deleted, atom_edges_deleted, linked_atoms
        UNWIND linked_atoms AS atom
        WITH patch_exists, rel_deleted, atom_edges_deleted, collect(DISTINCT atom) AS atoms
        FOREACH (a IN CASE WHEN $delete_orphan_atoms THEN atoms ELSE [] END |
            FOREACH (_ IN CASE WHEN EXISTS { MATCH (:Patch)-[:HAS_ATOM]->(a) } THEN [] ELSE [1] END |
                DETACH DELETE a
            )
        )
        RETURN patch_exists, rel_deleted, atom_edges_deleted
        """
        with self._driver.session(database=self._database) as session:
            row = session.run(
                query,
                {"patch_id": patch_id, "delete_orphan_atoms": delete_orphan_atoms},
            ).single()
        if row is None:
            return {"patch_deleted": False, "relations_deleted": 0, "atom_edges_deleted": 0}
        return {
            "patch_deleted": bool(row.get("patch_exists")),
            "relations_deleted": int(row.get("rel_deleted") or 0),
            "atom_edges_deleted": int(row.get("atom_edges_deleted") or 0),
        }

    def close(self) -> None:
        self._driver.close()
