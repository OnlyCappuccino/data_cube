from __future__ import annotations

import json
from typing import Any

from neo4j import GraphDatabase

from app.domain import CandidatePatch, PatchRecord, SemanticAtomMatch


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
        UNWIND $atoms AS atom
            MERGE (a:SemanticAtom {name: atom.name})
            SET a.embedding = CASE
                WHEN atom.embedding IS NULL THEN a.embedding
                ELSE atom.embedding
            END
            MERGE (p)-[:HAS_ATOM]->(a)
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
        OPTIONAL MATCH (p)-[:HAS_ATOM]->(a:SemanticAtom)
        RETURN p.patch_id AS patch_id,
               p.image_uri AS image_uri,
               p.tensor_uri AS tensor_uri,
               p.metadata_json AS metadata_json,
               p.embedding AS embedding,
               collect(DISTINCT a.name) AS atoms,
               score AS vector_score
        LIMIT $limit
        """
        params: dict[str, Any] = {
            "required_atom_groups": required_atom_groups,
            "excluded_atom_groups": excluded_atom_groups,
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
                    vector_score=float(row["vector_score"]) if row["vector_score"] is not None else None,
                )
            )
        return result

    def close(self) -> None:
        self._driver.close()
