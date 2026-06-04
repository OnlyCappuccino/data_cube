from __future__ import annotations

import json
from typing import Any

from neo4j import GraphDatabase

from app.domain import CandidatePatch, PatchRecord, RelationEvidence, SemanticConceptMatch, SemanticEvidence


class Neo4jGraphRepository:
    def __init__(self, uri: str, user: str, password: str, database: str):
        self._database = database
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    @staticmethod
    def _parse_bbox(raw: object) -> tuple[float, float, float, float] | None:
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            try:
                return (
                    float(raw[0]),
                    float(raw[1]),
                    float(raw[2]),
                    float(raw[3]),
                )
            except (TypeError, ValueError):
                return None
        return None

    def _extract_patch_projection(self, metadata: dict[str, Any]) -> dict[str, Any]:
        bbox = self._parse_bbox(metadata.get("bbox"))
        return {
            "timestamp": str(metadata.get("timestamp")) if metadata.get("timestamp") is not None else None,
            "sensor": str(metadata.get("sensor")) if metadata.get("sensor") is not None else None,
            "cloud_ratio": float(metadata["cloud_ratio"]) if isinstance(metadata.get("cloud_ratio"), (int, float)) else None,
            "quality_score": float(metadata["quality_score"]) if isinstance(metadata.get("quality_score"), (int, float)) else None,
            "crs": str(metadata.get("crs")) if metadata.get("crs") is not None else None,
            "bbox_minx": bbox[0] if bbox is not None else None,
            "bbox_miny": bbox[1] if bbox is not None else None,
            "bbox_maxx": bbox[2] if bbox is not None else None,
            "bbox_maxy": bbox[3] if bbox is not None else None,
        }

    def _parse_query_filters(self, filters: dict[str, object] | None) -> dict[str, Any]:
        filters = filters or {}
        bbox = self._parse_bbox(filters.get("bbox"))
        return {
            "time_start": str(filters.get("time_start")) if isinstance(filters.get("time_start"), str) else None,
            "time_end": str(filters.get("time_end")) if isinstance(filters.get("time_end"), str) else None,
            "sensor": str(filters.get("sensor")) if isinstance(filters.get("sensor"), str) else None,
            "crs": str(filters.get("crs")) if isinstance(filters.get("crs"), str) else None,
            "min_quality_score": (
                float(filters["min_quality_score"])
                if isinstance(filters.get("min_quality_score"), (int, float))
                else None
            ),
            "max_cloud_ratio": (
                float(filters["max_cloud_ratio"])
                if isinstance(filters.get("max_cloud_ratio"), (int, float))
                else None
            ),
            "bbox_minx": bbox[0] if bbox is not None else None,
            "bbox_miny": bbox[1] if bbox is not None else None,
            "bbox_maxx": bbox[2] if bbox is not None else None,
            "bbox_maxy": bbox[3] if bbox is not None else None,
        }

    def ensure_schema(self) -> None:
        with self._driver.session(database=self._database) as session:
            session.run(
                "CREATE CONSTRAINT patch_id_unique IF NOT EXISTS FOR (p:Patch) REQUIRE p.patch_id IS UNIQUE"
            )
            session.run(
                "CREATE CONSTRAINT concept_name_unique IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE"
            )
            session.run(
                "CREATE CONSTRAINT evidence_id_unique IF NOT EXISTS FOR (e:SemanticEvidence) REQUIRE e.evidence_id IS UNIQUE"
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
                CREATE VECTOR INDEX concept_embedding_index IF NOT EXISTS
                FOR (c:Concept) ON (c.embedding)
                OPTIONS {
                  indexConfig: {
                    `vector.dimensions`: 512,
                    `vector.similarity_function`: 'cosine'
                  }
                }
                """
            )
            session.run(
                "CREATE INDEX evidence_status_confidence_idx IF NOT EXISTS FOR (e:SemanticEvidence) ON (e.status, e.confidence)"
            )
            session.run(
                "CREATE INDEX evidence_relation_conf_idx IF NOT EXISTS FOR ()-[r:EVIDENCE_RELATION]-() ON (r.confidence)"
            )
            session.run("CREATE INDEX patch_timestamp_idx IF NOT EXISTS FOR (p:Patch) ON (p.timestamp)")
            session.run("CREATE INDEX patch_sensor_idx IF NOT EXISTS FOR (p:Patch) ON (p.sensor)")
            session.run("CREATE INDEX patch_quality_idx IF NOT EXISTS FOR (p:Patch) ON (p.quality_score)")
            session.run("CREATE INDEX patch_cloud_ratio_idx IF NOT EXISTS FOR (p:Patch) ON (p.cloud_ratio)")

    @staticmethod
    def _payload_confidence(payload: dict[str, Any]) -> float:
        fused = payload.get("fused_confidence")
        if isinstance(fused, (int, float)):
            return float(fused)
        conf = payload.get("confidence")
        if isinstance(conf, (int, float)):
            return float(conf)
        return 0.0

    @classmethod
    def _dedupe_evidence_payload(cls, evidence_payload: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: dict[str, dict[str, Any]] = {}
        for item in evidence_payload:
            evidence_id = item.get("evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                continue
            previous = deduped.get(evidence_id)
            if previous is None:
                deduped[evidence_id] = item
                continue
            prev_status = str(previous.get("status") or "").strip().lower()
            next_status = str(item.get("status") or "").strip().lower()
            if prev_status == "absent" and next_status != "absent":
                deduped[evidence_id] = item
                continue
            if cls._payload_confidence(item) >= cls._payload_confidence(previous):
                deduped[evidence_id] = item
        return list(deduped.values())

    def upsert_patch(self, patch: PatchRecord) -> None:
        evidence_payload = [
            {
                "evidence_id": ev.evidence_id,
                "concept": ev.concept,
                "status": ev.status,
                "confidence": ev.confidence,
                "patch_id": ev.patch_id,
                "run_id": ev.run_id,
                "prompt_version": ev.prompt_version,
                "raw_label": ev.raw_label,
                "evidence_text": ev.evidence_text,
                "location_region": ev.location_region,
                "bbox": ev.bbox,
                "geometry_level": ev.geometry_level,
                "evidence_scope": ev.evidence_scope,
                "spatial_verified": ev.spatial_verified,
                "patch_bbox": ev.patch_bbox,
                "model_version": ev.model_version,
                "source": ev.source,
                "clip_score": ev.clip_score,
                "mllm_score": ev.mllm_score,
                "metadata_score": ev.metadata_score,
                "quality_score": ev.quality_score,
                "fused_confidence": ev.fused_confidence,
                "concept_type": ev.concept_type,
                "concept_negative": ev.concept_negative,
                "evidence_type": ev.evidence_type,
                "probe_score": ev.probe_score,
                "probe_model_version": ev.probe_model_version,
                "mllm_raw_status": ev.mllm_raw_status,
                "mllm_raw_confidence": ev.mllm_raw_confidence,
                "mllm_presence_score": ev.mllm_presence_score,
                "concept_embedding": (
                    ev.concept_embedding or patch.concept_embeddings.get(ev.concept)
                ),
            }
            for ev in patch.semantic_evidence
        ]
        evidence_payload = self._dedupe_evidence_payload(evidence_payload)
        relation_payload = [
            {
                "source_concept": rel.source_concept,
                "relation": rel.relation,
                "target_concept": rel.target_concept,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
                "status": rel.status,
                "relation_id": rel.relation_id,
                "patch_id": rel.patch_id,
                "source_evidence_id": rel.source_evidence_id,
                "target_evidence_id": rel.target_evidence_id,
                "source": rel.source,
                "evidence_text": rel.evidence_text,
                "run_id": rel.run_id,
                "model_version": rel.model_version,
                "evidence_level": rel.evidence_level,
                "spatial_verified": rel.spatial_verified,
                "relation_basis": rel.relation_basis,
                "geometry_level": rel.geometry_level,
            }
            for rel in patch.relation_evidence
        ]
        patch_projection = self._extract_patch_projection(patch.metadata)
        params = {
            "patch_id": patch.patch_id,
            "image_uri": patch.image_uri,
            "tensor_uri": patch.tensor_uri,
            "metadata_json": json.dumps(patch.metadata, ensure_ascii=False),
            "embedding": patch.embedding,
            "evidence": evidence_payload,
            "relations": relation_payload,
            **patch_projection,
        }
        query = """
        MERGE (p:Patch {patch_id: $patch_id})
        SET p.image_uri = $image_uri,
            p.tensor_uri = $tensor_uri,
            p.metadata_json = $metadata_json,
            p.embedding = $embedding,
            p.timestamp = $timestamp,
            p.sensor = $sensor,
            p.cloud_ratio = $cloud_ratio,
            p.quality_score = $quality_score,
            p.crs = $crs,
            p.bbox_minx = $bbox_minx,
            p.bbox_miny = $bbox_miny,
            p.bbox_maxx = $bbox_maxx,
            p.bbox_maxy = $bbox_maxy
        WITH p
        OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(old:SemanticEvidence)
        DETACH DELETE old
        WITH DISTINCT p
        UNWIND $evidence AS ev
            MERGE (c:Concept {name: ev.concept})
            SET c.type = coalesce(ev.concept_type, c.type),
                c.negative = coalesce(ev.concept_negative, c.negative),
                c.embedding = CASE
                    WHEN ev.concept_embedding IS NULL THEN c.embedding
                    ELSE ev.concept_embedding
                END
            CREATE (e:SemanticEvidence {
                evidence_id: ev.evidence_id,
                patch_id: $patch_id,
                concept: ev.concept,
                status: ev.status,
                confidence: ev.confidence,
                run_id: ev.run_id,
                prompt_version: ev.prompt_version,
                raw_label: ev.raw_label,
                evidence_text: ev.evidence_text,
                location_region: ev.location_region,
                bbox: ev.bbox,
                geometry_level: ev.geometry_level,
                evidence_scope: ev.evidence_scope,
                spatial_verified: ev.spatial_verified,
                patch_bbox: ev.patch_bbox,
                model_version: ev.model_version,
                source: ev.source,
                clip_score: ev.clip_score,
                mllm_score: ev.mllm_score,
                metadata_score: ev.metadata_score,
                quality_score: ev.quality_score,
                fused_confidence: ev.fused_confidence,
                evidence_type: ev.evidence_type,
                probe_score: ev.probe_score,
                probe_model_version: ev.probe_model_version,
                mllm_raw_status: ev.mllm_raw_status,
                mllm_raw_confidence: ev.mllm_raw_confidence,
                mllm_presence_score: ev.mllm_presence_score
            })
            MERGE (p)-[:HAS_EVIDENCE]->(e)
            MERGE (e)-[:OF_CONCEPT]->(c)
        WITH DISTINCT p
        UNWIND $relations AS rel
            MATCH (p)-[:HAS_EVIDENCE]->(src:SemanticEvidence {concept: rel.source_concept})
            MATCH (p)-[:HAS_EVIDENCE]->(dst:SemanticEvidence {concept: rel.target_concept})
            MERGE (src)-[r:EVIDENCE_RELATION {
                patch_id: $patch_id,
                source_concept: rel.source_concept,
                relation: rel.relation,
                target_concept: rel.target_concept
            }]->(dst)
            SET r.confidence = rel.confidence,
                r.provenance = rel.provenance,
                r.status = rel.status,
                r.relation_id = rel.relation_id,
                r.source_evidence_id = rel.source_evidence_id,
                r.target_evidence_id = rel.target_evidence_id,
                r.source = rel.source,
                r.evidence_text = rel.evidence_text,
                r.run_id = rel.run_id,
                r.model_version = rel.model_version,
                r.evidence_level = rel.evidence_level,
                r.spatial_verified = rel.spatial_verified,
                r.relation_basis = rel.relation_basis,
                r.geometry_level = rel.geometry_level
        """
        with self._driver.session(database=self._database) as session:
            session.run(query, params)

    def get_known_concepts(self) -> set[str]:
        query = "MATCH (c:Concept) RETURN c.name AS name"
        with self._driver.session(database=self._database) as session:
            rows = list(session.run(query))
        return {row["name"] for row in rows if row["name"]}

    def search_similar_concepts(
        self,
        query_embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[SemanticConceptMatch]:
        query = """
        CALL db.index.vector.queryNodes('concept_embedding_index', $limit, $query_embedding)
        YIELD node, score
        WHERE score >= $min_score
        RETURN node.name AS concept_name, score
        ORDER BY score DESC
        """
        params = {"query_embedding": query_embedding, "limit": limit, "min_score": min_score}
        with self._driver.session(database=self._database) as session:
            rows = list(session.run(query, params))
        return [
            SemanticConceptMatch(concept_name=row["concept_name"], score=float(row["score"]))
            for row in rows
            if row.get("concept_name")
        ]

    def _run_candidate_query(self, query: str, params: dict[str, Any]) -> list[CandidatePatch]:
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
                    semantic_evidence=self._parse_evidence_rows(row.get("evidence_rows")),
                    relation_evidence=self._parse_relation_rows(row.get("relation_rows")),
                    vector_score=float(row["vector_score"]) if row["vector_score"] is not None else None,
                )
            )
        return result

    def query_candidates(
        self,
        required_concept_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        query_embedding: list[float],
        prefetch_limit: int,
        limit: int,
        filters: dict[str, object] | None = None,
        present_threshold: float = 0.75,
        relation_threshold: float = 0.65,
    ) -> list[CandidatePatch]:
        query = """
        CALL db.index.vector.queryNodes('patch_embedding_index', $prefetch, $query_embedding)
        YIELD node, score
        WITH node AS p, score
        WHERE ($time_start IS NULL OR (p.timestamp IS NOT NULL AND p.timestamp >= $time_start))
          AND ($time_end IS NULL OR (p.timestamp IS NOT NULL AND p.timestamp <= $time_end))
          AND ($sensor IS NULL OR p.sensor = $sensor)
          AND ($crs IS NULL OR p.crs = $crs)
          AND ($min_quality_score IS NULL OR (p.quality_score IS NOT NULL AND p.quality_score >= $min_quality_score))
          AND ($max_cloud_ratio IS NULL OR (p.cloud_ratio IS NOT NULL AND p.cloud_ratio <= $max_cloud_ratio))
          AND ($bbox_minx IS NULL OR (p.bbox_maxx IS NOT NULL AND p.bbox_maxx >= $bbox_minx))
          AND ($bbox_miny IS NULL OR (p.bbox_maxy IS NOT NULL AND p.bbox_maxy >= $bbox_miny))
          AND ($bbox_maxx IS NULL OR (p.bbox_minx IS NOT NULL AND p.bbox_minx <= $bbox_maxx))
          AND ($bbox_maxy IS NULL OR (p.bbox_miny IS NOT NULL AND p.bbox_miny <= $bbox_maxy))
        WITH p, score
        WHERE all(group IN $required_concept_groups WHERE EXISTS {
            MATCH (p)-[:HAS_EVIDENCE]->(e:SemanticEvidence)-[:OF_CONCEPT]->(c:Concept)
            WHERE c.name IN group
              AND e.status = 'present'
        })
        AND all(relc IN $required_relation_groups WHERE EXISTS {
            MATCH (p)-[:HAS_EVIDENCE]->(src:SemanticEvidence)-[:OF_CONCEPT]->(sc:Concept)
            MATCH (p)-[:HAS_EVIDENCE]->(dst:SemanticEvidence)-[:OF_CONCEPT]->(tc:Concept)
            MATCH (src)-[r:EVIDENCE_RELATION {patch_id: p.patch_id}]->(dst)
            WHERE sc.name IN relc.source_concepts
              AND tc.name IN relc.target_concepts
              AND r.relation IN relc.relations
              AND coalesce(r.confidence, 0.0) >= $relation_threshold
              AND coalesce(r.status, 'present') <> 'absent'
        })
        OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(e:SemanticEvidence)-[:OF_CONCEPT]->(c:Concept)
        WITH p, score, collect(DISTINCT {
            evidence_id: e.evidence_id,
            concept: c.name,
            status: e.status,
            confidence: e.confidence,
            patch_id: e.patch_id,
            run_id: e.run_id,
            prompt_version: e.prompt_version,
            raw_label: e.raw_label,
            evidence_text: e.evidence_text,
            location_region: e.location_region,
            bbox: e.bbox,
            geometry_level: e.geometry_level,
            evidence_scope: e.evidence_scope,
            spatial_verified: e.spatial_verified,
            patch_bbox: e.patch_bbox,
            model_version: e.model_version,
            source: e.source,
            clip_score: e.clip_score,
            mllm_score: e.mllm_score,
            metadata_score: e.metadata_score,
            quality_score: e.quality_score,
            fused_confidence: e.fused_confidence,
            evidence_type: e.evidence_type,
            probe_score: e.probe_score,
            probe_model_version: e.probe_model_version,
            mllm_raw_status: e.mllm_raw_status,
            mllm_raw_confidence: e.mllm_raw_confidence,
            mllm_presence_score: e.mllm_presence_score,
            concept_type: c.type,
            concept_negative: c.negative
        }) AS evidence_rows
        OPTIONAL MATCH (src2:SemanticEvidence)-[r2:EVIDENCE_RELATION {patch_id: p.patch_id}]->(dst2:SemanticEvidence)
        RETURN p.patch_id AS patch_id,
               p.image_uri AS image_uri,
               p.tensor_uri AS tensor_uri,
               p.metadata_json AS metadata_json,
               p.embedding AS embedding,
               evidence_rows,
               collect(DISTINCT {
                    relation_id: r2.relation_id,
                    patch_id: r2.patch_id,
                    source_concept: r2.source_concept,
                    relation: r2.relation,
                    target_concept: r2.target_concept,
                    confidence: r2.confidence,
                    provenance: r2.provenance,
                    status: r2.status,
                    source_evidence_id: r2.source_evidence_id,
                    target_evidence_id: r2.target_evidence_id,
                    source: r2.source,
                    evidence_text: r2.evidence_text,
                    run_id: r2.run_id,
                    model_version: r2.model_version,
                    evidence_level: r2.evidence_level,
                    spatial_verified: r2.spatial_verified,
                    relation_basis: r2.relation_basis,
                    geometry_level: r2.geometry_level
               }) AS relation_rows,
               score AS vector_score
        LIMIT $limit
        """
        parsed_filters = self._parse_query_filters(filters)
        params: dict[str, Any] = {
            "required_concept_groups": required_concept_groups,
            "required_relation_groups": required_relation_groups,
            "query_embedding": query_embedding,
            "prefetch": max(prefetch_limit, limit),
            "limit": limit,
            "present_threshold": present_threshold,
            "relation_threshold": relation_threshold,
            **parsed_filters,
        }
        return self._run_candidate_query(query, params)

    def query_graph_candidates(
        self,
        required_concept_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        limit: int,
        filters: dict[str, object] | None = None,
        present_threshold: float = 0.75,
        relation_threshold: float = 0.65,
    ) -> list[CandidatePatch]:
        if not required_concept_groups and not required_relation_groups:
            return []
        query = """
        CALL {
            WITH $required_concept_groups AS required_concept_groups, $present_threshold AS present_threshold
            UNWIND required_concept_groups AS group_concepts
            MATCH (c:Concept)<-[:OF_CONCEPT]-(e:SemanticEvidence)<-[:HAS_EVIDENCE]-(p:Patch)
            WHERE c.name IN group_concepts
              AND e.status = 'present'
            WITH p, group_concepts, max(coalesce(e.fused_confidence, e.confidence, 0.0)) AS group_score
            RETURN p, count(DISTINCT group_concepts) AS matched_group_count, avg(group_score) AS graph_score
        }
        WITH p, matched_group_count, graph_score
        WHERE matched_group_count = size($required_concept_groups)
          AND ($time_start IS NULL OR (p.timestamp IS NOT NULL AND p.timestamp >= $time_start))
          AND ($time_end IS NULL OR (p.timestamp IS NOT NULL AND p.timestamp <= $time_end))
          AND ($sensor IS NULL OR p.sensor = $sensor)
          AND ($crs IS NULL OR p.crs = $crs)
          AND ($min_quality_score IS NULL OR (p.quality_score IS NOT NULL AND p.quality_score >= $min_quality_score))
          AND ($max_cloud_ratio IS NULL OR (p.cloud_ratio IS NOT NULL AND p.cloud_ratio <= $max_cloud_ratio))
          AND ($bbox_minx IS NULL OR (p.bbox_maxx IS NOT NULL AND p.bbox_maxx >= $bbox_minx))
          AND ($bbox_miny IS NULL OR (p.bbox_maxy IS NOT NULL AND p.bbox_maxy >= $bbox_miny))
          AND ($bbox_maxx IS NULL OR (p.bbox_minx IS NOT NULL AND p.bbox_minx <= $bbox_maxx))
          AND ($bbox_maxy IS NULL OR (p.bbox_miny IS NOT NULL AND p.bbox_miny <= $bbox_maxy))
          AND all(relc IN $required_relation_groups WHERE EXISTS {
              MATCH (p)-[:HAS_EVIDENCE]->(src:SemanticEvidence)-[:OF_CONCEPT]->(sc:Concept)
              MATCH (p)-[:HAS_EVIDENCE]->(dst:SemanticEvidence)-[:OF_CONCEPT]->(tc:Concept)
              MATCH (src)-[r:EVIDENCE_RELATION {patch_id: p.patch_id}]->(dst)
              WHERE sc.name IN relc.source_concepts
                AND tc.name IN relc.target_concepts
                AND r.relation IN relc.relations
                AND coalesce(r.confidence, 0.0) >= $relation_threshold
                AND coalesce(r.status, 'present') <> 'absent'
          })
        OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(e:SemanticEvidence)-[:OF_CONCEPT]->(c:Concept)
        WITH p, graph_score, collect(DISTINCT {
            evidence_id: e.evidence_id,
            concept: c.name,
            status: e.status,
            confidence: e.confidence,
            patch_id: e.patch_id,
            run_id: e.run_id,
            prompt_version: e.prompt_version,
            raw_label: e.raw_label,
            evidence_text: e.evidence_text,
            location_region: e.location_region,
            bbox: e.bbox,
            geometry_level: e.geometry_level,
            evidence_scope: e.evidence_scope,
            spatial_verified: e.spatial_verified,
            patch_bbox: e.patch_bbox,
            model_version: e.model_version,
            source: e.source,
            clip_score: e.clip_score,
            mllm_score: e.mllm_score,
            metadata_score: e.metadata_score,
            quality_score: e.quality_score,
            fused_confidence: e.fused_confidence,
            evidence_type: e.evidence_type,
            probe_score: e.probe_score,
            probe_model_version: e.probe_model_version,
            mllm_raw_status: e.mllm_raw_status,
            mllm_raw_confidence: e.mllm_raw_confidence,
            mllm_presence_score: e.mllm_presence_score,
            concept_type: c.type,
            concept_negative: c.negative
        }) AS evidence_rows
        OPTIONAL MATCH (src2:SemanticEvidence)-[r2:EVIDENCE_RELATION {patch_id: p.patch_id}]->(dst2:SemanticEvidence)
        RETURN p.patch_id AS patch_id,
               p.image_uri AS image_uri,
               p.tensor_uri AS tensor_uri,
               p.metadata_json AS metadata_json,
               p.embedding AS embedding,
               evidence_rows,
               graph_score AS graph_score,
               collect(DISTINCT {
                    relation_id: r2.relation_id,
                    patch_id: r2.patch_id,
                    source_concept: r2.source_concept,
                    relation: r2.relation,
                    target_concept: r2.target_concept,
                    confidence: r2.confidence,
                    provenance: r2.provenance,
                    status: r2.status,
                    source_evidence_id: r2.source_evidence_id,
                    target_evidence_id: r2.target_evidence_id,
                    source: r2.source,
                    evidence_text: r2.evidence_text,
                    run_id: r2.run_id,
                    model_version: r2.model_version,
                    evidence_level: r2.evidence_level,
                    spatial_verified: r2.spatial_verified,
                    relation_basis: r2.relation_basis,
                    geometry_level: r2.geometry_level
               }) AS relation_rows,
               NULL AS vector_score
        ORDER BY graph_score DESC, p.patch_id ASC
        LIMIT $limit
        """
        parsed_filters = self._parse_query_filters(filters)
        params: dict[str, Any] = {
            "required_concept_groups": required_concept_groups,
            "required_relation_groups": required_relation_groups,
            "limit": limit,
            "present_threshold": present_threshold,
            "relation_threshold": relation_threshold,
            **parsed_filters,
        }
        return self._run_candidate_query(query, params)

    @staticmethod
    def _parse_evidence_rows(raw_rows: Any) -> list[SemanticEvidence]:
        if not isinstance(raw_rows, list):
            return []
        result: list[SemanticEvidence] = []
        for row in raw_rows:
            if not isinstance(row, dict):
                continue
            evidence_id = row.get("evidence_id")
            concept = row.get("concept")
            status = row.get("status")
            if not isinstance(evidence_id, str) or not isinstance(concept, str) or not isinstance(status, str):
                continue
            confidence_raw = row.get("confidence")
            confidence = float(confidence_raw) if isinstance(confidence_raw, (int, float)) else 0.5
            result.append(
                SemanticEvidence(
                    evidence_id=evidence_id,
                    concept=concept,
                    status=status,
                    confidence=confidence,
                    patch_id=str(row.get("patch_id")) if row.get("patch_id") is not None else None,
                    run_id=str(row.get("run_id")) if row.get("run_id") is not None else None,
                    prompt_version=str(row.get("prompt_version")) if row.get("prompt_version") is not None else None,
                    raw_label=str(row.get("raw_label")) if row.get("raw_label") is not None else None,
                    evidence_text=str(row.get("evidence_text")) if row.get("evidence_text") is not None else None,
                    location_region=(
                        str(row.get("location_region")) if row.get("location_region") is not None else None
                    ),
                    bbox=[float(x) for x in row.get("bbox")] if isinstance(row.get("bbox"), list) else None,
                    geometry_level=str(row.get("geometry_level")) if row.get("geometry_level") is not None else None,
                    evidence_scope=str(row.get("evidence_scope")) if row.get("evidence_scope") is not None else "patch",
                    spatial_verified=bool(row.get("spatial_verified", False)),
                    patch_bbox=(
                        [float(x) for x in row.get("patch_bbox")]
                        if isinstance(row.get("patch_bbox"), list)
                        else None
                    ),
                    model_version=str(row.get("model_version")) if row.get("model_version") is not None else None,
                    source=str(row.get("source")) if row.get("source") is not None else None,
                    clip_score=float(row["clip_score"]) if isinstance(row.get("clip_score"), (int, float)) else None,
                    mllm_score=float(row["mllm_score"]) if isinstance(row.get("mllm_score"), (int, float)) else None,
                    metadata_score=(
                        float(row["metadata_score"]) if isinstance(row.get("metadata_score"), (int, float)) else None
                    ),
                    quality_score=(
                        float(row["quality_score"]) if isinstance(row.get("quality_score"), (int, float)) else None
                    ),
                    fused_confidence=(
                        float(row["fused_confidence"])
                        if isinstance(row.get("fused_confidence"), (int, float))
                        else None
                    ),
                    concept_type=str(row.get("concept_type")) if row.get("concept_type") is not None else None,
                    concept_negative=bool(row.get("concept_negative")) if row.get("concept_negative") is not None else None,
                    evidence_type=str(row.get("evidence_type")) if row.get("evidence_type") is not None else None,
                    probe_score=float(row["probe_score"]) if isinstance(row.get("probe_score"), (int, float)) else None,
                    probe_model_version=str(row.get("probe_model_version")) if row.get("probe_model_version") is not None else None,
                    mllm_raw_status=str(row.get("mllm_raw_status")) if row.get("mllm_raw_status") is not None else None,
                    mllm_raw_confidence=(
                        float(row["mllm_raw_confidence"])
                        if isinstance(row.get("mllm_raw_confidence"), (int, float))
                        else None
                    ),
                    mllm_presence_score=(
                        float(row["mllm_presence_score"])
                        if isinstance(row.get("mllm_presence_score"), (int, float))
                        else None
                    ),
                )
            )
        return result

    @staticmethod
    def _parse_relation_rows(raw_rows: Any) -> list[RelationEvidence]:
        if not isinstance(raw_rows, list):
            return []
        result: list[RelationEvidence] = []
        seen: set[tuple[str, str, str, str]] = set()
        for row in raw_rows:
            if not isinstance(row, dict):
                continue
            source = row.get("source_concept")
            relation = row.get("relation")
            target = row.get("target_concept")
            status = row.get("status")
            if (
                not isinstance(source, str)
                or not isinstance(relation, str)
                or not isinstance(target, str)
                or not isinstance(status, str)
            ):
                continue
            key = (source, relation, target, status)
            if key in seen:
                continue
            seen.add(key)
            confidence_raw = row.get("confidence")
            confidence = float(confidence_raw) if isinstance(confidence_raw, (int, float)) else None
            result.append(
                RelationEvidence(
                    source_concept=source,
                    relation=relation,
                    target_concept=target,
                    confidence=confidence,
                    provenance=str(row.get("provenance")) if row.get("provenance") is not None else None,
                    status=status,
                    relation_id=str(row.get("relation_id")) if row.get("relation_id") is not None else None,
                    patch_id=str(row.get("patch_id")) if row.get("patch_id") is not None else None,
                    source_evidence_id=(
                        str(row.get("source_evidence_id")) if row.get("source_evidence_id") is not None else None
                    ),
                    target_evidence_id=(
                        str(row.get("target_evidence_id")) if row.get("target_evidence_id") is not None else None
                    ),
                    source=str(row.get("source")) if row.get("source") is not None else None,
                    evidence_text=str(row.get("evidence_text")) if row.get("evidence_text") is not None else None,
                    run_id=str(row.get("run_id")) if row.get("run_id") is not None else None,
                    model_version=str(row.get("model_version")) if row.get("model_version") is not None else None,
                    evidence_level=str(row.get("evidence_level")) if row.get("evidence_level") is not None else "semantic",
                    spatial_verified=bool(row.get("spatial_verified", False)),
                    relation_basis=str(row.get("relation_basis")) if row.get("relation_basis") is not None else "mllm_text",
                    geometry_level=str(row.get("geometry_level")) if row.get("geometry_level") is not None else "none",
                )
            )
        return result


    def get_patch_embeddings(self, patch_ids: list[str] | None = None) -> dict[str, list[float]]:
        if patch_ids is not None and not patch_ids:
            return {}
        query = """
        MATCH (p:Patch)
        WHERE p.embedding IS NOT NULL
          AND ($patch_ids IS NULL OR p.patch_id IN $patch_ids)
        RETURN p.patch_id AS patch_id, p.embedding AS embedding
        """
        params = {"patch_ids": patch_ids}
        with self._driver.session(database=self._database) as session:
            rows = list(session.run(query, params))
        return {
            str(row["patch_id"]): [float(x) for x in list(row["embedding"] or [])]
            for row in rows
            if row.get("patch_id") and row.get("embedding") is not None
        }

    def get_patches(self, patch_ids: list[str] | None = None, limit: int | None = None) -> list[CandidatePatch]:
        if patch_ids is not None and not patch_ids:
            return []
        query = """
        MATCH (p:Patch)
        WHERE ($patch_ids IS NULL OR p.patch_id IN $patch_ids)
        OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(e:SemanticEvidence)-[:OF_CONCEPT]->(c:Concept)
        WITH p, collect(DISTINCT {
            evidence_id: e.evidence_id,
            concept: c.name,
            status: e.status,
            confidence: e.confidence,
            patch_id: e.patch_id,
            run_id: e.run_id,
            prompt_version: e.prompt_version,
            raw_label: e.raw_label,
            evidence_text: e.evidence_text,
            location_region: e.location_region,
            bbox: e.bbox,
            geometry_level: e.geometry_level,
            evidence_scope: e.evidence_scope,
            spatial_verified: e.spatial_verified,
            patch_bbox: e.patch_bbox,
            model_version: e.model_version,
            source: e.source,
            clip_score: e.clip_score,
            mllm_score: e.mllm_score,
            metadata_score: e.metadata_score,
            quality_score: e.quality_score,
            fused_confidence: e.fused_confidence,
            evidence_type: e.evidence_type,
            probe_score: e.probe_score,
            probe_model_version: e.probe_model_version,
            mllm_raw_status: e.mllm_raw_status,
            mllm_raw_confidence: e.mllm_raw_confidence,
            mllm_presence_score: e.mllm_presence_score,
            concept_type: c.type,
            concept_negative: c.negative
        }) AS evidence_rows
        OPTIONAL MATCH (src2:SemanticEvidence)-[r2:EVIDENCE_RELATION {patch_id: p.patch_id}]->(dst2:SemanticEvidence)
        RETURN p.patch_id AS patch_id,
               p.image_uri AS image_uri,
               p.tensor_uri AS tensor_uri,
               p.metadata_json AS metadata_json,
               p.embedding AS embedding,
               evidence_rows,
               collect(DISTINCT {
                    relation_id: r2.relation_id,
                    patch_id: r2.patch_id,
                    source_concept: r2.source_concept,
                    relation: r2.relation,
                    target_concept: r2.target_concept,
                    confidence: r2.confidence,
                    provenance: r2.provenance,
                    status: r2.status,
                    source_evidence_id: r2.source_evidence_id,
                    target_evidence_id: r2.target_evidence_id,
                    source: r2.source,
                    evidence_text: r2.evidence_text,
                    run_id: r2.run_id,
                    model_version: r2.model_version,
                    evidence_level: r2.evidence_level,
                    spatial_verified: r2.spatial_verified,
                    relation_basis: r2.relation_basis,
                    geometry_level: r2.geometry_level
               }) AS relation_rows,
               NULL AS vector_score
        ORDER BY p.patch_id
        """
        if limit is not None and limit > 0:
            query = query + " LIMIT $limit"
        params = {"patch_ids": patch_ids, "limit": int(limit or 0)}
        return self._run_candidate_query(query, params)

    def graph_summary(self) -> dict[str, object]:
        with self._driver.session(database=self._database) as session:
            label_rows = list(
                session.run(
                    """
                    MATCH (n)
                    UNWIND labels(n) AS label
                    RETURN label, count(*) AS count
                    ORDER BY count DESC, label
                    """
                )
            )
            relation_rows = list(
                session.run(
                    """
                    MATCH ()-[r]->()
                    RETURN type(r) AS type, count(*) AS count
                    ORDER BY count DESC, type
                    """
                )
            )
            status_rows = list(
                session.run(
                    """
                    MATCH (e:SemanticEvidence)
                    RETURN coalesce(e.status, 'unknown') AS status, count(*) AS count
                    ORDER BY count DESC, status
                    """
                )
            )
            source_rows = list(
                session.run(
                    """
                    MATCH (e:SemanticEvidence)
                    RETURN coalesce(e.source, 'unknown') AS source, count(*) AS count
                    ORDER BY count DESC, source
                    LIMIT 30
                    """
                )
            )
            top_concept_rows = list(
                session.run(
                    """
                    MATCH (e:SemanticEvidence)-[:OF_CONCEPT]->(c:Concept)
                    RETURN c.name AS concept, coalesce(e.status, 'unknown') AS status, count(*) AS count
                    ORDER BY count DESC, concept
                    LIMIT 50
                    """
                )
            )
            patch_row = session.run(
                """
                MATCH (p:Patch)
                OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(e:SemanticEvidence)
                WITH p,
                     count(e) AS evidence_count,
                     sum(CASE WHEN e.status = 'present' THEN 1 ELSE 0 END) AS present_count,
                     sum(CASE WHEN e.status = 'uncertain' THEN 1 ELSE 0 END) AS uncertain_count,
                     sum(CASE WHEN e.status = 'absent' THEN 1 ELSE 0 END) AS absent_count
                WITH p, evidence_count, present_count, uncertain_count, absent_count
                ORDER BY present_count ASC, p.patch_id ASC
                WITH collect({
                    patch_id: p.patch_id,
                    evidence_count: evidence_count,
                    present_count: present_count,
                    uncertain_count: uncertain_count,
                    absent_count: absent_count
                })[0..20] AS sample_patches,
                count(p) AS patch_count,
                sum(CASE WHEN present_count = 0 THEN 1 ELSE 0 END) AS zero_present_patch_count
                RETURN patch_count, zero_present_patch_count, sample_patches
                """
            ).single()
            duplicate_rows = list(
                session.run(
                    """
                    MATCH (p:Patch)-[:HAS_EVIDENCE]->(e:SemanticEvidence)-[:OF_CONCEPT]->(c:Concept)
                    WITH p.patch_id AS patch_id, c.name AS concept, count(*) AS count
                    WHERE count > 1
                    RETURN patch_id, concept, count
                    ORDER BY count DESC, patch_id, concept
                    LIMIT 20
                    """
                )
            )
        return {
            "label_counts": {str(row["label"]): int(row["count"] or 0) for row in label_rows},
            "relationship_counts": {str(row["type"]): int(row["count"] or 0) for row in relation_rows},
            "evidence_status_counts": {str(row["status"]): int(row["count"] or 0) for row in status_rows},
            "evidence_source_counts": {str(row["source"]): int(row["count"] or 0) for row in source_rows},
            "patch_count": int(patch_row["patch_count"] or 0) if patch_row is not None else 0,
            "zero_present_patch_count": (
                int(patch_row["zero_present_patch_count"] or 0) if patch_row is not None else 0
            ),
            "sample_patches": list(patch_row["sample_patches"] or []) if patch_row is not None else [],
            "top_concepts": [
                {
                    "concept": str(row["concept"]),
                    "status": str(row["status"]),
                    "count": int(row["count"] or 0),
                }
                for row in top_concept_rows
            ],
            "duplicate_concept_evidence": [
                {
                    "patch_id": str(row["patch_id"]),
                    "concept": str(row["concept"]),
                    "count": int(row["count"] or 0),
                }
                for row in duplicate_rows
            ],
        }

    def delete_patch(self, patch_id: str, delete_orphan_concepts: bool = True) -> dict[str, object]:
        query = """
        OPTIONAL MATCH (p:Patch {patch_id: $patch_id})
        WITH p, CASE WHEN p IS NULL THEN false ELSE true END AS patch_exists
        OPTIONAL MATCH (p)-[:HAS_EVIDENCE]->(e:SemanticEvidence)
        WITH p, patch_exists, collect(DISTINCT e) AS evidence_nodes
        OPTIONAL MATCH ()-[r:EVIDENCE_RELATION {patch_id: $patch_id}]->()
        WITH p, patch_exists, evidence_nodes, collect(r) AS rel_edges
        FOREACH (edge IN rel_edges | DELETE edge)
        WITH p, patch_exists, evidence_nodes, size(rel_edges) AS relation_edges_deleted
        FOREACH (ev IN evidence_nodes | DETACH DELETE ev)
        WITH p, patch_exists, relation_edges_deleted, size(evidence_nodes) AS evidence_deleted
        FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END | DETACH DELETE p)
        WITH patch_exists, relation_edges_deleted, evidence_deleted
        OPTIONAL MATCH (c:Concept)
        WHERE $delete_orphan_concepts = true AND NOT EXISTS { MATCH (:SemanticEvidence)-[:OF_CONCEPT]->(c) }
        WITH patch_exists, relation_edges_deleted, evidence_deleted, collect(c) AS orphan_concepts
        FOREACH (c IN orphan_concepts | DETACH DELETE c)
        RETURN patch_exists, relation_edges_deleted, evidence_deleted, size(orphan_concepts) AS concepts_deleted
        """
        with self._driver.session(database=self._database) as session:
            row = session.run(
                query,
                {"patch_id": patch_id, "delete_orphan_concepts": delete_orphan_concepts},
            ).single()
        if row is None:
            return {
                "patch_deleted": False,
                "relations_deleted": 0,
                "evidence_deleted": 0,
                "concepts_deleted": 0,
            }
        return {
            "patch_deleted": bool(row.get("patch_exists")),
            "relations_deleted": int(row.get("relation_edges_deleted") or 0),
            "evidence_deleted": int(row.get("evidence_deleted") or 0),
            "concepts_deleted": int(row.get("concepts_deleted") or 0),
        }

    def purge_all(self) -> dict[str, object]:
        with self._driver.session(database=self._database) as session:
            nodes_before_row = session.run("MATCH (n) RETURN count(n) AS cnt").single()
            rels_before_row = session.run("MATCH ()-[r]->() RETURN count(r) AS cnt").single()
            nodes_before = int(nodes_before_row["cnt"]) if nodes_before_row is not None else 0
            relations_before = int(rels_before_row["cnt"]) if rels_before_row is not None else 0

            session.run("MATCH (n) DETACH DELETE n")

            nodes_after_row = session.run("MATCH (n) RETURN count(n) AS cnt").single()
            rels_after_row = session.run("MATCH ()-[r]->() RETURN count(r) AS cnt").single()
            nodes_after = int(nodes_after_row["cnt"]) if nodes_after_row is not None else 0
            relations_after = int(rels_after_row["cnt"]) if rels_after_row is not None else 0
        return {
            "nodes_deleted": max(0, nodes_before - nodes_after),
            "relationships_deleted": max(0, relations_before - relations_after),
            "nodes_remaining": nodes_after,
            "relationships_remaining": relations_after,
        }

    def close(self) -> None:
        self._driver.close()
