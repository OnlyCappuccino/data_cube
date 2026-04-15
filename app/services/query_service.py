from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.graph.base import GraphRepository
from app.services.model_gateway_client import ModelGateway
from app.services.vector_math import cosine_similarity


class QueryService:
    def __init__(
        self,
        graph_repository: GraphRepository,
        model_gateway: ModelGateway,
        prefetch_limit: int = 200,
    ) -> None:
        self.graph_repository = graph_repository
        self.model_gateway = model_gateway
        self.prefetch_limit = prefetch_limit

    def process_query(
        self,
        query_text: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = self.model_gateway.decompose_task(query_text)
        known_atoms = self.graph_repository.get_known_atoms()

        aligned_required = [atom for atom in spec.required_atoms if atom in known_atoms]
        unmatched_required = [atom for atom in spec.required_atoms if atom not in known_atoms]

        aligned_excluded = [atom for atom in spec.excluded_atoms if atom in known_atoms]
        unmatched_excluded = [atom for atom in spec.excluded_atoms if atom not in known_atoms]

        query_embedding = self.model_gateway.embed_text(query_text)
        candidate_limit = max(top_k * 5, top_k)
        candidates = self.graph_repository.query_candidates(
            required_atoms=aligned_required,
            excluded_atoms=aligned_excluded,
            query_embedding=query_embedding,
            prefetch_limit=self.prefetch_limit,
            limit=candidate_limit,
            filters=filters,
        )

        reranked: list[dict[str, Any]] = []
        for candidate in candidates:
            clip_score = cosine_similarity(query_embedding, candidate.embedding)
            vector_score = candidate.vector_score if candidate.vector_score is not None else clip_score
            final_score = (0.7 * clip_score) + (0.3 * vector_score)
            reranked.append(
                {
                    "patch_id": candidate.patch_id,
                    "image_uri": candidate.image_uri,
                    "tensor_uri": candidate.tensor_uri,
                    "metadata": candidate.metadata,
                    "atoms": candidate.atoms,
                    "score": final_score,
                    "clip_score": clip_score,
                    "vector_score": vector_score,
                    "explanation": {
                        "matched_required_atoms": [
                            atom for atom in aligned_required if atom in set(candidate.atoms)
                        ],
                        "excluded_atoms_checked": aligned_excluded,
                    },
                }
            )

        reranked.sort(key=lambda item: item["score"], reverse=True)
        top_results = reranked[:top_k]

        return {
            "query_text": query_text,
            "task_spec": asdict(spec),
            "aligned_atoms": {
                "required": aligned_required,
                "excluded": aligned_excluded,
            },
            "unmatched_atoms": {
                "required": unmatched_required,
                "excluded": unmatched_excluded,
            },
            "results": top_results,
            "candidate_count": len(candidates),
        }

