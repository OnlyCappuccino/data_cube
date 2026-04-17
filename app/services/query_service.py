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
        atom_similarity_top_k: int = 3,
        atom_similarity_threshold: float = 0.2,
    ) -> None:
        self.graph_repository = graph_repository
        self.model_gateway = model_gateway
        self.prefetch_limit = prefetch_limit
        self.atom_similarity_top_k = atom_similarity_top_k
        self.atom_similarity_threshold = atom_similarity_threshold

    def _align_terms(
        self,
        terms: list[str],
        known_atoms: set[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        aligned: list[dict[str, Any]] = []
        unmatched: list[str] = []

        for term in terms:
            term_embedding = self.model_gateway.embed_text(term)
            matches = self.graph_repository.search_similar_atoms(
                query_embedding=term_embedding,
                limit=self.atom_similarity_top_k,
                min_score=self.atom_similarity_threshold,
            )
            if not matches and term in known_atoms:
                aligned.append(
                    {
                        "query_atom": term,
                        "matches": [{"atom_name": term, "score": 1.0}],
                    }
                )
                continue
            if not matches:
                unmatched.append(term)
                continue
            aligned.append(
                {
                    "query_atom": term,
                    "matches": [
                        {"atom_name": match.atom_name, "score": match.score}
                        for match in matches
                    ],
                }
            )
        return aligned, unmatched

    def process_query(
        self,
        query_text: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = self.model_gateway.decompose_task(query_text)
        known_atoms = self.graph_repository.get_known_atoms()

        aligned_required, unmatched_required = self._align_terms(spec.required_atoms, known_atoms)
        aligned_excluded, unmatched_excluded = self._align_terms(spec.excluded_atoms, known_atoms)

        query_embedding = self.model_gateway.embed_text(query_text)
        candidate_limit = max(top_k * 5, top_k)
        required_atom_groups = [
            [match["atom_name"] for match in alignment["matches"]]
            for alignment in aligned_required
            if alignment["matches"]
        ]
        excluded_atom_groups = [
            [match["atom_name"] for match in alignment["matches"]]
            for alignment in aligned_excluded
            if alignment["matches"]
        ]
        candidates = self.graph_repository.query_candidates(
            required_atom_groups=required_atom_groups,
            excluded_atom_groups=excluded_atom_groups,
            query_embedding=query_embedding,
            prefetch_limit=self.prefetch_limit,
            limit=candidate_limit,
            filters=filters,
        )

        reranked: list[dict[str, Any]] = []
        for candidate in candidates:
            candidate_atom_set = set(candidate.atoms)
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
                            {
                                "query_atom": alignment["query_atom"],
                                "matched_atoms": [
                                    match["atom_name"]
                                    for match in alignment["matches"]
                                    if match["atom_name"] in candidate_atom_set
                                ],
                            }
                            for alignment in aligned_required
                            if any(
                                match["atom_name"] in candidate_atom_set
                                for match in alignment["matches"]
                            )
                        ],
                        "excluded_atoms_checked": [
                            {
                                "query_atom": alignment["query_atom"],
                                "matched_atoms": [
                                    match["atom_name"]
                                    for match in alignment["matches"]
                                ],
                            }
                            for alignment in aligned_excluded
                        ],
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
