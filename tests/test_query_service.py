from app.domain import PatchRecord, TaskSpec
from app.graph.inmemory_repo import InMemoryGraphRepository
from app.services.query_service import QueryService
from app.services.stub_models import clip_embed_image, clip_embed_text


class RecordingSemanticModelGateway:
    def __init__(self) -> None:
        self.embed_text_inputs: list[str] = []

    def decompose_task(self, text: str) -> TaskSpec:
        del text
        return TaskSpec(
            required_atoms=["inundation", "residences"],
            excluded_atoms=["cloud"],
            reasoning={},
        )

    def extract_atomic_semantics(self, image_uri: str, metadata: dict):
        del image_uri
        del metadata
        return []

    def embed_image(self, image_uri: str):
        return clip_embed_image(image_uri)

    def embed_text(self, text: str):
        self.embed_text_inputs.append(text)
        alias_map = {
            "inundation": "water_body",
            "residences": "building",
        }
        return clip_embed_text(alias_map.get(text, text))


def test_query_service_aligns_semantic_terms_via_clip_text_embeddings():
    repo = InMemoryGraphRepository()
    repo.upsert_patch(
        PatchRecord(
            patch_id="p1",
            image_uri="/img/flood_building.png",
            tensor_uri="/tensor/p1.zarr",
            metadata={},
            embedding=clip_embed_image("/img/flood_building.png"),
            atoms=["water_body", "building"],
            atom_embeddings={
                "water_body": clip_embed_text("water_body"),
                "building": clip_embed_text("building"),
            },
        )
    )
    repo.upsert_patch(
        PatchRecord(
            patch_id="p2",
            image_uri="/img/cloud_building.png",
            tensor_uri="/tensor/p2.zarr",
            metadata={},
            embedding=clip_embed_image("/img/cloud_building.png"),
            atoms=["building", "cloud"],
            atom_embeddings={
                "building": clip_embed_text("building"),
                "cloud": clip_embed_text("cloud"),
            },
        )
    )

    gateway = RecordingSemanticModelGateway()
    service = QueryService(
        graph_repository=repo,
        model_gateway=gateway,
        atom_similarity_top_k=1,
        atom_similarity_threshold=0.8,
    )
    result = service.process_query("inundation over residences", top_k=5, filters={})

    assert "inundation over residences" in gateway.embed_text_inputs
    assert "inundation" in gateway.embed_text_inputs
    assert "residences" in gateway.embed_text_inputs
    assert result["aligned_atoms"]["required"] == [
        {
            "query_atom": "inundation",
            "matches": [{"atom_name": "water_body", "score": 1.0}],
        },
        {
            "query_atom": "residences",
            "matches": [{"atom_name": "building", "score": 1.0}],
        },
    ]
    assert result["aligned_atoms"]["excluded"] == [
        {
            "query_atom": "cloud",
            "matches": [{"atom_name": "cloud", "score": 1.0}],
        }
    ]
    assert result["unmatched_atoms"]["required"] == []
    assert result["results"][0]["patch_id"] == "p1"
    assert result["results"][0]["explanation"]["matched_required_atoms"] == [
        {"query_atom": "inundation", "matched_atoms": ["water_body"]},
        {"query_atom": "residences", "matched_atoms": ["building"]},
    ]
