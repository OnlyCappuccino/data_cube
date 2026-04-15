from app.domain import PatchRecord, TaskSpec
from app.graph.inmemory_repo import InMemoryGraphRepository
from app.services.query_service import QueryService
from app.services.stub_models import clip_embed_image, clip_embed_text


class DummyModelGateway:
    def decompose_task(self, text: str) -> TaskSpec:
        del text
        return TaskSpec(
            required_atoms=["water_body", "building", "airport"],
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
        return clip_embed_text(text)


def test_query_service_reports_unmatched_terms_and_filters_candidates():
    repo = InMemoryGraphRepository()
    repo.upsert_patch(
        PatchRecord(
            patch_id="p1",
            image_uri="/img/flood_building.png",
            tensor_uri="/tensor/p1.zarr",
            metadata={},
            embedding=clip_embed_image("/img/flood_building.png"),
            atoms=["water_body", "building"],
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
        )
    )

    service = QueryService(graph_repository=repo, model_gateway=DummyModelGateway())
    result = service.process_query("flooded buildings", top_k=5, filters={})

    assert result["unmatched_atoms"]["required"] == ["airport"]
    assert len(result["results"]) == 1
    assert result["results"][0]["patch_id"] == "p1"

