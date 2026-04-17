from app.services.stub_models import clip_embed_text, decompose_task_heuristic


def test_decompose_flood_building_with_exclusions():
    spec = decompose_task_heuristic("城市内涝水淹建筑，去除云层阴影")
    assert "water_body" in spec.required_atoms
    assert "building" in spec.required_atoms
    assert "cloud" in spec.excluded_atoms
    assert "shadow" in spec.excluded_atoms


def test_clip_embedding_has_fixed_dimension():
    vec = clip_embed_text("water_body")
    assert len(vec) == 512
    assert vec == clip_embed_text("water_body")


def test_clip_embedding_is_stable_for_semantic_atom_terms():
    water_vec = clip_embed_text("water_body")
    flood_vec = clip_embed_text("flood")
    assert len(water_vec) == 512
    assert len(flood_vec) == 512
    assert water_vec != flood_vec
