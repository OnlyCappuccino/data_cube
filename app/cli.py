from __future__ import annotations

import json

import httpx
import typer

app = typer.Typer(help="Semantic Data Cube CLI")


def _resolve_local_ontology_path(path: str) -> str:
    from pathlib import Path

    ontology_path = Path(path)
    if not ontology_path.exists() and str(path).startswith("/app/"):
        local_ontology_path = Path.cwd() / str(path).removeprefix("/app/")
        if local_ontology_path.exists():
            ontology_path = local_ontology_path
    return str(ontology_path)


def _client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)


def _print_query_summary(payload: dict) -> None:
    result = payload.get("result")
    if not isinstance(result, dict):
        return
    rows = result.get("results")
    if not isinstance(rows, list) or not rows:
        typer.echo("结果摘要: 无命中 patch")
        return
    typer.echo(f"结果摘要: 命中 {len(rows)} 个 patch")
    for row in rows[:5]:
        patch_id = row.get("patch_id", "-")
        score = row.get("score")
        score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "-"
        concepts: list[str] = []
        for group in row.get("matched_concepts", []) if isinstance(row.get("matched_concepts"), list) else []:
            for item in group.get("matched_concepts", []) if isinstance(group, dict) else []:
                concept = item.get("concept")
                if isinstance(concept, str):
                    concepts.append(concept)
        relation_count = len(row.get("relation_evidence", [])) if isinstance(row.get("relation_evidence"), list) else 0
        typer.echo(f"- {patch_id} | score={score_text} | concepts={','.join(sorted(set(concepts))) or '-'} | relations={relation_count}")


@app.command("ingest")
def ingest(
    manifest: str = typer.Option(..., help="Manifest JSON path."),
    api_url: str = typer.Option("http://localhost:8000", help="API base URL."),
) -> None:
    with _client(api_url) as client:
        resp = client.post("/v1/ingest", json={"manifest_path": manifest})
        resp.raise_for_status()
    typer.echo(json.dumps(resp.json(), ensure_ascii=False, indent=2))


@app.command("ingest-status")
def ingest_status(
    job_id: str = typer.Argument(...),
    api_url: str = typer.Option("http://localhost:8000", help="API base URL."),
) -> None:
    with _client(api_url) as client:
        resp = client.get(f"/v1/ingest/{job_id}")
        resp.raise_for_status()
    typer.echo(json.dumps(resp.json(), ensure_ascii=False, indent=2))


@app.command("query")
def query(
    text: str = typer.Option(..., help="Natural language task."),
    top_k: int = typer.Option(10, min=1, max=100),
    api_url: str = typer.Option("http://localhost:8000", help="API base URL."),
) -> None:
    with _client(api_url) as client:
        resp = client.post("/v1/query", json={"query_text": text, "top_k": top_k})
        resp.raise_for_status()
    typer.echo(json.dumps(resp.json(), ensure_ascii=False, indent=2))


@app.command("query-status")
def query_status(
    request_id: str = typer.Argument(...),
    api_url: str = typer.Option("http://localhost:8000", help="API base URL."),
) -> None:
    with _client(api_url) as client:
        resp = client.get(f"/v1/query/{request_id}")
        resp.raise_for_status()
    payload = resp.json()
    _print_query_summary(payload)
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("cube-window")
def cube_window(
    x_min: int = typer.Option(...),
    y_min: int = typer.Option(...),
    x_max: int = typer.Option(...),
    y_max: int = typer.Option(...),
    time_start: str | None = typer.Option(None),
    time_end: str | None = typer.Option(None),
    channels: str | None = typer.Option(None, help="Comma-separated channel indices."),
    api_url: str = typer.Option("http://localhost:8000", help="API base URL."),
) -> None:
    params: dict[str, str | int] = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
        "fmt": "json",
    }
    if time_start:
        params["time_start"] = time_start
    if time_end:
        params["time_end"] = time_end
    if channels:
        params["channels"] = channels

    with _client(api_url) as client:
        resp = client.get("/v1/cube/window", params=params)
        resp.raise_for_status()
    typer.echo(json.dumps(resp.json(), ensure_ascii=False, indent=2))


@app.command("cube-window-geo")
def cube_window_geo(
    bbox: str = typer.Option(..., help="minx,miny,maxx,maxy"),
    crs: str = typer.Option("EPSG:4326"),
    out_width: int = typer.Option(256, min=1, max=4096),
    out_height: int = typer.Option(256, min=1, max=4096),
    time_start: str | None = typer.Option(None),
    time_end: str | None = typer.Option(None),
    channels: str | None = typer.Option(None, help="Comma-separated channel indices."),
    api_url: str = typer.Option("http://localhost:8000", help="API base URL."),
) -> None:
    params: dict[str, str | int] = {
        "bbox": bbox,
        "crs": crs,
        "out_width": out_width,
        "out_height": out_height,
        "fmt": "json",
    }
    if time_start:
        params["time_start"] = time_start
    if time_end:
        params["time_end"] = time_end
    if channels:
        params["channels"] = channels

    with _client(api_url) as client:
        resp = client.get("/v1/cube/window-geo", params=params)
        resp.raise_for_status()
    typer.echo(json.dumps(resp.json(), ensure_ascii=False, indent=2))




@app.command("cnn-probe-train")
def cnn_probe_train(
    labels_csv: str = typer.Option(..., help="CSV with patch_id and multilabel concept columns."),
    output_model: str = typer.Option("./runtime/multilabel_cnn_probe.pt", help="Output PyTorch checkpoint."),
    arch: str = typer.Option("efficientnet_b3", help="efficientnet_b3 | efficientnet_b0 | convnext_tiny | resnet50"),
    epochs: int = typer.Option(12, min=1),
    batch_size: int = typer.Option(16, min=1),
    learning_rate: float = typer.Option(1e-4),
    image_size: int = typer.Option(300, min=64),
    pretrained: bool = typer.Option(True, help="Use ImageNet pretrained weights if available."),
    image_column: str | None = typer.Option(None, help="Optional image path column in labels CSV."),
    group_column: str | None = typer.Option(None, help="Optional group column for spatial/tile split."),
    device: str = typer.Option("auto", help="auto | cpu | cuda"),
    concepts: str | None = typer.Option(None, help="Comma-separated concept subset to train, e.g. building,road,water_body."),
) -> None:
    """Train the paper-ready patch-level multilabel CNN probe.

    This is the recommended evidence provider for the final paper version. It trains a
    pretrained CNN with a sigmoid multilabel head and saves a checkpoint used by
    cnn-probe-apply and by the worker.
    """
    from app.config import get_settings
    from app.graph.factory import create_graph_repository
    from app.services.multilabel_cnn_probe import (
        MultiLabelCnnTrainConfig,
        read_multilabel_examples,
        train_multilabel_cnn_probe,
    )
    from app.services.ontology import load_ontology
    from app.services.semantic_graph import normalize_token

    import csv
    from pathlib import Path

    settings = get_settings()
    ontology = load_ontology(_resolve_local_ontology_path(settings.ontology_path))
    label_columns = ontology.probe_label_columns
    if concepts:
        requested = [c.strip() for c in concepts.split(",") if c.strip()]
        normalized_requested = []
        for concept in requested:
            normalized = normalize_token(concept)
            if normalized not in label_columns:
                raise typer.BadParameter(f"Unknown probe concept '{concept}'. Known concepts: {sorted(label_columns)}")
            normalized_requested.append(normalized)
        label_columns = {concept: label_columns[concept] for concept in normalized_requested}

    with Path(labels_csv).open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        fields = set(reader.fieldnames or [])
        candidate_image_columns = [image_column] if image_column else ["image_uri", "image_path", "path", "file", "filename"]
        csv_has_image_column = any(col in fields for col in candidate_image_columns if col)
        patch_ids = [str(row.get("patch_id") or "").strip() for row in reader if str(row.get("patch_id") or "").strip()]

    image_lookup = {}
    if not csv_has_image_column:
        graph = create_graph_repository(settings)
        try:
            image_lookup = {p.patch_id: p.image_uri for p in graph.get_patches(patch_ids=patch_ids)}
        finally:
            graph.close()
    examples = read_multilabel_examples(
        labels_csv,
        concept_label_columns=label_columns,
        image_lookup=image_lookup,
        image_column=image_column,
        group_column=group_column,
    )
    concepts = sorted(label_columns.keys())
    cfg = MultiLabelCnnTrainConfig(
        arch=arch,
        image_size=image_size,
        pretrained=pretrained,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        val_ratio=settings.multilabel_cnn_val_ratio,
        num_workers=settings.multilabel_cnn_num_workers,
        threshold_present=settings.concept_probe_present_threshold,
        threshold_absent=settings.concept_probe_absent_threshold,
        freeze_backbone_epochs=settings.multilabel_cnn_freeze_backbone_epochs,
    )

    def _print_progress(event: dict[str, object]) -> None:
        if event.get("event") == "start":
            typer.echo(
                (
                    "cnn-probe-train started: "
                    f"arch={event.get('arch')} device={event.get('device')} "
                    f"epochs={event.get('epochs')} batch_size={event.get('batch_size')} "
                    f"train={event.get('train_count')} val={event.get('val_count')} "
                    f"num_workers={event.get('num_workers')}"
                ),
                err=True,
            )
            return
        if event.get("event") == "epoch":
            val = event.get("val")
            micro_accuracy = val.get("micro_accuracy") if isinstance(val, dict) else None
            typer.echo(
                (
                    f"epoch {event.get('epoch')}: "
                    f"train_loss={float(event.get('train_loss') or 0.0):.4f} "
                    f"val_micro_accuracy={float(micro_accuracy or 0.0):.4f}"
                ),
                err=True,
            )
            return
        if event.get("event") == "saved":
            typer.echo(f"saved model: {event.get('saved_to')}", err=True)

    summary = train_multilabel_cnn_probe(examples, concepts, output_model, config=cfg, device=device, progress_callback=_print_progress)
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("cnn-probe-eval")
def cnn_probe_eval(
    model_path: str = typer.Option("./runtime/multilabel_cnn_probe.pt", help="Trained CNN probe checkpoint."),
    labels_csv: str = typer.Option(..., help="Evaluation labels CSV."),
    image_column: str | None = typer.Option(None),
    group_column: str | None = typer.Option(None),
    device: str = typer.Option("auto"),
) -> None:
    """Evaluate a trained multilabel CNN probe on a label CSV."""
    import csv
    from pathlib import Path
    from app.config import get_settings
    from app.graph.factory import create_graph_repository
    from app.services.multilabel_cnn_probe import evaluate_multilabel_cnn_probe, read_multilabel_examples
    from app.services.ontology import load_ontology

    settings = get_settings()
    ontology = load_ontology(_resolve_local_ontology_path(settings.ontology_path))
    patch_ids: list[str] = []
    with Path(labels_csv).open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        fields = set(reader.fieldnames or [])
        candidate_image_columns = [image_column] if image_column else ["image_uri", "image_path", "path", "file", "filename"]
        csv_has_image_column = any(col in fields for col in candidate_image_columns if col)
        for row in reader:
            patch_id = str(row.get("patch_id") or "").strip()
            if patch_id:
                patch_ids.append(patch_id)
    image_lookup = {}
    if not csv_has_image_column:
        graph = create_graph_repository(settings)
        try:
            image_lookup = {p.patch_id: p.image_uri for p in graph.get_patches(patch_ids=patch_ids)}
        finally:
            graph.close()
    examples = read_multilabel_examples(
        labels_csv,
        concept_label_columns=ontology.probe_label_columns,
        image_lookup=image_lookup,
        image_column=image_column,
        group_column=group_column,
    )
    metrics = evaluate_multilabel_cnn_probe(model_path, examples, device=device)
    typer.echo(json.dumps(metrics, ensure_ascii=False, indent=2))


@app.command("cnn-probe-apply")
def cnn_probe_apply(
    model_path: str = typer.Option("./runtime/multilabel_cnn_probe.pt", help="Trained multilabel CNN probe checkpoint."),
    patch_ids_csv: str | None = typer.Option(None, help="Optional CSV with patch_id column. If omitted, applies to all graph patches."),
    limit: int = typer.Option(0, help="Optional max patches to update; 0 means no limit."),
    device: str = typer.Option("auto"),
) -> None:
    """Rebuild graph SemanticEvidence using the multilabel CNN probe.

    This is the main command after training: ingest patches once, train the CNN probe,
    then apply the probe to rewrite SemanticEvidence without rewriting the Zarr cube.
    """
    import csv
    from pathlib import Path
    from app.config import get_settings
    from app.domain import PatchRecord
    from app.graph.factory import create_graph_repository
    from app.services.model_gateway_client import HttpModelGatewayClient, LocalModelGatewayClient
    from app.services.multilabel_cnn_probe import load_multilabel_cnn_probe
    from app.services.ontology import load_ontology
    from app.services.semantic_evidence_builder import SemanticEvidenceBuilder

    settings = get_settings()
    patch_ids = None
    if patch_ids_csv:
        with Path(patch_ids_csv).open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            patch_ids = [str(row.get("patch_id") or "").strip() for row in reader]
            patch_ids = [pid for pid in patch_ids if pid]
    ontology = load_ontology(_resolve_local_ontology_path(settings.ontology_path))
    graph = create_graph_repository(settings)
    model_gateway = LocalModelGatewayClient() if settings.model_gateway_mode.lower() == "local" else HttpModelGatewayClient(settings.model_gateway_url)
    cnn_bank = load_multilabel_cnn_probe(model_path, device=device)
    if cnn_bank is None:
        raise typer.BadParameter(f"CNN probe model not found: {model_path}")
    builder = SemanticEvidenceBuilder(
        ontology=ontology,
        model_gateway=model_gateway,
        candidate_top_m=settings.evidence_candidate_top_m,
        present_threshold=settings.evidence_present_threshold,
        absent_threshold=settings.evidence_absent_threshold,
        relation_accept_threshold=settings.relation_accept_threshold,
        relation_uncertain_threshold=settings.relation_uncertain_threshold,
        relation_strong_threshold=settings.relation_strong_threshold,
        use_label_metadata_for_evidence=False,
        concept_probe_bank=None,
        multilabel_cnn_probe_bank=cnn_bank,
        enable_mllm_evidence=False,
        enable_clip_evidence=settings.clip_evidence_enabled,
    )
    try:
        candidates = graph.get_patches(patch_ids=patch_ids, limit=(limit if limit > 0 else None))
        updated = 0
        failures: list[dict[str, str]] = []
        for candidate in candidates:
            try:
                evidence = builder.build(candidate.image_uri, candidate.metadata, patch_id=candidate.patch_id)
                record = PatchRecord(
                    patch_id=candidate.patch_id,
                    image_uri=candidate.image_uri,
                    tensor_uri=candidate.tensor_uri,
                    metadata=candidate.metadata,
                    embedding=evidence.image_embedding,
                    semantic_evidence=evidence.semantic_evidence,
                    relation_evidence=evidence.relation_evidence,
                    concept_embeddings={concept: builder._concept_embedding(concept) for concept in evidence.candidate_concepts},
                    unresolved_terms=evidence.unresolved_terms,
                )
                graph.upsert_patch(record)
                updated += 1
            except Exception as exc:
                failures.append({"patch_id": candidate.patch_id, "error": str(exc)})
        typer.echo(json.dumps({"updated": updated, "failures": failures[:50], "failure_count": len(failures)}, ensure_ascii=False, indent=2))
    finally:
        graph.close()


@app.command("eval-results")
def eval_results(
    labels_csv: str = typer.Option(..., help="Official weak or visual gold label CSV."),
    results_csv: str = typer.Option(..., help="CSV with query_id,method,rank,patch_id."),
    positive_column: str = typer.Option("is_flooded_building", help="Positive relevance column."),
    hard_negative_column: str = typer.Option("hard_negative_type"),
    output_json: str | None = typer.Option(None),
) -> None:
    """Evaluate retrieval result CSV for paper tables."""
    from app.experiments.retrieval_eval import evaluate_retrieval_results
    metrics = evaluate_retrieval_results(
        labels_csv=labels_csv,
        results_csv=results_csv,
        positive_column=positive_column,
        hard_negative_column=hard_negative_column,
    )
    if output_json:
        from pathlib import Path
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
