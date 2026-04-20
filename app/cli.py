from __future__ import annotations

import json

import httpx
import typer

app = typer.Typer(help="Semantic Data Cube CLI")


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


if __name__ == "__main__":
    app()
