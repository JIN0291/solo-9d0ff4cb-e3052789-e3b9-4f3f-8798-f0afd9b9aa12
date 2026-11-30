"""Streaming (NDJSON) mode for /predict.

Covers: opt-in negotiation, completion-order delivery under slow loads, the
two-rows-in-flight window, per-row load failures, summary counts, and client
disconnect cleanup (leases returned, shared loads keep serving others).
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import uvicorn

from app.main import create_app
from tests.conftest import FEATURES, FEATURES_B, FEATURES_C


def item(adapter, features=FEATURES, external_id=None):
    return {"adapter": adapter, "features": features, "external_id": external_id}


def parse_lines(resp) -> list[dict]:
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


ROWS = [
    ("finance", FEATURES, "row-0"),
    ("logistics", FEATURES_B, "row-1"),
    ("support", FEATURES_C, "row-2"),
    ("risk", FEATURES, "row-3"),
]


def test_stream_opt_in_via_accept_header_and_completion_order(make_client):
    """A slow cold load must not hold back a row whose adapter is resident."""
    client = make_client(capacity=2, load_delay_ms=300)
    # Pre-warm "finance" so row 1 completes while row 0 is still loading.
    warm = client.post("/predict", json={"items": [item("finance")]})
    assert warm.status_code == 200

    items = [
        item("risk", FEATURES, "row-0"),
        item("finance", FEATURES_B, "row-1"),
        item("support", FEATURES_C, "row-2"),
    ]
    resp = client.post(
        "/predict",
        json={"items": items, "return_probabilities": True},
        headers={"Accept": "application/x-ndjson"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/x-ndjson")
    assert resp.headers["x-batch-id"]

    lines = parse_lines(resp)
    assert [line["type"] for line in lines] == ["result", "result", "result", "summary"]
    # Row 1 (warm adapter) finishes before row 0 (cold 300ms load).
    assert [line["index"] for line in lines[:3]] == [1, 0, 2]
    assert [line["external_id"] for line in lines[:3]] == ["row-1", "row-0", "row-2"]

    # Result lines carry the same fields as the JSON-mode PredictResult.
    json_mode = client.post(
        "/predict",
        json={"items": items, "return_probabilities": True},
    ).json()
    by_index = {line["index"]: line for line in lines[:3]}
    for ref in json_mode["results"]:
        got = by_index[ref["index"]]
        for key in ("index", "external_id", "adapter", "label", "label_name", "logits", "probabilities"):
            assert got[key] == ref[key], key

    summary = lines[-1]
    assert summary["succeeded"] == 3
    assert summary["failed"] == 0
    assert summary["batch_id"] == resp.headers["x-batch-id"]
    assert set(summary["timing"]) == {"total_ms", "residency_wait_ms", "compute_ms"}


def test_stream_opt_in_via_body_field_and_default_stays_json(client):
    resp = client.post("/predict", json={"items": [item("finance")], "stream": True})
    assert resp.headers["content-type"].startswith("application/x-ndjson")
    lines = parse_lines(resp)
    assert [line["type"] for line in lines] == ["result", "summary"]

    # No stream flag, no Accept header -> classic JSON document, unchanged.
    plain = client.post("/predict", json={"items": [item("finance")]})
    assert plain.headers["content-type"].startswith("application/json")
    body = plain.json()
    assert set(body) == {"batch_id", "results", "timing", "residency"}
    assert body["results"][0]["index"] == 0


def test_stream_single_row_load_failure_becomes_error_line(client):
    resp = client.post(
        "/predict",
        json={
            "items": [
                item("finance", FEATURES, "ok-0"),
                item("broken", FEATURES_B, "bad-1"),
                item("risk", FEATURES_C, "ok-2"),
            ],
            "stream": True,
            "batch_id": "stream-err",
        },
    )
    assert resp.status_code == 200  # per-row failure no longer fails the batch
    lines = parse_lines(resp)
    assert len(lines) == 4

    results = [line for line in lines if line["type"] == "result"]
    errors = [line for line in lines if line["type"] == "error"]
    assert sorted(line["index"] for line in results) == [0, 2]
    assert len(errors) == 1
    assert errors[0]["index"] == 1
    assert errors[0]["external_id"] == "bad-1"
    assert errors[0]["adapter"] == "broken"
    assert errors[0]["error"]["code"] == "adapter_load_failed"

    summary = lines[-1]
    assert summary["type"] == "summary"
    assert summary["batch_id"] == "stream-err"
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1

    # The failed load returned its slot; the store is healthy afterwards.
    snap = client.get("/adapters").json()
    assert snap["loading_count"] == 0
    assert snap["stats"]["load_failures"] >= 1
    assert client.post("/predict", json={"items": [item("support")]}).status_code == 200


def test_stream_invalid_features_row_isolated(client):
    resp = client.post(
        "/predict",
        json={
            "items": [
                item("finance", FEATURES, "good"),
                item("logistics", [0.1, 0.2], "bad-dims"),
                item("risk", FEATURES_C, "good-2"),
            ],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    lines = parse_lines(resp)
    errors = [line for line in lines if line["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["index"] == 1
    assert errors[0]["error"]["code"] == "invalid_features"
    assert lines[-1]["succeeded"] == 2
    assert lines[-1]["failed"] == 1


def test_stream_window_caps_rows_in_flight(artifact_root: Path):
    """At most two rows may be started-but-unsent: with 4 cold adapters and
    capacity 4, loads run in pairs, never all at once."""
    app = create_app(
        artifact_dir=artifact_root,
        adapter_dir=artifact_root / "adapters",
        residency_capacity=4,
        load_delay_ms=250,
    )
    payload = {
        "items": [item(a, f) for a, f, _ in ROWS],
        "stream": True,
    }

    async def main():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test", timeout=30
            ) as client:
                max_loading = 0
                stop = asyncio.Event()

                async def sampler():
                    nonlocal max_loading
                    while not stop.is_set():
                        snap = (await client.get("/adapters")).json()
                        max_loading = max(max_loading, snap["loading_count"])
                        await asyncio.sleep(0.005)

                sampler_task = asyncio.create_task(sampler())
                started = time.perf_counter()
                lines: list[dict] = []
                async with client.stream("POST", "/predict", json=payload) as resp:
                    assert resp.status_code == 200
                    async for raw in resp.aiter_lines():
                        if raw.strip():
                            lines.append(json.loads(raw))
                elapsed = time.perf_counter() - started
                stop.set()
                await sampler_task
                return lines, max_loading, elapsed

    lines, max_loading, elapsed = asyncio.run(main())
    assert [line["type"] for line in lines] == ["result"] * 4 + ["summary"]
    assert sorted(line["index"] for line in lines[:4]) == [0, 1, 2, 3]
    # The window caps concurrent rows at 2 even though capacity allows 4.
    assert max_loading == 2
    # 4 rows / window 2 = two serialized load rounds (~500ms), not one (~250ms).
    assert elapsed >= 0.4


def test_stream_disconnect_returns_leases_and_shared_load_survives(artifact_root: Path):
    """Closing the stream mid-flight (client gone) cancels pending rows,
    returns their leases, and the shared load still finishes for others."""
    app = create_app(
        artifact_dir=artifact_root,
        adapter_dir=artifact_root / "adapters",
        residency_capacity=1,
        load_delay_ms=300,
    )

    async def main():
        async with app.router.lifespan_context(app):
            predictor = app.state.predictor
            store = app.state.store
            items = [
                ("finance", FEATURES, "r0"),
                ("support", FEATURES_B, "r1"),
                ("risk", FEATURES_C, "r2"),
            ]
            gen = predictor.stream_batch(
                items, return_probabilities=False, batch_id="disc"
            )
            first = await gen.__anext__()
            assert first["type"] == "result" and first["index"] == 0
            # Let row 1 settle into its (shared) load, then drop the client.
            await asyncio.sleep(0.05)
            mid = await store.snapshot()
            assert mid["loading"] == ["support"]

            await gen.aclose()  # what happens when the client disconnects

            after = await store.snapshot()
            # No lease is held by the abandoned request...
            assert all(row["pins"] == 0 for row in after["resident"])
            # ...row 2 never started...
            assert "risk" not in after["loading"]
            assert all(row["name"] != "risk" for row in after["resident"])
            # ...and the shared load for "support" is still running.
            assert after["loading"] == ["support"]

            # Another request can wait on that very same load and be served.
            async with store.lease("support") as weights:
                assert weights.name == "support"
            final = await store.snapshot()
            assert final["loading_count"] == 0
            assert all(row["pins"] == 0 for row in final["resident"])
            return True

    assert asyncio.run(main()) is True


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_live_server_slow_read_then_disconnect(artifact_root: Path):
    """End-to-end over a real socket: read one line slowly, hang up, and the
    server stops taking new rows and returns this request's leases."""
    app = create_app(
        artifact_dir=artifact_root,
        adapter_dir=artifact_root / "adapters",
        residency_capacity=1,
        load_delay_ms=800,
    )
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        assert time.time() < deadline, "uvicorn did not start"
        time.sleep(0.02)

    base_url = f"http://127.0.0.1:{port}"
    try:
        payload = {
            "items": [item(a, f) for a, f, _ in ROWS],  # 4 distinct cold adapters
            "stream": True,
        }
        with httpx.Client(base_url=base_url, timeout=10) as client:
            first_line = None
            with client.stream("POST", "/predict", json=payload) as resp:
                assert resp.status_code == 200
                for raw in resp.iter_lines():
                    if raw.strip():
                        first_line = json.loads(raw)
                        break
                # Client goes away after the first line, without reading on.
            assert first_line["type"] == "result"
            assert first_line["index"] == 0

            # Let in-flight shared loads settle, then inspect residency.
            snap = None
            for _ in range(100):
                snap = client.get("/adapters").json()
                if snap["loading_count"] == 0:
                    break
                time.sleep(0.05)
            assert snap is not None and snap["loading_count"] == 0

            resident_names = {row["name"] for row in snap["resident"]}
            # Rows 2 and 3 never started: their adapters were never loaded.
            assert resident_names <= {"finance", "logistics"}
            assert all(row["pins"] == 0 for row in snap["resident"])

            # The server is healthy and still serving new requests.
            ok = client.post("/predict", json={"items": [item("risk")]})
            assert ok.status_code == 200
            assert ok.json()["results"][0]["adapter"] == "risk"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
