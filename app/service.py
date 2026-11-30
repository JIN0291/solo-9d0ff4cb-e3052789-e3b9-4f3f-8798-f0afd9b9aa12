"""Service layer: per-row adapter leasing and prediction.

Rows are evaluated strictly in input order, one row at a time, each row
leasing the adapter it names.  A row's slot is released right after its
logits are computed, which is what lets one batch use more adapters than the
residency cap while producing exactly the same numbers as row-at-a-time
inference.

``Predictor.stream_batch`` is the streaming counterpart used by the NDJSON
response mode: rows are pipelined with a small window so one slow adapter
load does not hold back rows that are already computable, each row's lease
is returned *before* its line is handed to the HTTP layer, and a failed row
becomes an error line without stopping the rest of the batch.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator

import numpy as np

from .adapters import AdapterLoadError, AdapterStore
from .model import LinearClassifier

logger = logging.getLogger(__name__)

# Max rows per streaming response that may be started but not yet sent.
# The next row only starts once a finished line has been handed to the
# writer, which is what bounds per-request work (and lease holds) when the
# client is slow or goes away.
STREAM_WINDOW = 2


class BatchError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        adapter: str | None = None,
        index: int | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.adapter = adapter
        self.index = index


class Predictor:
    def __init__(self, base: LinearClassifier, store: AdapterStore, labels: list[str]):
        self._base = base
        self._store = store
        self._labels = labels

    @property
    def n_features(self) -> int:
        return self._base.n_features

    @property
    def store(self) -> AdapterStore:
        return self._store

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    async def predict_batch(
        self,
        items: list[tuple[str, list[float], str | None]],
        *,
        return_probabilities: bool,
    ) -> tuple[list[dict], dict[str, float]]:
        started = time.perf_counter()
        residency_wait_s = 0.0
        compute_s = 0.0
        results: list[dict] = []

        for index, (adapter, features, external_id) in enumerate(items):
            vector = np.asarray(features, dtype=np.float64)
            if vector.ndim != 1 or vector.shape[0] != self._base.n_features:
                raise BatchError(
                    "invalid_features",
                    f"row {index}: expected {self._base.n_features} features, "
                    f"got {vector.shape[0] if vector.ndim == 1 else vector.shape}",
                    index=index,
                )

            wait_start = time.perf_counter()
            try:
                async with self._store.lease(adapter) as weights:
                    residency_wait_s += time.perf_counter() - wait_start
                    compute_start = time.perf_counter()
                    logits = self._base.logits(vector, weights)
                    label = int(np.argmax(logits))
                    probs = (
                        self._softmax(logits) if return_probabilities else None
                    )
                    compute_s += time.perf_counter() - compute_start
            except AdapterLoadError as exc:
                raise BatchError(
                    "adapter_load_failed",
                    str(exc),
                    adapter=exc.adapter,
                    index=index,
                ) from exc

            result = {
                "index": index,
                "external_id": external_id,
                "adapter": adapter,
                "label": label,
                "label_name": self._labels[label],
                "logits": [float(x) for x in logits],
            }
            if probs is not None:
                result["probabilities"] = [float(x) for x in probs]
            results.append(result)

        timing = {
            "total_ms": round((time.perf_counter() - started) * 1000, 3),
            "residency_wait_ms": round(residency_wait_s * 1000, 3),
            "compute_ms": round(compute_s * 1000, 3),
        }
        return results, timing

    async def _stream_row(
        self,
        adapter: str,
        features: list[float],
        external_id: str | None,
        index: int,
        return_probabilities: bool,
    ) -> tuple[dict, float, float]:
        """Score one row for the streaming API.

        Returns ``(line, residency_wait_s, compute_s)`` where ``line`` is a
        ready-to-serialize NDJSON object.  The adapter lease is released
        before this returns, so a slow or paused client can never keep a
        residency slot pinned.  Per-row failures are reported in the line
        instead of raised; only cancellation propagates.
        """
        wait_s = 0.0
        compute_s = 0.0
        try:
            vector = np.asarray(features, dtype=np.float64)
            if vector.ndim != 1 or vector.shape[0] != self._base.n_features:
                raise BatchError(
                    "invalid_features",
                    f"row {index}: expected {self._base.n_features} features, "
                    f"got {vector.shape[0] if vector.ndim == 1 else vector.shape}",
                    index=index,
                )

            wait_start = time.perf_counter()
            try:
                async with self._store.lease(adapter) as weights:
                    wait_s = time.perf_counter() - wait_start
                    compute_start = time.perf_counter()
                    logits = self._base.logits(vector, weights)
                    label = int(np.argmax(logits))
                    probs = self._softmax(logits) if return_probabilities else None
                    compute_s = time.perf_counter() - compute_start
            except AdapterLoadError as exc:
                raise BatchError(
                    "adapter_load_failed",
                    str(exc),
                    adapter=exc.adapter,
                    index=index,
                ) from exc

            line: dict = {
                "type": "result",
                "index": index,
                "external_id": external_id,
                "adapter": adapter,
                "label": label,
                "label_name": self._labels[label],
                "logits": [float(x) for x in logits],
            }
            if probs is not None:
                line["probabilities"] = [float(x) for x in probs]
        except BatchError as exc:
            line = {
                "type": "error",
                "index": index,
                "external_id": external_id,
                "adapter": adapter,
                "error": {"code": exc.code, "message": exc.message},
            }
        except Exception as exc:  # noqa: BLE001 - one bad row must not kill the stream
            logger.exception("row %d failed unexpectedly", index)
            line = {
                "type": "error",
                "index": index,
                "external_id": external_id,
                "adapter": adapter,
                "error": {
                    "code": "internal_error",
                    "message": str(exc) or type(exc).__name__,
                },
            }
        return line, wait_s, compute_s

    async def stream_batch(
        self,
        items: list[tuple[str, list[float], str | None]],
        *,
        return_probabilities: bool,
        batch_id: str | None = None,
        window: int = STREAM_WINDOW,
    ) -> AsyncIterator[dict]:
        """Yield NDJSON-ready line dicts in completion order.

        At most ``window`` rows are started-but-not-yet-sent at any moment;
        the next row starts only after a finished line has been handed to
        the caller.  When the caller stops consuming (client disconnect),
        the generator is closed/cancelled: in-flight rows are cancelled and
        their leases returned, while shared adapter loads stay alive inside
        ``AdapterStore`` and keep serving other requests.  The final yield
        is a summary line with succeeded/failed row counts.
        """
        if window < 1:
            raise ValueError("stream window must be >= 1")

        started = time.perf_counter()
        residency_wait_s = 0.0
        compute_s = 0.0
        succeeded = 0
        failed = 0
        in_flight: set[asyncio.Task] = set()
        next_index = 0
        total = len(items)
        try:
            while next_index < total or in_flight:
                while next_index < total and len(in_flight) < window:
                    adapter, features, external_id = items[next_index]
                    task = asyncio.create_task(
                        self._stream_row(
                            adapter,
                            features,
                            external_id,
                            next_index,
                            return_probabilities,
                        ),
                        name=f"predict-stream-row:{next_index}",
                    )
                    in_flight.add(task)
                    next_index += 1

                done, pending = await asyncio.wait(
                    in_flight, return_when=asyncio.FIRST_COMPLETED
                )
                in_flight = set(pending)
                for task in done:
                    line, row_wait_s, row_compute_s = task.result()
                    residency_wait_s += row_wait_s
                    compute_s += row_compute_s
                    if line["type"] == "result":
                        succeeded += 1
                    else:
                        failed += 1
                    yield line
        finally:
            for task in in_flight:
                task.cancel()
            if in_flight:
                # Row tasks release their own leases via ``async with``;
                # AdapterStore shields shared loads, so cancelling here does
                # not cancel a load other requests are waiting on.
                await asyncio.gather(*in_flight, return_exceptions=True)

        yield {
            "type": "summary",
            "batch_id": batch_id,
            "succeeded": succeeded,
            "failed": failed,
            "timing": {
                "total_ms": round((time.perf_counter() - started) * 1000, 3),
                "residency_wait_ms": round(residency_wait_s * 1000, 3),
                "compute_ms": round(compute_s * 1000, 3),
            },
        }

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)


def new_batch_id() -> str:
    return uuid.uuid4().hex
