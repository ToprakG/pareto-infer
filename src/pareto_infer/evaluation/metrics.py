"""Turn per-request records into the numbers the frontier sees."""

from __future__ import annotations

from dataclasses import dataclass, field

from pareto_infer.evaluation.statistics import percentile
from pareto_infer.spec import Constraints


@dataclass
class RequestRecord:
    ttft_ms: float
    itl_ms: list[float]
    output_tokens: int
    ok: bool = True
    in_window: bool = True
    finished_at: float = 0.0
    error: str = ""
    window_tokens: float | None = None
    prompt_index: int | None = None
    offered_at_s: float | None = None

    def credited_tokens(self) -> float:
        if self.window_tokens is not None:
            return self.window_tokens
        return self.output_tokens if self.in_window else 0


@dataclass
class ConcurrencyStats:
    concurrency: int
    window_s: float
    output_tok_s: float
    goodput_tok_s: float
    ttft_p99_ms: float
    itl_p99_ms: float
    vram_gb: float
    requests: int
    good_requests: int
    records: list[RequestRecord] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        return {
            "output_tok_s": self.output_tok_s,
            "goodput_tok_s": self.goodput_tok_s,
            "ttft_p99_ms": self.ttft_p99_ms,
            "itl_p99_ms": self.itl_p99_ms,
            "vram_gb": self.vram_gb,
        }


def summarize(
    records: list[RequestRecord],
    *,
    concurrency: int,
    window_s: float,
    constraints: Constraints,
    vram_gb: float = 0.0,
) -> ConcurrencyStats:
    if window_s <= 0:
        raise ValueError("window must be positive")
    finished = [record for record in records if record.ok and record.output_tokens > 0]
    total_tokens = sum(record.credited_tokens() for record in finished)
    good = [record for record in finished if _meets(record, constraints)]
    good_tokens = sum(record.credited_tokens() for record in good)
    ttfts = [record.ttft_ms for record in finished] or [0.0]
    itls = [sample for record in finished for sample in record.itl_ms] or [0.0]
    return ConcurrencyStats(
        concurrency=concurrency,
        window_s=window_s,
        output_tok_s=total_tokens / window_s,
        goodput_tok_s=good_tokens / window_s,
        ttft_p99_ms=percentile(ttfts, 99),
        itl_p99_ms=percentile(itls, 99),
        vram_gb=vram_gb,
        requests=len(finished),
        good_requests=len(good),
        records=records,
    )


def _meets(record: RequestRecord, constraints: Constraints) -> bool:
    if constraints.ttft_p99_ms is not None and record.ttft_ms > constraints.ttft_p99_ms:
        return False
    if constraints.itl_p99_ms is not None and record.itl_ms:
        if percentile(record.itl_ms, 99) > constraints.itl_p99_ms:
            return False
    return True
