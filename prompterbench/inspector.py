"""Runtime capability, binary identity, resource footprint, and zero-cloud privacy auditor."""

from __future__ import annotations

import hashlib
import json
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass(frozen=True)
class TelemetrySummary:
    """Aggregated resource & outbound network telemetry for a single run or app."""

    sample_count: int
    avg_cpu_pct_single_core: float
    peak_cpu_pct_single_core: float
    avg_ram_mb: float
    peak_ram_mb: float
    non_loopback_endpoints: list[str]
    remote_endpoint_count: int
    privacy_verdict: str  # "100% On-Device (0 remote sockets)" | "Cloud-Connected" | "Not Sampled"

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_loopback_or_unspecified(addr: str) -> bool:
    a = addr.strip().lower()
    return a in ("", "0.0.0.0", "::", "127.0.0.1", "::1", "localhost") or a.startswith("127.")


def summarize_telemetry_jsonl(path: Path) -> TelemetrySummary:
    """Parse probe `telemetry.jsonl` into objective CPU, RAM, and network privacy metrics."""
    if not path.is_file():
        return TelemetrySummary(
            sample_count=0,
            avg_cpu_pct_single_core=0.0,
            peak_cpu_pct_single_core=0.0,
            avg_ram_mb=0.0,
            peak_ram_mb=0.0,
            non_loopback_endpoints=[],
            remote_endpoint_count=0,
            privacy_verdict="Not Sampled",
        )

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        return TelemetrySummary(
            sample_count=0,
            avg_cpu_pct_single_core=0.0,
            peak_cpu_pct_single_core=0.0,
            avg_ram_mb=0.0,
            peak_ram_mb=0.0,
            non_loopback_endpoints=[],
            remote_endpoint_count=0,
            privacy_verdict="Not Sampled",
        )

    cpus: list[float] = []
    rams: list[float] = []
    endpoints: set[str] = set()
    for row in rows:
        if "cpuPct" in row and row["cpuPct"] is not None:
            cpus.append(max(0.0, float(row["cpuPct"])))
        if "ramMb" in row and row["ramMb"] is not None:
            rams.append(max(0.0, float(row["ramMb"])))
        for ep in row.get("remoteEndpoints", []) or []:
            host = ep.split(":")[0] if ":" in ep and ep.count(":") == 1 else ep
            if not _is_loopback_or_unspecified(host):
                endpoints.add(ep)

    sorted_eps = sorted(endpoints)
    verdict = (
        "100% On-Device (0 remote sockets)"
        if not sorted_eps
        else f"Cloud-Connected ({len(sorted_eps)} remote endpoint(s))"
    )
    return TelemetrySummary(
        sample_count=len(rows),
        avg_cpu_pct_single_core=round(statistics.mean(cpus), 1) if cpus else 0.0,
        peak_cpu_pct_single_core=round(max(cpus), 1) if cpus else 0.0,
        avg_ram_mb=round(statistics.mean(rams), 1) if rams else 0.0,
        peak_ram_mb=round(max(rams), 1) if rams else 0.0,
        non_loopback_endpoints=sorted_eps,
        remote_endpoint_count=len(sorted_eps),
        privacy_verdict=verdict,
    )


def merge_telemetry_summaries(items: list[TelemetrySummary]) -> TelemetrySummary:
    valid = [x for x in items if x.sample_count > 0]
    if not valid:
        return TelemetrySummary(0, 0.0, 0.0, 0.0, 0.0, [], 0, "Not Sampled")
    eps = sorted({ep for x in valid for ep in x.non_loopback_endpoints})
    verdict = (
        "100% On-Device (0 remote sockets)"
        if not eps
        else f"Cloud-Connected ({len(eps)} remote endpoint(s))"
    )
    return TelemetrySummary(
        sample_count=sum(x.sample_count for x in valid),
        avg_cpu_pct_single_core=round(statistics.mean(x.avg_cpu_pct_single_core for x in valid), 1),
        peak_cpu_pct_single_core=round(max(x.peak_cpu_pct_single_core for x in valid), 1),
        avg_ram_mb=round(statistics.mean(x.avg_ram_mb for x in valid), 1),
        peak_ram_mb=round(max(x.peak_ram_mb for x in valid), 1),
        non_loopback_endpoints=eps,
        remote_endpoint_count=len(eps),
        privacy_verdict=verdict,
    )
