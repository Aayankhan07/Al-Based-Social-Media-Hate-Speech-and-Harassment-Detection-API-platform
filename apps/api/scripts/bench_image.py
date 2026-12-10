"""CPU latency of the image detector: python scripts/bench_image.py <image folder> [n]."""

import statistics
import sys
import time
from pathlib import Path


def percentiles(ms: list[float]) -> dict:
    q = statistics.quantiles(ms, n=100, method="inclusive")
    return {"n": len(ms), "p50": round(q[49], 2), "p95": round(q[94], 2)}


def main() -> None:
    from moderation_api.detectors.base import DetectorInput
    from moderation_api.detectors.registry import DetectorRegistry
    from moderation_api.settings import get_settings

    folder, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 50
    reg = DetectorRegistry(get_settings())
    reg.load_all()
    det = reg.get("image")
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)[:n]
    if not files:
        sys.exit(f"no images in {folder}")
    det.predict(DetectorInput(image=files[0].read_bytes()))  # warm-up
    ms = []
    for f in files:
        t = time.perf_counter()
        det.predict(DetectorInput(image=f.read_bytes()))
        ms.append((time.perf_counter() - t) * 1000)
    print(percentiles(ms))


if __name__ == "__main__":
    main()
