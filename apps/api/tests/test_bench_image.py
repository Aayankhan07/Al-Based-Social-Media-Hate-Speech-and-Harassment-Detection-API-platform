from scripts.bench_image import percentiles


def test_percentiles():
    p = percentiles([float(x) for x in range(1, 101)])
    assert p == {"n": 100, "p50": 50.5, "p95": 95.05}
