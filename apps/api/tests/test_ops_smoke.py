import importlib.util

from moderation_api.detectors.image_utils import sniff_image_type
from tests.test_infra_files import REPO, _yaml


def _load():
    path = REPO / "infra" / "scripts" / "ops_smoke.py"
    spec = importlib.util.spec_from_file_location("ops_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


smoke = _load()


def test_shared_bucket_passes():
    res = [("a", 200), ("b", 200), ("a", 200), ("b", 200), ("a", 200)]
    res += [("b", 429), ("a", 429), ("b", 429), ("a", 429), ("b", 429)]
    assert smoke.shared_limit_problems(res, 5) == []


def test_one_refill_is_tolerated():
    res = [(r, 200) for r in "ababab"] + [("a", 429), ("b", 429), ("a", 429), ("b", 429)]
    assert smoke.shared_limit_problems(res, 5) == []


def test_per_process_buckets_fail():
    res = [(r, 200) for r in "ababababab"]
    problems = smoke.shared_limit_problems(res, 5)
    assert any("limiter not shared" in p for p in problems)


def test_unexpected_status_fails():
    res = [("a", 500)] + [(r, 200) for r in "babab"] + [("a", 429), ("b", 429)]
    assert any("unexpected statuses [500]" in p for p in smoke.shared_limit_problems(res, 5))


def test_tiny_png_is_png():
    assert sniff_image_type(smoke.tiny_png()) == "png"


def test_ci_override_wires_two_replicas_and_remote_detector():
    s = _yaml(REPO / "infra" / "docker-compose.ci.yml")["services"]
    for name in ("api", "api-b"):
        env = s[name]["environment"]
        assert env["RATE_LIMIT_BACKEND"] == "postgres"
        assert env["IMAGE_DETECTOR_URL"] == "http://image-detector:8001"
        assert env["REQUIRE_DETECTORS"] == "text,image"
    assert s["image-detector"]["environment"]["IMAGE_DETECTOR"] == "stub"
    assert "moderation_api.detector_server:create_detector_app" in s["image-detector"]["command"]


def test_ci_runs_ops_job():
    job = _yaml(REPO / ".github" / "workflows" / "ci.yml")["jobs"]["ops"]
    assert "--profile replicas" in job["env"]["COMPOSE"]
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert "infra/scripts/ops_smoke.py" in runs and "--rate-limit 5" in runs
