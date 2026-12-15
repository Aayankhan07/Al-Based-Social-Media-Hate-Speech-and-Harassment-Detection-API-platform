from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
INFRA = REPO / "infra"


def _yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_compose_services_and_profiles():
    s = _yaml(INFRA / "docker-compose.yml")["services"]
    img = s["image-detector"]
    assert img["build"] == {"context": "../apps/api", "dockerfile": "Dockerfile.image"}
    assert img["ports"] == ["8001:8001"] and img["profiles"] == ["image"]
    assert s["api-b"]["profiles"] == ["replicas"] and s["api-b"]["ports"] == ["8002:8000"]
    assert s["api-b"]["environment"]["RATE_LIMIT_BACKEND"] == "${RATE_LIMIT_BACKEND:-postgres}"
    assert s["api-b"]["depends_on"]["api"] == {"condition": "service_healthy"}
    assert s["prometheus"]["image"] == "prom/prometheus:v3.0.1"
    assert s["prometheus"]["ports"] == ["9090:9090"]
    assert s["grafana"]["image"] == "grafana/grafana:11.4.0" and s["grafana"]["ports"] == [
        "3001:3000"
    ]
    for name in ("prometheus", "grafana"):
        assert s[name]["profiles"] == ["obs"]
    for name in ("db", "api", "console"):
        assert "profiles" not in s[name]
    keys = {
        "RATE_LIMIT_BACKEND",
        "IMAGE_DETECTOR_URL",
        "DETECTOR_SHARED_TOKEN",
        "REQUIRE_DETECTORS",
    }
    assert keys <= set(s["api"]["environment"])


def test_prometheus_scrapes_both_replicas():
    configs = _yaml(INFRA / "prometheus" / "prometheus.yml")["scrape_configs"]
    (job,) = [j for j in configs if j["job_name"] == "api"]
    assert job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["api:8000", "api-b:8000"]


def test_dockerfile_image_serves_detector():
    text = (REPO / "apps" / "api" / "Dockerfile.image").read_text(encoding="utf-8")
    assert "ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu" in text
    assert "--factory moderation_api.detector_server:create_detector_app" in text
    assert "--port 8001" in text
    assert "EXPOSE 8001" in text and '".[image]"' in text


def test_deploy_workflow_has_image_space_job():
    job = _yaml(REPO / ".github" / "workflows" / "deploy-api.yml")["jobs"]["image-space"]
    assert "HF_IMAGE_SPACE" in job["if"]
    assert any("Dockerfile.image" in step.get("run", "") for step in job["steps"])


def test_makefile_recipes_are_clean_and_phase6_targets_exist():
    lines = (REPO / "Makefile").read_text(encoding="utf-8").splitlines()
    assert not any("\\&" in line for line in lines)
    for target in (
        "obs",
        "replicas",
        "image-detector",
        "rollup-usage",
        "drift-sample",
        "drift-record",
        "drift-history",
    ):
        i = lines.index(f"{target}:")
        assert lines[i + 1].startswith("\t") and lines[i + 1].strip(), target


def test_deploy_runs_only_for_pushes_to_this_repository_or_manual_dispatch():
    jobs = _yaml(REPO / ".github" / "workflows" / "deploy-api.yml")["jobs"]
    for name in ("space", "image-space"):
        cond = jobs[name]["if"]
        assert "workflow_dispatch" in cond
        assert "github.event.workflow_run.event == 'push'" in cond, name
        assert "head_repository.full_name == github.repository" in cond, name
        assert "conclusion == 'success'" in cond, name


def test_ci_and_deploy_workflows_have_least_privilege_permissions():
    for name in ("ci.yml", "deploy-api.yml"):
        wf = _yaml(REPO / ".github" / "workflows" / name)
        assert wf["permissions"] == {"contents": "read"}, name
