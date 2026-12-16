"""Validate Docker packaging files keep secrets out and wire services cleanly."""

from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_dockerignore_excludes_secrets_and_keeps_streamlit_theme():
    content = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in content.splitlines() if line.strip() and not line.strip().startswith("#")}

    for required_ignore in (".env", "venv/", "chroma_db/", "data/uploads/", "logs/"):
        assert required_ignore in lines

    assert ".streamlit/" not in lines
    assert ".streamlit" not in lines


def test_dockerfile_uses_non_root_user_and_layer_caching():
    content = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM python:3.12-slim" in content
    assert content.index("COPY requirements.txt") < content.index("COPY src")
    assert "COPY .streamlit ./.streamlit" in content
    assert "USER appuser" in content
    assert "--host" in content and "0.0.0.0" in content


def test_docker_compose_wires_redis_api_ui_with_volumes_and_healthchecks():
    content = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    for required_fragment in (
        "redis:",
        "api:",
        "ui:",
        "SESSION_BACKEND: redis",
        "RATE_LIMIT_BACKEND: redis",
        "REDIS_URL: redis://redis:6379/0",
        "RAG_API_URL: http://api:8000",
        "CHROMA_DB_PATH: /app/chroma_db",
        "UPLOADS_DIR: /app/data/uploads",
        "--server.headless",
        "condition: service_healthy",
        "redis_data:",
        "chroma_data:",
        "uploads_data:",
    ):
        assert required_fragment in content
