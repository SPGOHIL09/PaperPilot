"""Serving reads the release file (Part 8): effective models, labels, expected digests, the torch
thread cap, the new /v1/models and log fields, and `serve bundle --from-release`.

Fakes only (in-memory Qdrant, hashing encoder, fake reranker, fake torch): no network, no GPU."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from paperpilot.config import Settings
from paperpilot.reranking import names as reranker_names
from paperpilot.serving import bundle, fetch, loader, qdrant
from paperpilot.serving import cli as serving_cli
from paperpilot.serving.app import create_app
from serving_fakes import FakeReranker, HashEncoder, make_settings
from test_serving_bundle import build
from test_serving_bundle import repo as repo
from test_serving_loader import URL, make_index, write_bm25

RR_DIGEST = "a" * 64
EMB_DIGEST = "b" * 64


def release_json(
    production: str = "r2",
    reranker: dict[str, Any] | None = None,
    retriever: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """r1 = baseline (base, none); r2 = base + ft-minilm (or the given components)."""
    gate = {"verdict": "pass", "protocol_commit": "bf66913", "evidence": {"x.json": "c" * 64}}
    return {
        "schema": "release-v1",
        "production": production,
        "releases": {
            "r1": {
                "retriever": {"name": "base", "model_digest": "BAAI/bge-small-en-v1.5"},
                "gate": {"verdict": "baseline"},
                "reason": "baseline",
            },
            "r2": {
                "retriever": retriever
                or {"name": "base", "model_digest": "BAAI/bge-small-en-v1.5"},
                "reranker": reranker
                if reranker is not None
                else {"name": "ft-minilm", "model_digest": RR_DIGEST},
                "gate": gate,
                "reason": "proposal",
            },
        },
        "events": [{"at": "t", "action": "promote", "from": "r1", "to": "r2", "reason": "promoted"}]
        if production == "r2"
        else [],
    }


def write_release(path: Path, data: dict[str, Any] | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data, indent=2))
    return path


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Server-mode settings with BM25, fake models, a fake torch and a release file r2."""
    rel = write_release(tmp_path / "configs" / "release.json", release_json())
    settings = make_settings(tmp_path, qdrant_location=URL, device="cpu", release_file=rel)
    write_bm25(settings)
    torch = SimpleNamespace(calls=[], threads=8)
    torch.set_num_threads = lambda n: (torch.calls.append(n), setattr(torch, "threads", n))
    torch.get_num_threads = lambda: torch.threads
    state: dict[str, Any] = {"settings": settings, "torch": torch, "release": rel}
    monkeypatch.setattr(qdrant, "open_server", lambda url, api_key=None, timeout=10: make_index())
    monkeypatch.setattr(loader, "make_encoder", lambda s: HashEncoder())
    monkeypatch.setattr(loader, "probe_ollama", lambda s: (False, None))
    monkeypatch.setattr(loader, "load_reranker", lambda s, local_only=False: FakeReranker())
    monkeypatch.setattr(reranker_names, "local_digest", lambda s, name: RR_DIGEST)
    monkeypatch.setattr(loader, "_import_torch", lambda: torch)
    monkeypatch.setattr(loader, "container_cpus", lambda: 16)  # hermetic: not this machine's
    return state


def load(settings: Settings, **update: Any) -> Any:
    return loader.load_service(settings.model_copy(update=update))


# ---------- which models are served ----------


def test_release_production_entry_is_served(env: dict[str, Any]) -> None:
    service = load(env["settings"])
    assert service.ready().ready, service.problems
    info = service.models()
    assert (info.retriever.name, info.reranker.name) == ("base", "ft-minilm")
    assert (info.retriever.label, info.reranker.label) == ("default", "default")
    assert info.release is not None
    assert info.release.id == "r2"
    assert info.release.file_sha256 == hashlib.sha256(env["release"].read_bytes()).hexdigest()
    assert info.release.overrides == []


def test_no_release_file_keeps_part7_defaults(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # an empty release_file ignores releases; the default path (not set) may be missing
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")  # no configs/release.json here
    monkeypatch.delenv("PAPERPILOT_RELEASE_FILE", raising=False)
    default = Settings(**env["settings"].model_dump(exclude={"release_file"}), _env_file=None)
    assert "release_file" not in default.model_fields_set
    for settings in (env["settings"].model_copy(update={"release_file": None}), default):
        info = loader.load_service(settings).models()
        assert (info.retriever.name, info.reranker) == ("base", None)
        assert info.retriever.label == "default"
        assert info.release is None


@pytest.mark.parametrize("strict", [True, False])
def test_explicit_missing_release_file_fails_startup(
    env: dict[str, Any], tmp_path: Path, strict: bool
) -> None:
    with pytest.raises(loader.StartupError, match=r"is set but .*missing\.json does not exist"):
        load(env["settings"], release_file=tmp_path / "missing.json", serve_strict=strict)


def test_env_override_is_a_candidate(env: dict[str, Any]) -> None:
    # model_copy(update=...) marks the field as explicitly set, like PAPERPILOT_RERANKER.
    service = load(env["settings"], reranker="ms-minilm")
    info = service.models()
    assert info.reranker.name == "ms-minilm" and info.reranker.label == "candidate"
    assert info.release.overrides == ["reranker"]
    assert service._models_used(True, llm=False).candidate


def test_env_override_equal_to_the_release_is_default(env: dict[str, Any]) -> None:
    info = load(env["settings"], reranker="ft-minilm", retriever="base").models()
    assert info.reranker.label == "default" and info.retriever.label == "default"
    assert info.release.overrides == []


def test_env_reranker_none_overrides_the_release(env: dict[str, Any]) -> None:
    info = load(env["settings"], reranker="none").models()
    assert info.reranker is None
    assert info.release.overrides == ["reranker"]


def test_baseline_production_with_env_candidate(env: dict[str, Any]) -> None:
    write_release(env["release"], release_json(production="r1"))
    assert load(env["settings"]).models().reranker is None
    info = load(env["settings"], reranker="ft-minilm").models()
    assert info.reranker.label == "candidate"
    assert info.release.id == "r1" and info.release.overrides == ["reranker"]


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("content", ["{not json", json.dumps({"schema": "release-v1"})])
def test_invalid_release_file_fails_startup(
    env: dict[str, Any], strict: bool, content: str
) -> None:
    write_release(env["release"], content)
    with pytest.raises(loader.StartupError, match="release:"):
        load(env["settings"], serve_strict=strict)


def test_release_path_is_a_directory_fails_startup(env: dict[str, Any], tmp_path: Path) -> None:
    folder = tmp_path / "a-folder"
    folder.mkdir()
    with pytest.raises(loader.StartupError, match="release:"):
        load(env["settings"], release_file=folder, serve_strict=False)


# ---------- expected digests ----------


def test_release_digest_becomes_the_expected_reranker_digest(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reranker_names, "local_digest", lambda s, name: "f" * 64)
    with pytest.raises(loader.StartupError, match="reranker digest"):
        load(env["settings"])
    lenient = load(env["settings"], serve_strict=False)
    assert any(p.startswith("reranker digest:") for p in lenient.problems)
    # An explicit expected digest wins over the release's.
    assert load(env["settings"], serve_expected_reranker_digest="f" * 64).ready().ready
    # An overriding reranker is not checked against the release digest.
    assert load(env["settings"], reranker="ms-minilm").ready().ready


def test_resolve_release_expected_digests(env: dict[str, Any]) -> None:
    rel = loader.resolve_release(env["settings"])
    assert (rel.expected_embedder, rel.expected_reranker) == (None, RR_DIGEST)  # base: no check
    write_release(
        env["release"],
        release_json(retriever={"name": "qtr-hn", "model_digest": EMB_DIGEST}),
    )
    rel = loader.resolve_release(env["settings"])
    assert rel.models.retriever == "qtr-hn"
    assert rel.expected_embedder == EMB_DIGEST
    assert loader.resolve_release(
        env["settings"].model_copy(update={"retriever": "base"})
    ).expected_embedder is None  # fmt: skip


def test_release_embedder_digest_mismatch_refused(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The release names the base retriever with a sha256 digest the fake model does not have.
    write_release(
        env["release"], release_json(retriever={"name": "base", "model_digest": EMB_DIGEST})
    )
    with pytest.raises(loader.StartupError, match="embedder digest"):
        load(env["settings"])


# ---------- torch threads ----------


def test_thread_cap_applied_before_loading(env: dict[str, Any]) -> None:
    info = load(env["settings"], serve_torch_threads=4).models()
    assert env["torch"].calls == [4]
    assert info.torch_threads == 4 and info.torch_threads_set


def test_no_thread_cap_keeps_the_torch_default(env: dict[str, Any]) -> None:
    info = load(env["settings"]).models()
    assert env["torch"].calls == []
    assert info.torch_threads == 8 and not info.torch_threads_set


def test_without_torch_threads_are_null(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader, "_import_torch", lambda: None)
    info = load(env["settings"], serve_torch_threads=2).models()
    assert info.torch_threads is None and not info.torch_threads_set  # ignored without torch


def test_threads_capped_at_the_container_cpus(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader, "container_cpus", lambda: 2)
    info = load(env["settings"], serve_torch_threads=4).models()  # the setting is capped
    assert env["torch"].calls == [2]
    assert (info.torch_threads, info.torch_threads_set, info.cpus) == (2, True, 2)

    env["torch"].calls.clear()
    env["torch"].threads = 8
    info = load(env["settings"]).models()  # torch's default (8) is capped too
    assert env["torch"].calls == [2]
    assert (info.torch_threads, info.torch_threads_set, info.cpus) == (2, False, 2)


def test_threads_below_the_cpus_are_untouched(env: dict[str, Any]) -> None:
    info = load(env["settings"], serve_torch_threads=4).models()
    assert env["torch"].calls == [4] and info.cpus == 16
    env["torch"].calls.clear()
    assert load(env["settings"]).models().torch_threads == 4
    assert env["torch"].calls == []  # no setting, default below the cap: nothing set


def test_cpus_reported_without_torch(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "_import_torch", lambda: None)
    info = load(env["settings"]).models()
    assert info.torch_threads is None and info.cpus == 16


def write_bundle_manifest(settings: Settings, files: dict[str, bytes]) -> Path:
    """A bundle.json next to the data folder listing `files` (written with their sizes)."""
    root = settings.data_dir.parent
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    table = {rel: {"sha256": "0" * 64, "size": len(data)} for rel, data in files.items()}
    manifest = root / bundle.BUNDLE_JSON
    manifest.write_text(json.dumps({"schema": bundle.SCHEMA, "files": table}) + "\n")
    return manifest


def test_bundle_sha256_only_when_serving_from_a_bundle(env: dict[str, Any]) -> None:
    settings = env["settings"]
    assert load(settings).models().bundle_sha256 is None
    manifest = write_bundle_manifest(settings, {"data/catalog/x.json": b"[]"})
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    info = load(settings).models()
    assert info.bundle_sha256 == expected and "bundle" in info.app.startup_s
    assert loader.served_bundle_sha256(settings) == expected


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda root: (root / "data/catalog/x.json").unlink(), "1 files listed in bundle.json"),
        (lambda root: (root / "data/catalog/x.json").write_bytes(b"[1]"), "1 files differ in size"),
        (lambda root: (root / "bundle.json").write_text("{not json"), "is unreadable"),
    ],
)  # fmt: skip
def test_strict_startup_checks_the_bundle_files_exist_with_their_sizes(
    env: dict[str, Any], damage: Any, message: str
) -> None:
    settings = env["settings"]
    write_bundle_manifest(settings, {"data/catalog/x.json": b"[]", "models/a.bin": b"abc"})
    assert load(settings).ready().ready  # intact
    damage(settings.data_dir.parent)
    with pytest.raises(loader.StartupError, match=f"bundle: .*{message}"):
        load(settings)
    lenient = load(settings, serve_strict=False)  # not strict: not checked (sha256 is fetch's job)
    assert not any(p.startswith("bundle:") for p in lenient.problems)


def test_check_bundle_files_refuses_paths_outside_the_bundle(env: dict[str, Any]) -> None:
    settings = env["settings"]
    manifest = write_bundle_manifest(settings, {})
    manifest.write_text(json.dumps({"files": {"../outside": {"size": 0}}}))
    assert loader.check_bundle_files(settings) == [
        "1 files listed in bundle.json are missing: ['../outside']"
    ]
    assert (
        loader.check_bundle_files(settings.model_copy(update={"data_dir": settings.data_dir / "x"}))
        == []
    )


def test_import_torch_without_the_ml_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda name: None)
    assert loader._import_torch() is None
    assert loader.apply_torch_threads(None) is None


# ---------- API fields ----------


def test_models_and_responses_carry_the_release(env: dict[str, Any], tmp_path: Path) -> None:
    settings = env["settings"].model_copy(
        update={"serve_api_key": None, "serve_log_dir": tmp_path / "logs"}
    )
    service = loader.load_service(settings)
    c = TestClient(create_app(settings, service))
    body = c.get("/v1/models").json()
    assert body["release"]["id"] == "r2" and body["release"]["overrides"] == []
    assert body["torch_threads"] == 8 and body["torch_threads_set"] is False
    search = c.post("/v1/search", json={"query": "LoRA"}).json()
    assert search["models"]["release_id"] == "r2"
    (record,) = [
        json.loads(line)
        for path in (tmp_path / "logs").glob("requests-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert record["release_id"] == "r2"


def test_without_release_the_ids_are_null(tmp_path: Path) -> None:
    from serving_fakes import make_service

    settings = make_settings(tmp_path, serve_api_key=None, serve_log_dir=tmp_path / "logs")
    c = TestClient(create_app(settings, make_service(settings)))
    body = c.get("/v1/models").json()
    assert body["release"] is None and body["torch_threads"] is None
    assert body["torch_threads_set"] is False
    assert c.post("/v1/search", json={"query": "LoRA"}).json()["models"]["release_id"] is None
    (path,) = (tmp_path / "logs").glob("requests-*.jsonl")
    assert json.loads(path.read_text())["release_id"] is None


def test_ui_shows_the_release() -> None:
    source = (Path(loader.__file__).parent / "ui" / "app.js").read_text()
    assert 'row(dl, "Release"' in source and "info.release" in source


# ---------- serving from a bundle ----------


def test_bundle_release_file_is_preferred_unless_set(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    (root / "data").mkdir(parents=True)
    (root / bundle.BUNDLE_JSON).write_text('{"files": {}}')
    in_bundle = write_release(root / bundle.BUNDLE_RELEASE, release_json())
    settings = Settings(data_dir=root / "data")
    assert loader.release_path(settings) == in_bundle
    explicit = Settings(data_dir=root / "data", release_file=tmp_path / "mine.json")
    assert loader.release_path(explicit) == tmp_path / "mine.json"
    assert loader.release_path(Settings(data_dir=root / "data", release_file=None)) is None
    in_bundle.unlink()
    assert loader.release_path(settings) == settings.release_file


@pytest.fixture
def bundled(env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Serving from a bundle (release r2) in a working folder holding the image's default
    configs/release.json (r2 too, the same bytes); `release_file` not set explicitly."""
    root = tmp_path / "bundle"
    (root / "data").mkdir(parents=True)
    (root / bundle.BUNDLE_JSON).write_text('{"files": {}}')
    write_release(root / bundle.BUNDLE_RELEASE, release_json())
    work = tmp_path / "app"
    write_release(work / "configs" / "release.json", release_json())
    monkeypatch.chdir(work)
    monkeypatch.delenv("PAPERPILOT_RELEASE_FILE", raising=False)
    values = env["settings"].model_dump(exclude={"release_file", "data_dir"})
    settings = Settings(**values, data_dir=root / "data", _env_file=None)
    write_bm25(settings)
    assert loader.release_path(settings) == root / bundle.BUNDLE_RELEASE
    return settings


def test_bundle_and_image_release_agree(bundled: Settings) -> None:
    info = loader.load_service(bundled).models()
    assert info.release is not None and info.release.id == "r2"


@pytest.mark.parametrize(
    "image",
    [
        release_json(production="r1"),  # another production
        {**release_json(), "events": []},  # same production, other bytes
        "{not json",  # the image's file is broken: still a conflict
    ],
)
def test_bundle_and_image_release_conflict(
    bundled: Settings, image: dict[str, Any] | str, caplog: pytest.LogCaptureFixture
) -> None:
    write_release(Path("configs/release.json"), image)
    with pytest.raises(loader.StartupError, match=r"the bundle's .* differs from"):
        loader.load_service(bundled)
    lenient = loader.load_service(bundled.model_copy(update={"serve_strict": False}))
    assert lenient.models().release.id == "r2"  # the bundle's is served
    assert "differs from configs/release.json" in caplog.text


def test_bundle_without_image_release_is_served(bundled: Settings) -> None:
    Path("configs/release.json").unlink()
    assert loader.load_service(bundled).models().release.id == "r2"


def test_image_release_unreadable(bundled: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    real = loader.file_sha256

    def broken(path: Path) -> str:
        if Path(path) == Path("configs/release.json"):
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(loader, "file_sha256", broken)
    with pytest.raises(loader.StartupError, match="denied"):
        loader.load_service(bundled.model_copy(update={"serve_strict": False}))


# ---------- serve bundle --from-release ----------


def rr_digest() -> str:
    return hashlib.sha256(b"rr-weights").hexdigest()  # the fake repo's ft-minilm weights


def test_bundle_from_release(repo: tuple[Settings, Path], tmp_path: Path) -> None:
    settings, _ = repo
    rel = write_release(
        tmp_path / "release.json",
        release_json(reranker={"name": "ft-minilm", "model_digest": rr_digest()}),
    )
    stats = build(repo, include_reranker=[], include_embedder=[], release_file=rel)
    out = settings.serve_bundle_dir
    manifest = json.loads((out / "bundle.json").read_text())
    assert stats["release"] == "r2" and stats["rerankers"] == ["ft-minilm"]
    assert (out / "release.json").read_bytes() == rel.read_bytes()
    assert manifest["release"] == {
        "id": "r2",
        "path": "release.json",
        "sha256": hashlib.sha256(rel.read_bytes()).hexdigest(),
    }
    assert manifest["files"]["release.json"]["sha256"] == manifest["release"]["sha256"]
    fetch.verify_bundle(out, settings)  # `serve fetch` covers the release file
    (out / "release.json").write_text("{}")
    with pytest.raises(fetch.BundleError, match="sha256 mismatch"):
        fetch.verify_bundle(out, settings)


def test_bundle_from_release_refuses_other_weights(
    repo: tuple[Settings, Path],
    tmp_path: Path,
) -> None:
    settings, _ = repo
    rel = write_release(tmp_path / "release.json", release_json())  # digest "a" * 64
    with pytest.raises(ValueError, match="local weights have"):
        build(repo, release_file=rel)
    assert not settings.serve_bundle_dir.exists()
    emb = write_release(
        tmp_path / "emb.json",
        release_json(
            retriever={"name": "qtr-hn", "model_digest": EMB_DIGEST},
            reranker={"name": "ft-minilm", "model_digest": rr_digest()},
        ),
    )
    with pytest.raises(ValueError, match="retriever 'qtr-hn'"):
        build(repo, release_file=emb)


def test_bundle_without_release_records_none(repo: tuple[Settings, Path]) -> None:
    settings, _ = repo
    assert build(repo)["release"] is None
    assert json.loads((settings.serve_bundle_dir / "bundle.json").read_text())["release"] is None
    assert not (settings.serve_bundle_dir / "release.json").exists()


def test_cli_bundle_from_release(
    repo: tuple[Settings, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, cache = repo
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    runner = CliRunner()
    good = write_release(
        tmp_path / "good.json",
        release_json(reranker={"name": "ft-minilm", "model_digest": rr_digest()}),
    )
    for release_file, code, text in [
        (good, 0, '"release": "r2"'),
        (write_release(tmp_path / "bad.json", release_json()), 1, "local weights have"),
        (write_release(tmp_path / "broken.json", "{"), 1, "not valid JSON"),
        (None, 1, "needs PAPERPILOT_RELEASE_FILE"),
    ]:
        current = settings.model_copy(update={"release_file": release_file})
        monkeypatch.setattr(serving_cli, "get_settings", lambda s=current: s)
        result = runner.invoke(serving_cli.serve_app, ["bundle", "--from-release"])
        assert result.exit_code == code, result.output
        assert text in result.output
