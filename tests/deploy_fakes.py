"""A fake cloud behind the `Runner` of `deploy.verify`: it answers the gcloud, skopeo, docker and
git commands of `paperpilot deploy` from memory and records every argument list."""

import hashlib
import io
import json
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from paperpilot.deploy.config import DeployConfig, load_deploy_config
from paperpilot.deploy.verify import REVISION_LABEL, CommandError

CONFIGS = Path(__file__).parents[1] / "configs"
CI_REPO = "ghcr.io/owner/paperpilot-api"
AR_REPO = "europe-west1-docker.pkg.dev/project/repo/paperpilot-api"
CHILD = "sha256:" + "c" * 64
ATTESTATION = "sha256:" + "e" * 64
INDEX = json.dumps(
    {
        "manifests": [
            {"digest": CHILD, "platform": {"os": "linux", "architecture": "amd64"}},
            {"digest": ATTESTATION, "platform": {"os": "unknown", "architecture": "unknown"}},
        ]
    }
).encode()
DIGEST = "sha256:" + hashlib.sha256(INDEX).hexdigest()
COMMIT = "1234567" + "a" * 33
OLD_COMMIT = "7654321" + "b" * 33
OLD, NEW = "example-service-00001-old", "example-service-00002-new"
URL = "https://example-service.a.run.app"
BUCKET = "gs://example-records"


def release_json(production: str = "r1") -> bytes:
    release = {
        "retriever": {"name": "base", "model_digest": "m"},
        "gate": {"verdict": "baseline"},
        "reason": "baseline",
    }
    return json.dumps(
        {"schema": "release-v1", "production": production, "releases": {production: release}}
    ).encode()


def deploy_config() -> DeployConfig:
    return load_deploy_config(CONFIGS / "deploy.example.json")


def tag_url(tag: str) -> str:
    return f"https://{tag}---example-service.a.run.app"


class FakeCloud:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.serving = {OLD: 100}
        self.tags: dict[str, str] = {}
        self.scaling = "auto"
        self.running = {OLD: DIGEST}  # revision -> the image digest it reports
        self.new_digest = DIGEST
        self.copied = INDEX  # what the copy's tag holds afterwards
        self.releases = {
            COMMIT: release_json(),
            OLD_COMMIT: release_json(),
            "origin/main": release_json(),
        }
        self.fail: dict[str, int] = {}  # part of a command -> how many more times it fails
        self.new_revision = NEW
        self.bucket: dict[str, bytes] = {}  # object name -> content

    # ---------- the commands ----------

    def __call__(self, cmd: Sequence[str]) -> bytes:
        self.commands.append(list(cmd))
        text = " ".join(cmd)
        for part, left in self.fail.items():
            if part in text and left > 0:
                self.fail[part] = left - 1
                raise CommandError(f"{part} broke", 1)
        return getattr(self, f"_{cmd[0]}")(list(cmd[1:]), text)

    def _gcloud(self, args: list[str], text: str) -> bytes:
        if args[0] == "storage":
            return self._storage(args[1:])
        flags = dict(a.split("=", 1) for a in args if a.startswith("--") and "=" in a)
        if args[1:3] == ["services", "describe"]:
            return json.dumps(self.service()).encode()
        if args[1:3] == ["revisions", "describe"]:
            image = f"{AR_REPO}@{self.running[args[3]]}"
            return json.dumps({"status": {"imageDigest": image}}).encode()
        if args[1] == "deploy":
            assert "--no-traffic" in args
            self.running[self.new_revision] = self.new_digest
            self.tags[flags["--tag"]] = self.new_revision
        elif args[2] == "update-traffic":
            self._traffic(args, flags)
        elif args[2] == "update":
            self.scaling = flags["--scaling"]
        else:
            raise AssertionError(text)
        return b""

    def _storage(self, args: list[str]) -> bytes:
        paths = [a for a in args[1:] if not a.startswith("--")]
        if args[0] == "rsync":
            assert paths[0] == BUCKET
            for name, content in self.bucket.items():
                (Path(paths[1]) / name).write_bytes(content)
        else:
            assert args[0] == "cp" and "--no-clobber" in args
            name = paths[1].removeprefix(f"{BUCKET}/")
            self.bucket.setdefault(name, Path(paths[0]).read_bytes())
        return b""

    def _traffic(self, args: list[str], flags: dict[str, str]) -> None:
        if "--to-revisions" in flags:
            revision, percent = flags["--to-revisions"].split("=")
            self.serving = {revision: int(percent)}
        elif "--update-tags" in flags:
            tag, revision = flags["--update-tags"].split("=")
            self.tags[tag] = revision
        elif "--remove-tags" in flags:
            del self.tags[flags["--remove-tags"]]
        else:
            assert "--clear-tags" in args
            self.tags = {}

    def service(self) -> dict[str, Any]:
        traffic: list[dict[str, Any]] = [
            {"revisionName": r, "percent": p} for r, p in self.serving.items()
        ]
        traffic += [{"revisionName": r, "tag": t, "url": tag_url(t)} for t, r in self.tags.items()]
        annotations = {"run.googleapis.com/scalingMode": "automatic"}
        if self.scaling != "auto":
            annotations = {
                "run.googleapis.com/scalingMode": "manual",
                "run.googleapis.com/manualInstanceCount": self.scaling,
            }
        return {
            "metadata": {"name": "example-service", "annotations": annotations},
            "status": {"url": URL, "traffic": traffic},
        }

    def _skopeo(self, args: list[str], text: str) -> bytes:
        if args[0] == "copy":
            return b""
        assert args[:2] == ["inspect", "--raw"]
        return self.copied if ":sha-" in args[2] else INDEX

    def _docker(self, args: list[str], text: str) -> bytes:
        if "imagetools" in args:
            return json.dumps({"digest": DIGEST}).encode()
        if args[:2] == ["image", "inspect"]:
            return json.dumps({REVISION_LABEL: COMMIT}).encode()
        if args[0] == "create":
            return b"cid\n"
        if args[0] == "cp":
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tar:
                info = tarfile.TarInfo("release.json")
                info.size = len(self.releases[COMMIT])
                tar.addfile(info, io.BytesIO(self.releases[COMMIT]))
            return buf.getvalue()
        return b""

    def _git(self, args: list[str], text: str) -> bytes:
        return self.releases[args[1].split(":")[0]] if args[0] == "show" else b""

    # ---------- what the tests look at ----------

    def texts(self, part: str) -> list[str]:
        return [t for t in (" ".join(c) for c in self.commands) if part in t]

    @property
    def shifts(self) -> list[str]:
        """The revisions that were given the traffic, in order."""
        return [t.split("--to-revisions=")[1].split("=")[0] for t in self.texts("--to-revisions")]
