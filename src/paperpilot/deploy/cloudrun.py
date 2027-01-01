"""Cloud Run and the registry copy for `paperpilot deploy` (Part 9), through the `gcloud` and
`skopeo` CLIs and the injectable `Runner` of `deploy.verify`, so tests run offline.

Flag and JSON field names come from Google's and skopeo's documentation (the v1, Knative-style
JSON that `gcloud run ... --format=json` prints). Parsing is strict: output that lacks a field
the rollout relies on is a `CommandError`, never a guess.

Secrets are only ever `--set-secrets NAME=<secret>:<version>` references; no value reaches an
argument list. The project and the credentials are gcloud's own (its active configuration).
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from paperpilot.deploy.config import ENV_PREFIX, DeployConfig, Secrets
from paperpilot.deploy.verify import PLATFORM, CommandError, Runner, json_object, run_command

CONTAINER_PORT = 8000  # docker/api.Dockerfile: PAPERPILOT_SERVE_PORT, EXPOSE
BUNDLE_MOUNT = "/bundle"  # docker/api.Dockerfile: the models, data and HF paths point here
BUNDLE_VOLUME = "bundle"
SCALING_MODE = "run.googleapis.com/scalingMode"  # service annotations
MANUAL_COUNT = "run.googleapis.com/manualInstanceCount"
ENV_DELIMITERS = ("|", ";", "~", "@@", "##")
_BUCKET_PATH = re.compile(r"[A-Za-z0-9._/-]*")


# ---------- the service's state ----------


@dataclass(frozen=True)
class TrafficTarget:
    revision: str
    percent: int
    tag: str | None
    url: str | None  # the tag URL


@dataclass(frozen=True)
class ServiceState:
    url: str
    paused: bool  # scaled to 0 by `pause`
    traffic: tuple[TrafficTarget, ...]

    @property
    def serving(self) -> dict[str, int]:
        """Revision -> percent, only those that get traffic."""
        shares: dict[str, int] = {}
        for t in self.traffic:
            if t.percent:
                shares[t.revision] = shares.get(t.revision, 0) + t.percent
        return shares

    @property
    def tags(self) -> dict[str, TrafficTarget]:
        return {t.tag: t for t in self.traffic if t.tag}


def _dict(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CommandError(f"{what} is missing or not an object")
    return value


def _text(data: dict[str, Any], key: str, what: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise CommandError(f"{what} has no {key}")
    return value


def parse_service(out: bytes) -> ServiceState:
    """The state in the JSON of `gcloud run services describe`."""
    what = "gcloud run services describe"
    data = json_object(out, what)
    status = _dict(data.get("status"), f"{what}: status")
    entries = status.get("traffic")
    if not isinstance(entries, list):
        raise CommandError(f"{what}: status.traffic is missing or not a list")
    traffic = []
    for raw in entries:
        entry = _dict(raw, f"{what}: a status.traffic entry")
        percent = entry.get("percent") or 0
        if not isinstance(percent, int):
            raise CommandError(f"{what}: a traffic percent is not a number")
        traffic.append(
            TrafficTarget(
                _text(entry, "revisionName", f"{what}: a status.traffic entry"),
                percent,
                entry.get("tag") or None,
                entry.get("url") or None,
            )
        )
    metadata = _dict(data.get("metadata"), f"{what}: metadata")
    annotations = _dict(metadata.get("annotations") or {}, f"{what}: metadata.annotations")
    return ServiceState(
        _text(status, "url", f"{what}: status"), _paused(annotations, what), tuple(traffic)
    )


def _paused(annotations: dict[str, Any], what: str) -> bool:
    mode = annotations.get(SCALING_MODE)
    if mode in (None, "automatic"):
        return False
    count = str(annotations.get(MANUAL_COUNT))
    if mode != "manual" or not count.isdecimal():
        raise CommandError(f"{what}: cannot read the scaling (mode {mode!r}, count {count!r})")
    return int(count) == 0


def parse_revision_digest(out: bytes) -> str:
    """The `sha256:...` of `status.imageDigest` in `gcloud run revisions describe` JSON."""
    what = "gcloud run revisions describe"
    status = _dict(json_object(out, what).get("status"), f"{what}: status")
    digest = _text(status, "imageDigest", f"{what}: status").rpartition("@")[2]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise CommandError(f"{what}: status.imageDigest is not a sha256 digest")
    return digest


# ---------- gcloud arguments ----------


def container_env(config: DeployConfig) -> dict[str, str]:
    """The container's plain env vars: the config's own fields, its limits and its `env`."""
    limits = {f"{ENV_PREFIX}{n.upper()}": str(v) for n, v in config.limits.model_dump().items()}
    return {
        f"{ENV_PREFIX}QDRANT_COLLECTION": config.qdrant_collection,
        f"{ENV_PREFIX}LLM_MODEL": config.llm_model,
        **limits,
        **config.env,
    }


def env_flag(env: dict[str, str]) -> str:
    """`^<delimiter>^A=1<delimiter>B=2` (see `gcloud topic escaping`): values may hold commas."""
    text = "".join(f"{k}={v}" for k, v in env.items())
    for delimiter in ENV_DELIMITERS:
        # a single character of it would already be ambiguous next to the delimiter
        if delimiter[0] not in text:
            return f"^{delimiter}^" + delimiter.join(f"{k}={v}" for k, v in env.items())
    raise ValueError("the env values use every delimiter that could separate them")


def secrets_flag(config: DeployConfig) -> str:
    """`NAME=<secret>:<version>,...`: references to Secret Manager, never values."""
    refs = {name: getattr(config.secrets, name) for name in Secrets.model_fields}
    return ",".join(f"{ENV_PREFIX}{n.upper()}={ref.name}:{ref.version}" for n, ref in refs.items())


def volume_args(config: DeployConfig) -> list[str]:
    """The read-only mount of the bundle's bucket (and folder in it) at /bundle."""
    if config.bundle_delivery != "volume_mount":
        raise ValueError(
            f"bundle_delivery {config.bundle_delivery!r} is not supported by the rollout: only "
            "volume_mount is"
        )
    uri = urlsplit(config.bundle_uri)
    folder = uri.path.strip("/")
    if not _BUCKET_PATH.fullmatch(uri.netloc + folder):
        raise ValueError("bundle_uri has characters that a gcloud volume flag cannot carry")
    volume = f"name={BUNDLE_VOLUME},type=cloud-storage,bucket={uri.netloc},readonly=true"
    if folder:
        volume += f",mount-options=only-dir={folder}"
    return [
        f"--add-volume={volume}",
        f"--add-volume-mount=volume={BUNDLE_VOLUME},mount-path={BUNDLE_MOUNT}",
    ]


class CloudRun:
    """The one service of the deploy config, through the gcloud CLI."""

    def __init__(self, config: DeployConfig, run: Runner = run_command) -> None:
        self.config = config
        self.run = run

    def _gcloud(self, *args: str) -> bytes:
        return self.run(["gcloud", "run", *args, f"--region={self.config.region}", "--quiet"])

    def describe(self) -> ServiceState:
        out = self._gcloud("services", "describe", self.config.service, "--format=json")
        return parse_service(out)

    def revision_digest(self, revision: str) -> str:
        return parse_revision_digest(
            self._gcloud("revisions", "describe", revision, "--format=json")
        )

    def deploy(self, image: str, tag: str) -> None:
        """A new revision of `image` (by digest) reachable only at its tag URL."""
        config = self.config
        self._gcloud(
            "deploy",
            config.service,
            f"--image={image}",
            "--no-traffic",
            f"--tag={tag}",
            f"--port={CONTAINER_PORT}",
            f"--cpu={config.cpu}",
            f"--memory={config.memory}",
            f"--min-instances={config.min_instances}",
            f"--max-instances={config.max_instances}",
            "--execution-environment=gen2",  # volume mounts need it
            f"--set-env-vars={env_flag(container_env(config))}",
            f"--set-secrets={secrets_flag(config)}",
            *volume_args(config),
        )

    def _update_traffic(self, flag: str) -> None:
        self._gcloud("services", "update-traffic", self.config.service, flag)

    def shift(self, revision: str) -> None:
        """All traffic to `revision`."""
        self._update_traffic(f"--to-revisions={revision}=100")

    def add_tag(self, tag: str, revision: str) -> None:
        self._update_traffic(f"--update-tags={tag}={revision}")

    def remove_tag(self, tag: str) -> None:
        self._update_traffic(f"--remove-tags={tag}")

    def clear_tags(self) -> None:
        self._update_traffic("--clear-tags")

    def scale_to_zero(self) -> None:
        """Disable the service URL. Revisions with a tag still answer at their tag URL."""
        self._gcloud("services", "update", self.config.service, "--scaling=0")

    def scale_auto(self) -> None:
        self._gcloud("services", "update", self.config.service, "--scaling=auto")


# ---------- the registry ----------


class Skopeo:
    """Image copies and raw manifests, through the skopeo CLI (docker's registry logins)."""

    def __init__(self, run: Runner = run_command) -> None:
        self.run = run

    def copy(self, source: str, repo: str, digest: str, tag: str) -> None:
        """Copy `source@digest` with every platform to `repo:tag`; CommandError unless the tag
        then holds a manifest with that same digest."""
        target = f"{repo}:{tag}"
        self.run(
            [
                "skopeo", "copy", "--all", "--preserve-digests",
                f"docker://{source}@{digest}", f"docker://{target}",
            ]
        )  # fmt: skip
        copied = "sha256:" + hashlib.sha256(self._raw(target)).hexdigest()
        if copied != digest:
            raise CommandError(f"the copy {target} has digest {copied}, not {digest}")

    def _raw(self, ref: str) -> bytes:
        return self.run(["skopeo", "inspect", "--raw", f"docker://{ref}"])

    def children(self, repo: str, digest: str) -> set[str]:
        """The digests of the linux/amd64 images in the index `repo@digest` (none for a plain
        image manifest)."""
        ref = f"{repo}@{digest}"
        manifests = json_object(self._raw(ref), f"the manifest of {ref}").get("manifests") or []
        if not isinstance(manifests, list):
            raise CommandError(f"the manifest of {ref}: manifests is not a list")
        found = set()
        for raw in manifests:
            entry = _dict(raw, f"the manifest of {ref}: an entry")
            platform = _dict(entry.get("platform") or {}, f"the manifest of {ref}: a platform")
            if f"{platform.get('os')}/{platform.get('architecture')}" == PLATFORM:
                found.add(_text(entry, "digest", f"the manifest of {ref}: an entry"))
        return found
