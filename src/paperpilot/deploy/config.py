"""The deploy configuration `configs/deploy.json` (Part 9 data contract, schema `deploy-v1`).

The owner creates and commits it at the cloud bootstrap (`configs/deploy.example.json` is a
template with placeholder values). It records what the protocol pins before any measurement
(docs/parts/09-cloud-deploy.md): the bundle URI and sha256, the Qdrant collection with its point
count and `chunks_digest`, region, service name, `llm_model`, the instance size and how the
bundle reaches `/bundle`.

What the protocol leaves to the owner has no default here, so a missing value is an error and
never a silent choice: `cpu` (2 is the recommendation) and every limit in `limits`.

The file is committed, so it holds no secret: `secrets` names Secret Manager entries with a
pinned version, and a value in `env` that looks like a secret is refused. Validation errors name
the field but never show the rejected value.
"""

import json
import re
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

ENV_PREFIX = "PAPERPILOT_"  # of paperpilot.config.Settings
MODEL_OVERRIDES = ("PAPERPILOT_RETRIEVER", "PAPERPILOT_RERANKER")

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Limit = Annotated[int, Field(strict=True, ge=0)]  # 0: no limit, as in Settings

_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
_SECRET_VERSION = re.compile(r"[1-9][0-9]*")
# A name with one of these words holds a secret (`..._MAX_TOKENS` does not).
_SECRET_WORDS = {"KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "CREDENTIALS"}
_SECRET_VALUE = re.compile(
    r"^(?:sk-|gh[a-z]_|github_pat_|gsk_|hf_|AKIA|AIza|ya29\.|eyJ)"  # well-known key prefixes, JWT
    r"|-----BEGIN "
    r"|://[^/?#]*@"  # user:password@host
    r"|://[^?#]*\?"  # a URL query: signed URLs carry their signature there
)
# A long run of random-looking characters: letters and digits, no dot, slash or space.
_OPAQUE_VALUE = re.compile(r"(?=.*[A-Za-z])(?=.*[0-9])[A-Za-z0-9_\-|+=]{32,}")
_DIGEST_NAME = re.compile(r".*_(?:DIGEST|SHA256)")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class DeployConfigError(RuntimeError):
    """The deploy configuration is missing, is not JSON, or breaks the schema."""


class _Frozen(BaseModel):
    # hide_input_in_errors: a secret pasted into the file must not reach a CI log.
    model_config = ConfigDict(
        extra="forbid", frozen=True, populate_by_name=True, hide_input_in_errors=True
    )


class SecretRef(_Frozen):
    """A Secret Manager secret by name, at a pinned version (never the value)."""

    name: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,254}$")
    version: str

    @field_validator("version")
    @classmethod
    def _pinned(cls, value: str) -> str:
        """A version number: an alias such as `latest` could change under a deployed revision."""
        if not _SECRET_VERSION.fullmatch(value):
            raise ValueError('pin the secret to a version number such as "1" (not "latest")')
        return value


class Secrets(_Frozen):
    """Each field is the `Settings` field that the secret's value sets."""

    qdrant_api_key: SecretRef
    llm_api_key: SecretRef  # DeepInfra
    serve_api_key: SecretRef  # the key shared with visitors


class Limits(_Frozen):
    """The `Settings` limits of the same names; all required, 0 means no limit."""

    serve_search_per_client_minute: Limit
    serve_search_per_client_day: Limit
    serve_search_global_per_minute: Limit
    serve_search_global_per_day: Limit
    serve_answers_per_client_hour: Limit
    serve_answer_budget_per_day: Limit


# Settings that have their own field in DeployConfig, so `env` must not set them too.
_OWN_FIELDS = {
    f"{ENV_PREFIX}{name}".upper()
    for name in ("qdrant_collection", "llm_model", *Limits.model_fields)
}


class DeployConfig(_Frozen):
    schema_: Literal["deploy-v1"] = Field(alias="schema")
    # Where it runs
    region: str = Field(pattern=r"^[a-z]+-[a-z]+[0-9]+$")
    service: str = Field(pattern=r"^[a-z](?:[a-z0-9-]{0,47}[a-z0-9])?$")
    # What it serves (rule Q0)
    bundle_uri: str  # gs://... for volume_mount, https://... for serve_fetch
    bundle_sha256: Sha256Hex  # of bundle.json, as in /v1/models
    qdrant_collection: str = Field(min_length=1)
    points: int = Field(strict=True, gt=0)  # 232670 in the protocol
    chunks_digest: Sha256Hex
    llm_model: str = Field(min_length=1)  # LiteLLM model string
    # The Cloud Run instance
    cpu: Literal[1, 2, 4, 6, 8]  # no default: the owner records it (2 recommended)
    memory: str = Field(default="2Gi", pattern=r"^[1-9][0-9]*(?:Mi|Gi)$")
    min_instances: Literal[0] = 0
    max_instances: Literal[1] = 1  # the limits are counted in memory: wrong for more than one
    bundle_delivery: Literal["volume_mount", "serve_fetch"]  # a read-only bucket mount, or fetch
    limits: Limits
    env: dict[str, str] = Field(default_factory=dict)  # other container env vars, no secrets
    secrets: Secrets

    @field_validator("env")
    @classmethod
    def _env(cls, env: dict[str, str]) -> dict[str, str]:
        """No secrets, no model overrides, nothing that has its own field."""
        for name, value in env.items():
            if not _ENV_NAME.fullmatch(name):  # Settings would also read a lower-case name
                raise ValueError("env names must be upper-case letters, digits and underscores")
            if name in MODEL_OVERRIDES:
                raise ValueError(
                    f"{name} would override the production release (configs/release.json)"
                )
            if name in _OWN_FIELDS:
                raise ValueError(f"{name} has its own field in the deploy config")
            if looks_secret(name, value):
                raise ValueError(f"{name} looks like a secret: use a reference in `secrets`")
        return env

    @model_validator(mode="after")
    def _bundle_source(self) -> Self:
        """The URI fits the delivery and carries no credentials."""
        scheme = "gs" if self.bundle_delivery == "volume_mount" else "https"
        uri = urlsplit(self.bundle_uri)
        if uri.scheme != scheme or not uri.netloc:
            raise ValueError(f"bundle_uri must be {scheme}://... for {self.bundle_delivery}")
        if "@" in uri.netloc or uri.query or uri.fragment:
            raise ValueError("bundle_uri must not carry credentials, a query or a fragment")
        return self


def looks_secret(name: str, value: str) -> bool:
    """Whether the env var `name=value` looks like a plaintext secret: by its name, by a known
    key format, or as a long random-looking string (a sha256 is fine in a `..._DIGEST`)."""
    if _SECRET_WORDS & set(name.upper().split("_")):
        return True
    value = value.strip()
    if _DIGEST_NAME.fullmatch(name) and _SHA256.fullmatch(value):
        return False
    return bool(_SECRET_VALUE.search(value) or _OPAQUE_VALUE.fullmatch(value))


def load_deploy_config(path: Path) -> DeployConfig:
    """Read and validate the file; any problem is a `DeployConfigError` naming it."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise DeployConfigError(f"deploy config not found: {path}") from e
    except ValueError as e:  # also UnicodeDecodeError
        raise DeployConfigError(f"deploy config {path} is not valid JSON: {e}") from None
    try:
        return DeployConfig.model_validate(data)
    except ValidationError as e:
        raise DeployConfigError(f"deploy config {path} is invalid:\n{e}") from None
