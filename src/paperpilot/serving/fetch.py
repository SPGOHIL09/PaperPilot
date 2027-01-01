"""`paperpilot serve fetch`: get the private serving bundle and verify every byte of it.

The source (`settings.serve_bundle_url` or an explicit argument) is one of:
- a local directory holding `bundle.json`, or a local `.tar` made by `serve bundle --archive`;
- a `file://` URL of either;
- an `https://` URL of the `.tar` (streamed with the standard library; plain `http://` only
  for localhost). `https://user:pass@host/...` sends HTTP basic auth.

A sidecar `<tar>.sha256` next to the archive is checked when present. The archive is extracted
safely (regular files and directories only: no absolute paths, no `..`, no links), then every
file is checked against the sha256 and size in `bundle.json`, no extra file is allowed, and the
model weights are checked against their recorded digests. Only then is the bundle moved to
`dest`; an existing different bundle is replaced only with `force`.

Redirects are followed only to `https://` (or `http://` on localhost), and the
`Authorization` header is dropped when a redirect leaves the original origin (scheme, host,
port), so the credentials never reach another host (e.g. a storage CDN).

URLs are logged and reported with credentials masked (`user:pass@` and query values).
"""

import base64
import hashlib
import json
import logging
import shutil
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import IO, Any, cast
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

from paperpilot.config import Settings
from paperpilot.indexing import retrievers
from paperpilot.reranking import names as reranker_names
from paperpilot.serving.bundle import BUNDLE_JSON, SCHEMA, file_table, sha256_file

log = logging.getLogger(__name__)

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
DOWNLOAD_TIMEOUT_S = 60.0
BLOCK = 1 << 20
Progress = Callable[[int, int | None], None]  # (bytes so far, total bytes or None)


class BundleError(ValueError):
    """The bundle failed verification (digest, sidecar, unsafe archive, wrong schema)."""


def mask_url(url: str) -> str:
    """`url` with `user:pass@` and every query value replaced by `***`; no fragment."""
    parts = urlsplit(url)
    if not parts.scheme or parts.scheme == "file":
        return url
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rsplit("@", 1)[1]
    query = "&".join(f"{k}=***" for k, _ in parse_qsl(parts.query, keep_blank_values=True))
    return urlunsplit((parts.scheme, netloc, parts.path, query, ""))


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, (parts.hostname or "").lower(), port


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follows redirects only to https (http only on localhost) and drops `Authorization`
    when the redirect changes the origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parts = urlsplit(newurl)
        local_http = parts.scheme == "http" and (parts.hostname or "") in LOCAL_HOSTS
        if parts.scheme != "https" and not local_http:
            raise ValueError(
                f"refusing a redirect from {mask_url(req.full_url)} to {mask_url(newurl)}: "
                "only https (or http on localhost) is followed"
            )
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(newurl) != _origin(req.full_url):
            new.remove_header("Authorization")
        return new


def open_url(url: str, timeout: float = DOWNLOAD_TIMEOUT_S) -> IO[bytes]:
    """Open `url` for streaming; `user:pass@` in the URL becomes a basic-auth header, which is
    not sent on to another origin (`SafeRedirectHandler`). Tests replace this function."""
    parts = urlsplit(url)
    headers = {"User-Agent": "paperpilot-fetch"}
    if parts.username is not None:
        user = unquote(parts.username)
        password = unquote(parts.password or "")
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
        host = parts.hostname or ""
        netloc = f"[{host}]" if ":" in host else host
        if parts.port:
            netloc += f":{parts.port}"
        url = urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(SafeRedirectHandler)
    return cast(IO[bytes], opener.open(request, timeout=timeout))


# ---------- getting the bytes ----------


def _check_http(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme == "http" and (parts.hostname or "") not in LOCAL_HOSTS:
        raise ValueError(
            f"refusing plain http for {mask_url(url)}: use https (http is allowed for localhost)"
        )


def _download(url: str, target: Path, progress: Progress | None) -> str:
    """Stream `url` into `target`; its sha256."""
    digest = hashlib.sha256()
    try:
        with open_url(url) as resp, target.open("wb") as f:
            length = getattr(resp, "headers", {}).get("Content-Length")
            total = int(length) if length and str(length).isdigit() else None
            done = 0
            for block in iter(lambda: resp.read(BLOCK), b""):
                f.write(block)
                digest.update(block)
                done += len(block)
                if progress is not None:
                    progress(done, total)
    except (urllib.error.URLError, OSError) as exc:
        # The exception text may hold the URL: report only its type and the masked URL.
        raise ConnectionError(
            f"download of {mask_url(url)} failed ({type(exc).__name__})"
        ) from None
    return digest.hexdigest()


def _sidecar_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path + ".sha256", parts.query, ""))


def _download_sidecar(url: str) -> str | None:
    """Text of the remote sidecar, None if there is none (404/403)."""
    try:
        with open_url(_sidecar_url(url)) as resp:
            return resp.read(4096).decode()
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise ConnectionError(f"sidecar of {mask_url(url)} failed (HTTP {exc.code})") from None
    except (urllib.error.URLError, OSError) as exc:
        raise ConnectionError(f"sidecar of {mask_url(url)} failed ({type(exc).__name__})") from None


def _check_sidecar(text: str, actual: str, what: str) -> None:
    expected = text.strip().split()[0].lower() if text.strip() else ""
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise BundleError(f"sidecar of {what} is not a sha256 line")
    if expected != actual:
        raise BundleError(f"{what} does not match its sidecar sha256 (got {actual})")


# ---------- safe extraction ----------


def safe_extract(tar_path: Path, target: Path) -> None:
    """Extract `tar_path` into `target`, refusing anything but regular files and directories
    with relative paths that stay inside `target`. BundleError for an unsafe archive."""
    root = target.resolve()
    with tarfile.open(tar_path, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            path = PurePosixPath(m.name)
            if m.name.startswith(("/", "\\")) or path.is_absolute() or ".." in path.parts:
                raise BundleError(f"unsafe path in archive: {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise BundleError(f"archive member {m.name!r} is a link or special file")
            if not (root / path).resolve().is_relative_to(root):
                raise BundleError(f"archive member {m.name!r} escapes the target")
        for m in members:
            out = root / PurePosixPath(m.name)
            if m.isdir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(m)
            if src is None:
                raise BundleError(f"cannot read archive member {m.name!r}")
            with src, out.open("wb") as f:
                shutil.copyfileobj(src, f, BLOCK)


def _bundle_root(tree: Path) -> Path:
    """The directory holding bundle.json: `tree` itself or its only subdirectory."""
    if (tree / BUNDLE_JSON).is_file():
        return tree
    children = list(tree.iterdir())
    if len(children) == 1 and (children[0] / BUNDLE_JSON).is_file():
        return children[0]
    raise BundleError(f"no {BUNDLE_JSON} at the top of the bundle")


# ---------- verification ----------


def _safe_rel(rel: str) -> PurePosixPath:
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts or not rel:
        raise BundleError(f"unsafe path in {BUNDLE_JSON}: {rel!r}")
    return path


def verify_bundle(root: Path, settings: Settings) -> dict[str, Any]:
    """Check every file of the bundle in `root` and its weights digests; its bundle.json."""
    manifest = json.loads((root / BUNDLE_JSON).read_text())
    if manifest.get("schema") != SCHEMA:
        raise BundleError(f"unknown bundle schema {manifest.get('schema')!r} (want {SCHEMA})")
    recorded: dict[str, dict[str, Any]] = manifest.get("files") or {}
    for rel in recorded:
        _safe_rel(rel)
    try:
        actual = file_table(root)
    except ValueError as exc:
        raise BundleError(str(exc)) from None
    missing = sorted(set(recorded) - set(actual))
    extra = sorted(set(actual) - set(recorded))
    if missing or extra:
        raise BundleError(
            f"bundle files differ from {BUNDLE_JSON}: missing {missing}, extra {extra}"
        )
    bad = [
        rel
        for rel, entry in recorded.items()
        if entry.get("sha256") != actual[rel]["sha256"] or entry.get("size") != actual[rel]["size"]
    ]
    if bad:
        raise BundleError(f"sha256 mismatch (tampered or corrupt): {', '.join(sorted(bad))}")

    base = manifest.get("base_model") or {}
    weights = root / _safe_rel(str(base.get("path", ""))) / retrievers.WEIGHTS
    if not weights.is_file() or sha256_file(weights) != base.get("weights_sha256"):
        raise BundleError(f"base model weights do not match their digest ({base.get('hub_id')})")
    for name, entry in (manifest.get("embedders") or {}).items():
        path = root / _safe_rel(str(entry.get("path", "")))
        if retrievers.model_digest(str(path)) != entry.get("digest"):
            raise BundleError(f"embedder {name!r} weights do not match their digest")
    in_bundle = settings.model_copy(update={"models_dir": root / "models"})
    for name, entry in (manifest.get("rerankers") or {}).items():
        if reranker_names.local_digest(in_bundle, name) != entry.get("digest"):
            raise BundleError(f"reranker {name!r} weights do not match their digest")
    return cast(dict[str, Any], manifest)


# ---------- entry point ----------


def _stage(source: str, tree: Path, work: Path, progress: Progress | None) -> str:
    """Put the bundle from `source` under `tree`; how its sidecar went."""
    parts = urlsplit(source)
    if parts.scheme in ("http", "https"):
        _check_http(source)
        log.info("downloading the bundle from %s", mask_url(source))
        tar_path = work / "bundle.tar"
        digest = _download(source, tar_path, progress)
        sidecar_text = _download_sidecar(source)
        if sidecar_text is None:
            log.warning("no sidecar sha256 next to %s; relying on bundle.json", mask_url(source))
            sidecar = "absent"
        else:
            _check_sidecar(sidecar_text, digest, "the download")
            sidecar = "verified"
        safe_extract(tar_path, tree)
        tar_path.unlink()
        return sidecar
    if parts.scheme == "file":
        if parts.netloc not in ("", "localhost"):
            raise ValueError(f"file:// URL with a remote host is not supported: {source}")
        local = Path(urllib.request.url2pathname(parts.path))
    elif parts.scheme == "" or len(parts.scheme) == 1:  # a path (or a Windows drive letter)
        local = Path(source).expanduser()
    else:
        raise ValueError(f"unsupported bundle source scheme {parts.scheme!r}: {mask_url(source)}")

    if local.is_dir():
        shutil.copytree(local, tree, symlinks=True)  # links are kept, then refused by verify
        return "n/a"
    if not local.is_file():
        raise FileNotFoundError(f"bundle source {local} does not exist")
    if not tarfile.is_tarfile(local):
        raise BundleError(f"{local} is neither a bundle directory nor a tar archive")
    sidecar_path = local.with_name(local.name + ".sha256")
    sidecar = "absent"
    if sidecar_path.is_file():
        _check_sidecar(sidecar_path.read_text(), sha256_file(local), str(local))
        sidecar = "verified"
    else:
        log.warning("no sidecar %s; relying on bundle.json", sidecar_path)
    safe_extract(local, tree)
    return sidecar


def run_fetch(
    settings: Settings,
    source: str | None = None,
    dest: Path | None = None,
    force: bool = False,
    *,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Fetch the bundle from `source` (default `settings.serve_bundle_url`) into `dest`
    (default `settings.serve_bundle_dir`), verify it and return stats.

    ValueError without a source or for an unsupported / plain-http URL; BundleError when
    verification fails (nothing in `dest` changes); FileExistsError when `dest` holds another
    bundle and `force` is not set, or when `dest` is neither a bundle nor an empty folder (never
    replaced, even with `force`: it is not ours to delete)."""
    source = source or settings.serve_bundle_url
    if not source:
        raise ValueError("no bundle source: pass one or set PAPERPILOT_SERVE_BUNDLE_URL")
    dest = Path(dest or settings.serve_bundle_dir)
    existing = dest / BUNDLE_JSON
    not_a_bundle = dest.exists() and (
        not dest.is_dir() or (any(dest.iterdir()) and not existing.is_file())
    )
    if not_a_bundle:
        raise FileExistsError(
            f"{dest} exists and is neither a bundle nor empty; refusing to replace it "
            "(choose another destination)"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    work = dest.with_name(f".{dest.name}.fetching")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    tree = work / "tree"
    try:
        sidecar = _stage(source, tree, work, progress)
        root = _bundle_root(tree)
        manifest = verify_bundle(root, settings)
        unchanged = False
        if existing.is_file():
            old = json.loads(existing.read_text())
            unchanged = old == manifest
            if not unchanged and not force:
                raise FileExistsError(
                    f"{dest} holds another bundle (created {old.get('created_at')}); "
                    "use --force to replace it"
                )
        if dest.is_dir():  # a bundle or an empty folder (checked above)
            shutil.rmtree(dest)
        root.rename(dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    files = manifest["files"]
    stats: dict[str, Any] = {
        "source": mask_url(source),
        "dest": str(dest),
        "files": len(files),
        "bytes": sum(f["size"] for f in files.values()),
        "sidecar": sidecar,
        "created_at": manifest.get("created_at"),
        "git_commit": manifest.get("git_commit"),
        "base_model": f"{manifest['base_model']['hub_id']}@{manifest['base_model']['revision']}",
        "embedders": sorted(manifest.get("embedders") or {}),
        "rerankers": sorted(manifest.get("rerankers") or {}),
        "replaced_same_bundle": unchanged,
        "bundle_sha256": sha256_file(dest / BUNDLE_JSON),  # /v1/models bundle_sha256
    }
    log.info("bundle verified and installed in %s (%d files)", dest, stats["files"])
    return stats
