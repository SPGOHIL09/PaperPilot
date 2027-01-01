"""Part 7 serving sub-commands: `paperpilot serve ...`."""

import json
from pathlib import Path
from typing import Annotated, Any, cast

import typer

from paperpilot.config import Settings, get_settings

serve_app = typer.Typer(
    help="Part 7: serve the RAG answers over HTTP (check, fetch, run, bundle).",
    no_args_is_help=True,
)


@serve_app.command("check")
def serve_check() -> None:
    """Load the service as the API would and run its startup guards (no HTTP).

    Prints the /v1/models JSON; exits 1 if a guard failed (listed on stderr)."""
    from paperpilot.serving.loader import load_service

    settings = get_settings()
    # Not strict: every guard runs and is reported, instead of stopping at the first failure.
    service = load_service(settings.model_copy(update={"serve_strict": False}))
    typer.echo(service.models().model_dump_json(indent=2))
    ready = service.ready()
    for problem in ready.problems:
        typer.echo(f"FAILED {problem}", err=True)
    if not ready.ready:
        raise typer.Exit(1)
    typer.echo("all startup guards passed", err=True)


@serve_app.command("api")
def serve_api(
    host: Annotated[
        str | None, typer.Option(help="Interface to bind (default: PAPERPILOT_SERVE_HOST).")
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(min=1, max=65535, help="Port (default: PAPERPILOT_SERVE_PORT)."),
    ] = None,
    reload: Annotated[
        bool, typer.Option(help="Restart on code changes (development; settings from env).")
    ] = False,
) -> None:
    """Serve the HTTP API with uvicorn (one worker); the UI too when it is built."""
    from paperpilot.serving.app import run_api

    run_api(get_settings(), host=host, port=port, reload=reload)


@serve_app.command("openapi")
def serve_openapi() -> None:
    """Print the API's OpenAPI schema as JSON (nothing is loaded)."""
    from paperpilot.serving.app import print_openapi

    print_openapi()


def _connection_errors() -> tuple[type[BaseException], ...]:
    """Errors of an unreachable or failing server (httpx and the Qdrant client's wrappers)."""
    import httpx
    from qdrant_client.http.exceptions import ApiException

    return (httpx.HTTPError, ApiException, ConnectionError, TimeoutError)


@serve_app.command("push-index")
def serve_push_index(
    retriever: Annotated[
        str | None, typer.Option(help="Retriever whose index to push (default: settings).")
    ] = None,
    to: Annotated[
        str | None,
        typer.Option(help="Qdrant server URL (default: PAPERPILOT_QDRANT_LOCATION if a URL)."),
    ] = None,
    from_: Annotated[
        Path | None,
        typer.Option(
            "--from",
            help="Embedded index folder to push, e.g. a fetched bundle's "
            "build/serving/data/index/qdrant (its manifest.json sits next to it). "
            "Default: the retriever's index from the settings.",
        ),
    ] = None,
    force: Annotated[bool, typer.Option(help="Replace an existing target collection.")] = False,
    wait_indexed: Annotated[
        bool,
        typer.Option(
            help="After the push, poll the server until it reports the collection indexed "
            "(status green, optimizer ok); exit 1 on timeout."
        ),
    ] = False,
    wait_only: Annotated[
        bool,
        typer.Option(
            help="Push nothing: only wait for the target collection to be indexed (e.g. after "
            "a --wait-indexed that timed out)."
        ),
    ] = False,
    wait_timeout: Annotated[
        float, typer.Option(min=1, help="Seconds --wait-indexed / --wait-only wait at most.")
    ] = 3600.0,
) -> None:
    """Copy the embedded index's vectors (no re-embedding) into a Qdrant server collection."""
    from paperpilot.indexing.retrievers import resolve_retriever
    from paperpilot.indexing.store import open_qdrant
    from paperpilot.serving import qdrant
    from paperpilot.serving.bundle import folder_manifest, index_manifest

    settings = get_settings()
    target = to or settings.qdrant_location
    if not qdrant.is_server(target):
        typer.echo(f"the target {target!r} is not a Qdrant server URL (http:// or https://)")
        raise typer.Exit(2)
    if from_ is not None:
        source = str(from_)
        try:
            manifest = folder_manifest(from_)
        except (OSError, ValueError) as e:
            typer.echo(f"cannot read the index manifest: {e}")
            raise typer.Exit(1) from None
        if retriever is not None and manifest.get("retriever") not in (None, retriever):
            typer.echo(
                f"--retriever {retriever!r} does not match the folder's index "
                f"({manifest.get('retriever')!r})"
            )
            raise typer.Exit(2)
        collection = str(manifest["collection"])
    else:
        try:
            resolved = resolve_retriever(
                settings.model_copy(update={"retriever": retriever or settings.retriever})
            )
        except ValueError as e:
            typer.echo(str(e))
            raise typer.Exit(2) from None
        source = resolved.qdrant_location
        collection = resolved.qdrant_collection
        if not wait_only:
            if qdrant.is_server(source) or source == ":memory:" or not Path(source).is_dir():
                typer.echo(f"the source {source!r} is not an embedded index folder; build it first")
                raise typer.Exit(1)
            try:
                manifest = index_manifest(resolved)
            except (FileNotFoundError, KeyError) as e:
                typer.echo(f"cannot build the index manifest: {e}")
                raise typer.Exit(1) from None

    target_client = qdrant.open_server(target, settings.qdrant_api_key)
    pushed = False
    try:
        if not wait_only:
            manifest["pushed_from"] = f"{source}#{collection}"
            try:
                source_client = open_qdrant(source)
            except (OSError, RuntimeError) as e:  # e.g. locked by a running API, or read-only
                typer.echo(f"cannot open the embedded index {source}: {e}")
                raise typer.Exit(1) from None
            try:
                stats = qdrant.push_collection(
                    source_client, collection, target_client, collection, manifest, force=force
                )
            finally:
                source_client.close()  # embedded Qdrant locks its folder until closed
            pushed = True
            typer.echo(
                f"Pushed {stats['points']} points ({stats['dim']}-dim) to {target} collection "
                f"{stats['collection']!r}; {stats['verified_sample']} sampled points verified"
            )
        if wait_indexed or wait_only:
            typer.echo(f"waiting up to {wait_timeout:.0f} s for the index to build ...", err=True)
            state = qdrant.wait_indexed(target_client, collection, timeout_s=wait_timeout)
            typer.echo(
                f"Indexed: status {state['status']}, {state['indexed_vectors']} of "
                f"{state['points']} vectors in HNSW segments, after {state['waited_s']} s "
                f"({state['transient_errors']} transient errors"
                f"{', optimizers triggered' if state['nudged'] else ''})"
            )
    except qdrant.IndexWaitTimeout as e:
        typer.echo(
            f"{'pushed, but ' if pushed else ''}not indexed: {e}; "
            "rerun with --wait-only to keep waiting"
        )
        raise typer.Exit(1) from None
    except qdrant.PushError as e:
        prefix = "pushed, but the index wait failed" if pushed else "push refused or failed"
        typer.echo(f"{prefix}: {e}")
        raise typer.Exit(1) from None
    except ValueError as e:  # embedded Qdrant: the source collection does not exist
        typer.echo(f"push failed: {e}")
        raise typer.Exit(1) from None
    except _connection_errors() as e:
        typer.echo(f"cannot reach the Qdrant server {target}: {type(e).__name__}: {e}")
        raise typer.Exit(1) from None
    finally:
        target_client.close()


def _base_url(settings: Settings, url: str | None) -> str:
    """The API to talk to: `--url`, else the host/port the API would bind to."""
    if url:
        return url.rstrip("/")
    host = "127.0.0.1" if settings.serve_host in ("0.0.0.0", "::") else settings.serve_host
    return f"http://{host}:{settings.serve_port}"


UrlOption = Annotated[str | None, typer.Option(help="API base URL (default: serve host/port).")]


@serve_app.command("bundle")
def serve_bundle(
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default: serve_bundle_dir).")
    ] = None,
    reranker: Annotated[
        list[str] | None, typer.Option(help="Reranker name to include (repeatable).")
    ] = None,
    embedder: Annotated[
        list[str] | None, typer.Option(help="Fine-tuned embedder name to include (repeatable).")
    ] = None,
    no_bm25: Annotated[bool, typer.Option(help="Leave the BM25 index out.")] = False,
    archive: Annotated[bool, typer.Option(help="Also write <out>.tar and its .sha256.")] = False,
    with_index: Annotated[
        bool,
        typer.Option(
            help="Also ship the embedded base index (data/index/qdrant, ~1.1 GB) and its "
            "manifest, so a machine without the repo data can seed a Qdrant server with "
            "`serve push-index --from <bundle>/data/index/qdrant`."
        ),
    ] = False,
    from_release: Annotated[
        bool,
        typer.Option(
            help="Also ship the production release's retriever and reranker (from "
            "PAPERPILOT_RELEASE_FILE) and the release file; refuse weights whose digest differs "
            "from the release's."
        ),
    ] = False,
) -> None:
    """Build the private serving bundle (models, BM25, catalog; no secrets; vectors only with
    --with-index)."""
    from paperpilot.release.schema import ReleaseError
    from paperpilot.serving.bundle import INDEX_SIZE, run_bundle

    settings = get_settings()
    if from_release and settings.release_file is None:
        typer.echo("bundle failed: --from-release needs PAPERPILOT_RELEASE_FILE")
        raise typer.Exit(1)
    if with_index:
        typer.echo(f"--with-index: copying the embedded base index ({INDEX_SIZE})", err=True)
    try:
        stats = run_bundle(
            settings,
            out,
            include_reranker=reranker or (),
            include_embedder=embedder or (),
            no_bm25=no_bm25,
            archive=archive,
            with_index=with_index,
            release_file=settings.release_file if from_release else None,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        NotADirectoryError,
        ValueError,
        ReleaseError,
    ) as e:
        typer.echo(f"bundle failed: {e}")
        raise typer.Exit(1) from None
    typer.echo(json.dumps(stats, indent=2, default=str))
    if with_index:
        gb = stats["index_bytes"] / 1e9
        typer.echo(
            f"the bundle includes the index ({gb:.2f} GB); seed a Qdrant server with "
            f"`paperpilot serve push-index --from <bundle>/{stats['index']}`",
            err=True,
        )


@serve_app.command("fetch")
def serve_fetch(
    source: Annotated[
        str | None,
        typer.Argument(
            help="Bundle path, .tar, file:// or https:// URL (default: serve_bundle_url)."
        ),
    ] = None,
    dest: Annotated[
        Path | None, typer.Option(help="Install folder (default: serve_bundle_dir).")
    ] = None,
    force: Annotated[bool, typer.Option(help="Replace an existing different bundle.")] = False,
) -> None:
    """Fetch a serving bundle, verify every file's sha256 and install it."""
    from paperpilot.serving.fetch import BundleError, run_fetch

    try:
        stats = run_fetch(get_settings(), source, dest, force)
    except (BundleError, FileExistsError, ConnectionError, ValueError, FileNotFoundError) as e:
        typer.echo(f"fetch failed: {e}")
        raise typer.Exit(1) from None
    typer.echo(json.dumps(stats, indent=2, default=str))


@serve_app.command("bench")
def serve_bench(
    profile: Annotated[str, typer.Option(help="Profile slug, e.g. native-mps-server.")],
    endpoint: Annotated[str, typer.Option(help="search | ask | stream")] = "search",
    n: Annotated[int, typer.Option(min=1, help="Timed requests per concurrency level.")] = 200,
    concurrency: Annotated[
        list[int] | None, typer.Option(help="Concurrency level (repeatable; default 1 and 4).")
    ] = None,
    mode: Annotated[str | None, typer.Option(help="dense | bm25 | hybrid")] = None,
    wait_ready: Annotated[
        float | None, typer.Option(help="Poll /ready first for up to this many seconds (L4).")
    ] = None,
    offset: Annotated[
        int,
        typer.Option(
            min=0,
            help="QASPER val queries to skip before the 20 warm-up queries: warm-up = questions "
            "offset+1..offset+20, measured = offset+21..offset+20+n (1-based, file order). "
            "0 (default): warm-up 1-20, measured 21-220 with --n 200 (D2); T0: --offset 200 "
            "--n 100 (warm-up 201-220, measured 221-320).",
        ),
    ] = 0,
    repeat: Annotated[
        int,
        typer.Option(
            min=1,
            help="Run the whole bench this many times back to back and write "
            '{"back_to_back": [...]} to --out (D2: --repeat 3 --max-reruns 2 --concurrency 1). '
            "1 (default): one run, the usual bench JSON.",
        ),
    ] = 1,
    max_reruns: Annotated[
        int,
        typer.Option(
            min=0,
            help="With --repeat: one more run after each run with errors, at most this many "
            "(errored runs stay in the file).",
        ),
    ] = 0,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Write this run (or the back-to-back runs) only to this file instead of "
            "metrics/serving/bench-<profile>.json; an existing file is not overwritten.",
        ),
    ] = None,
    url: UrlOption = None,
) -> None:
    """Benchmark the running API on QASPER val queries (latency, TTFT, concurrency)."""
    from paperpilot.serving.bench import run_bench
    from paperpilot.serving.evidence import run_bench_repeat

    if endpoint not in ("search", "ask", "stream"):
        typer.echo("endpoint must be search, ask or stream")
        raise typer.Exit(2)
    back_to_back = repeat > 1 or max_reruns > 0
    if back_to_back and out is None:
        typer.echo("--repeat / --max-reruns need --out (the back-to-back file)")
        raise typer.Exit(2)
    settings = get_settings()
    try:
        if back_to_back:
            assert out is not None
            result = run_bench_repeat(
                settings,
                _base_url(settings, url),
                cast(Any, endpoint),
                n,
                tuple(concurrency or (1,)),
                profile,
                repeat=repeat,
                out=out,
                max_reruns=max_reruns,
                mode=mode,
                offset=offset,
                ready_timeout_s=wait_ready,
            )
        else:
            result = run_bench(
                settings,
                _base_url(settings, url),
                cast(Any, endpoint),
                n,
                tuple(concurrency or (1, 4)),
                profile,
                mode=mode,
                offset=offset,
                out=out,
                ready_timeout_s=wait_ready,
            )
    except (RuntimeError, ValueError, OSError) as e:
        typer.echo(f"bench failed: {e}")
        raise typer.Exit(1) from None
    except _connection_errors() as e:
        typer.echo(f"bench failed: cannot reach the API ({type(e).__name__}: {e})")
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, indent=2, default=str))


@serve_app.command("parity")
def serve_parity(
    profile: Annotated[str, typer.Option(help="Profile slug, e.g. native-mps-embedded.")],
    check: Annotated[
        str | None, typer.Option(help="P1 | P2 | P3 (default: from /v1/models).")
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Write this check only to this file instead of "
            "metrics/serving/parity-<profile>.json (D1 evidence); an existing file is not "
            "overwritten.",
        ),
    ] = None,
    url: UrlOption = None,
) -> None:
    """Compare served rankings with the committed offline rankings (val only)."""
    from paperpilot.serving.parity import run_parity

    if check not in (None, "P1", "P2", "P3"):
        typer.echo("check must be P1, P2 or P3")
        raise typer.Exit(2)
    settings = get_settings()
    try:
        result = run_parity(
            settings, _base_url(settings, url), profile, check=cast(Any, check), out=out
        )
    except (RuntimeError, ValueError, OSError) as e:
        typer.echo(f"parity failed: {e}")
        raise typer.Exit(1) from None
    except _connection_errors() as e:
        typer.echo(f"parity failed: cannot reach the API ({type(e).__name__}: {e})")
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, indent=2, default=str))


@serve_app.command("assemble-sweep")
def serve_assemble_sweep(
    files: Annotated[
        list[str],
        typer.Argument(
            help="SETTING=FILE for each of default, 2, 4 and 8: a `serve bench --offset 200 "
            "--n 100 --concurrency 1 --out FILE` result against a service started with that "
            "PAPERPILOT_SERVE_TORCH_THREADS (unset for default)."
        ),
    ],
    out: Annotated[
        Path, typer.Option(help="The T0 file, e.g. metrics/release/r2/diag-threads.json.")
    ],
) -> None:
    """Assemble the T0 thread sweep (Part 8) from one bench file per thread setting."""
    from paperpilot.release.rules import choose_threads
    from paperpilot.serving.evidence import write_sweep

    inputs: dict[str, Path] = {}
    for item in files:
        setting, sep, path = item.partition("=")
        if not sep or not path or setting in inputs:
            typer.echo(f"expected SETTING=FILE once per setting, got {item!r}")
            raise typer.Exit(2)
        inputs[setting] = Path(path)
    try:
        stats = write_sweep(get_settings(), inputs, out)
    except (ValueError, OSError, KeyError, TypeError) as e:
        typer.echo(f"assemble-sweep failed: {e}")
        raise typer.Exit(1) from None
    typer.echo(json.dumps(stats, indent=2, default=str))
    sweep = stats["sweep"]
    p50 = {s: e["latency_ms"]["p50"] for s, e in sweep.items()}
    if all(isinstance(v, int | float) for v in p50.values()):
        choice = choose_threads(p50, {s: e["threads"] for s, e in sweep.items()})
        typer.echo(f"T0 (report-only, decided by the gate): {choice}", err=True)


@serve_app.command("smoke")
def serve_smoke(
    no_llm: Annotated[bool, typer.Option(help="Skip the streamed answer check.")] = False,
    url: UrlOption = None,
    expect_revision: Annotated[
        str | None, typer.Option(help="/v1/models app.git_commit must equal this commit.")
    ] = None,
    expect_release: Annotated[
        str | None, typer.Option(help="release.id must equal this (e.g. r1).")
    ] = None,
    expect_release_sha: Annotated[
        str | None, typer.Option(help="release.file_sha256 must equal this.")
    ] = None,
    expect_no_overrides: Annotated[
        bool, typer.Option(help="release.overrides must be empty (and a release present).")
    ] = False,
    expect_reranker: Annotated[
        str | None, typer.Option(help="The reranker name ('none' for no reranker).")
    ] = None,
    expect_points: Annotated[
        int | None, typer.Option(min=0, help="retriever.points must equal this.")
    ] = None,
    expect_chunks_digest: Annotated[
        str | None, typer.Option(help="retriever.chunks_digest must equal this.")
    ] = None,
    expect_bundle_sha: Annotated[
        str | None, typer.Option(help="bundle_sha256 (sha256 of bundle.json) must equal this.")
    ] = None,
    expect_public_search: Annotated[
        bool | None,
        typer.Option(
            "--expect-public-search/--expect-private-search",
            help="public_search must be true / false (default: not checked).",
        ),
    ] = None,
    ready_timeout: Annotated[
        float,
        typer.Option(
            min=0,
            help="Wait up to this many seconds for /ready (and --expect-revision) before the "
            "checks, e.g. for a cold start. 0 (default): no wait.",
        ),
    ] = 0,
) -> None:
    """Smoke-test a running API: health, ready, models, search and a streamed answer; with
    --expect-* also the /v1/models fields (each a check; any mismatch exits 1)."""
    from paperpilot.serving.smoke import (
        SMOKE_PROFILE,
        Expectations,
        make_client,
        run_smoke,
        wait_ready,
    )

    expect = Expectations(
        revision=expect_revision,
        release=expect_release,
        release_sha=expect_release_sha,
        no_overrides=True if expect_no_overrides else None,
        reranker=expect_reranker,
        points=expect_points,
        chunks_digest=expect_chunks_digest,
        bundle_sha=expect_bundle_sha,
        public_search=expect_public_search,
    )
    settings = get_settings()
    base_url = _base_url(settings, url)
    if ready_timeout > 0:
        try:
            with make_client(settings, base_url, request_ids=SMOKE_PROFILE) as client:
                seconds = wait_ready(client, ready_timeout, expect_revision=expect_revision)
        except TimeoutError as e:
            typer.echo(f"smoke failed: {e}")
            raise typer.Exit(1) from None
        typer.echo(f"ready after {seconds:.1f} s")
    checks = run_smoke(settings, base_url, no_llm, expect=expect)
    for c in checks:
        typer.echo(
            f"{'PASS' if c.passed else 'FAIL'} {c.name}" + ("" if c.passed else f": {c.reason}")
        )
    if not all(c.passed for c in checks):
        raise typer.Exit(1)
