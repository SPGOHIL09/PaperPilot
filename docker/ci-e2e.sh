#!/usr/bin/env bash
# End-to-end test of the API image (Part 8, protocol rule C3; docs/parts/08-promotion-ci.md).
#
#   IMAGE=paperpilot-api:dev bash docker/ci-e2e.sh
#
# With the fixture corpus (tests/fixtures/e2e, 8 synthetic papers) and public stand-in models
# (bge-small retriever, ms-minilm reranker) and a mocked LLM, it:
#   a. builds a fixture bundle in a throwaway container from $IMAGE (non-root): chunk, index
#      into an embedded Qdrant folder, fetch ms-minilm, write an e2e release file and
#      `serve bundle --with-index --from-release` (the only step with network: HF downloads);
#   b. starts the compose Qdrant (project ppe2e) and seeds it with `serve push-index --from`;
#   c. starts the API strict and checks /health, /ready, /v1/models (release, labels, digest,
#      torch_threads), a fixture search, `serve smoke` and the non-root uid;
#   d. restarts it with a release whose reranker digest is wrong: it must never become ready,
#      its logs must name the reranker digest and the container must exit non-zero.
# It also checks that the image's baked /app/configs/release.json is this checkout's file.
#
# The e2e release (r1 = base + ms-minilm) is a TEST FIXTURE written into the temp dir: it is not
# a promotion and never touches configs/release.json. Ports are bound to 127.0.0.1 only (API on
# $E2E_PORT, default 18000; Qdrant is not published). Everything this script starts belongs to
# the compose project `ppe2e` and is removed on exit, with the temp dir.
# Needs: docker with compose v2, curl, python3 (stdlib only). Local Mac: OrbStack works.
# Self-contained: it must not depend on earlier CI steps having pulled images. It pulls the Qdrant
# image itself and never pulls $IMAGE (`--pull never`), so the image under test is never replaced.
set -euo pipefail

IMAGE=${IMAGE:-paperpilot-api:dev}
PROJECT=ppe2e
E2E_PORT=${E2E_PORT:-18000}
READY_TIMEOUT=${E2E_READY_TIMEOUT:-300}  # seconds for the strict API to become ready
NEG_TIMEOUT=${E2E_NEG_TIMEOUT:-180}      # seconds to wait for the wrong-digest refusal
THREADS=2                                # PAPERPILOT_SERVE_TORCH_THREADS, checked in /v1/models
MIN_CHUNKS=40
MAX_CHUNKS=120

BUNDLE_ATTEMPTS=3                        # the bundle build downloads from Hugging Face
CURL=(curl --connect-timeout 5 --max-time 30)

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FIXTURE=$ROOT/tests/fixtures/e2e
REPO_RELEASE=$ROOT/configs/release.json  # read only: compared with the image's baked copy
API=http://127.0.0.1:$E2E_PORT

# Only this script's settings reach compose: no pass-through from the caller's shell (keys,
# model overrides) and no .env (--env-file points at our own file below).
unset PAPERPILOT_SERVE_API_KEY PAPERPILOT_LLM_MODEL PAPERPILOT_LLM_API_KEY PAPERPILOT_LLM_API_BASE \
    PAPERPILOT_LLM_MOCK_RESPONSE PAPERPILOT_RETRIEVER PAPERPILOT_RERANKER \
    PAPERPILOT_SERVE_TORCH_THREADS PAPERPILOT_RELEASE_FILE PAPERPILOT_SERVE_STRICT \
    PAPERPILOT_BUNDLE_DIR PAPERPILOT_IMAGE PAPERPILOT_SERVE_PORT \
    PAPERPILOT_SERVE_EXPECTED_EMBEDDER_DIGEST PAPERPILOT_SERVE_EXPECTED_RERANKER_DIGEST

WORK=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/ppe2e.XXXXXX")
WORK=$(cd "$WORK" && pwd -P)  # the real path (macOS: /var -> /private/var) for bind mounts
FAILED=0

log() { printf '[e2e] %s\n' "$*"; }
pass() { printf 'PASS %s\n' "$*"; }
fail() {
    printf 'FAIL %s\n' "$*" >&2
    FAILED=1
}
die() {
    fail "$*"
    exit 1
}

compose() {
    docker compose -p "$PROJECT" --project-directory "$ROOT" \
        -f "$ROOT/compose.yaml" -f "$WORK/compose.e2e.yaml" --env-file "$WORK/e2e.env" "$@"
}

cleanup() {
    local code=$?
    if [ "$code" -ne 0 ] || [ "$FAILED" -ne 0 ]; then
        if [ -f "$WORK/compose.e2e.yaml" ]; then
            log "api logs (last 60 lines):"
            compose logs --no-color --tail 60 api 2>/dev/null || true
        fi
    fi
    if [ -f "$WORK/compose.e2e.yaml" ]; then
        compose down -v --remove-orphans >/dev/null 2>&1 || true
    fi
    rm -rf "$WORK"
    if [ "$code" -ne 0 ] || [ "$FAILED" -ne 0 ]; then
        printf 'E2E FAIL (image %s)\n' "$IMAGE" >&2
        [ "$code" -ne 0 ] || code=1
    else
        printf 'E2E PASS (image %s)\n' "$IMAGE"
    fi
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

json() {  # json <python expression over `d`> < file-or-stdin
    python3 -I -c 'import json, sys; d = json.load(sys.stdin); print(eval(sys.argv[1]))' "$1"
}

log "image $IMAGE, work dir $WORK"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found (build it first)"

# The image's baked release manifest must be the one in this checkout.
sha256() {
    python3 -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"
}
if [ -f "$REPO_RELEASE" ]; then
    want=$(sha256 "$REPO_RELEASE")
    got=$(docker run --rm --entrypoint sha256sum "$IMAGE" /app/configs/release.json | cut -d' ' -f1) ||
        got=unreadable
    if [ "$got" = "$want" ]; then
        pass "baked /app/configs/release.json matches the checkout (${want:0:12})"
    else
        fail "baked /app/configs/release.json: $got, checkout configs/release.json: $want"
    fi
else
    log "notice: $REPO_RELEASE not found; baked manifest check skipped"
fi

# ---------- a. the fixture bundle, built inside the image ----------
mkdir -p "$WORK/data/processed" "$WORK/home" "$WORK/neg"
cp "$FIXTURE/papers.jsonl" "$WORK/data/processed/papers.jsonl"
cat >"$WORK/build-bundle.sh" <<'EOF'
set -euo pipefail
cd /work
paperpilot chunk
paperpilot index
paperpilot reranker fetch ms-minilm
python - <<'PY'
import json
from pathlib import Path

from paperpilot.release.schema import ReleaseFile, dumps_release_file, file_sha256

digest = json.loads(Path("metrics/reranker/fetch-ms-minilm.json").read_text())["digest"]
evidence = {"tests/fixtures/e2e/papers.jsonl": file_sha256(Path("data/processed/papers.jsonl"))}


def release(reranker_digest: str, reason: str) -> str:
    rf = ReleaseFile.model_validate(
        {
            "schema": "release-v1",
            "production": "r1",
            "releases": {
                "r1": {
                    "retriever": {"name": "base", "model_digest": "BAAI/bge-small-en-v1.5"},
                    "reranker": {"name": "ms-minilm", "model_digest": reranker_digest},
                    "gate": {
                        "verdict": "pass",
                        "protocol_commit": "e2e-fixture",
                        "evidence": evidence,
                    },
                    "reason": reason,
                }
            },
        }
    )
    return dumps_release_file(rf)


note = "e2e test fixture, not a promotion (never written to configs/release.json)"
Path("release.json").write_text(release(digest, note))
Path("neg/release-bad.json").write_text(release("0" * 64, note + "; wrong reranker digest"))
Path("reranker-digest").write_text(digest + "\n")
PY
PAPERPILOT_RELEASE_FILE=/work/release.json \
    paperpilot serve bundle --out /work/bundle --reranker ms-minilm --with-index --from-release
EOF

log "a. building the fixture bundle in a throwaway container (downloads bge-small, ms-minilm)"
start=$SECONDS
attempt=1
# Bounded retry for transient Hugging Face errors: the HF cache ($WORK/hf) is kept between
# attempts, the step's outputs are removed so each attempt starts clean.
until docker run --rm --user "$(id -u):$(id -g)" -v "$WORK:/work" -w /work \
    -e HOME=/work/home -e HF_HOME=/work/hf -e HF_HUB_OFFLINE=0 \
    -e PAPERPILOT_DEVICE=cpu -e PAPERPILOT_DATA_DIR=/work/data \
    -e PAPERPILOT_METRICS_DIR=/work/metrics -e PAPERPILOT_MODELS_DIR=/work/models \
    -e PAPERPILOT_QDRANT_LOCATION=/work/data/index/qdrant \
    "$IMAGE" bash /work/build-bundle.sh; do
    [ "$attempt" -lt "$BUNDLE_ATTEMPTS" ] ||
        die "building the fixture bundle inside $IMAGE ($attempt attempts)"
    log "bundle build attempt $attempt failed; retrying in 10 s"
    attempt=$((attempt + 1))
    rm -rf "$WORK/bundle" "$WORK/data/index" "$WORK/data/processed/chunks.jsonl" \
        "$WORK/metrics" "$WORK/models" "$WORK/release.json" "$WORK/reranker-digest" \
        "$WORK/neg/release-bad.json"
    sleep 10
done
chunks=$(wc -l <"$WORK/data/processed/chunks.jsonl" | tr -d ' ')
DIGEST=$(tr -d '\n' <"$WORK/reranker-digest")
[ -f "$WORK/bundle/bundle.json" ] && [ -f "$WORK/bundle/release.json" ] ||
    die "bundle: bundle.json or release.json missing"
if [ "$chunks" -ge "$MIN_CHUNKS" ] && [ "$chunks" -le "$MAX_CHUNKS" ]; then
    pass "bundle built in $((SECONDS - start)) s ($chunks chunks; ms-minilm ${DIGEST:0:12})"
else
    die "bundle: $chunks chunks, expected $MIN_CHUNKS-$MAX_CHUNKS"
fi

# ---------- compose: project ppe2e, API on $E2E_PORT, Qdrant not published ----------
cat >"$WORK/e2e.env" <<EOF
PAPERPILOT_IMAGE=$IMAGE
PAPERPILOT_BUNDLE_DIR=$WORK/bundle
PAPERPILOT_SERVE_PORT=$E2E_PORT
PAPERPILOT_SERVE_STRICT=true
# Explicit: the bundle's fixture release differs from the image's baked manifest, and strict
# mode refuses an implicit bundle release that disagrees with it.
PAPERPILOT_RELEASE_FILE=/bundle/release.json
PAPERPILOT_LLM_MOCK_RESPONSE=mock answer [1]
PAPERPILOT_LLM_API_BASE=
PAPERPILOT_SERVE_TORCH_THREADS=$THREADS
EOF
cat >"$WORK/compose.e2e.yaml" <<EOF
services:
  qdrant:
    ports: !reset []
  api:
    restart: "no"  # a refused startup exits and stays exited (checked in d)
    volumes:
      - $WORK/neg:/e2e:ro
EOF

log "b. pulling and starting Qdrant, pushing the fixture index"
# Pull Qdrant explicitly (a fresh runner may only have $IMAGE); only the qdrant service, so the
# api image under test is never pulled or replaced (every `up`/`run` below uses --pull never).
compose pull --quiet qdrant || die "pulling the Qdrant image"
compose up -d --no-build --pull never --wait qdrant || die "qdrant did not become healthy"
compose run --rm --no-deps --pull never --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$WORK/bundle/data/index:/seed" api \
    paperpilot serve push-index --from /seed/qdrant --to http://qdrant:6333 ||
    die "serve push-index --from the bundle"
pass "push-index from the bundle"

# ---------- c. the strict API on the e2e release ----------
log "c. starting the API (strict, mock LLM, release r1 from the bundle)"
compose up -d --no-build --pull never api
start=$SECONDS
code=000
while [ $((SECONDS - start)) -lt "$READY_TIMEOUT" ]; do
    code=$("${CURL[@]}" -s -o /dev/null -w '%{http_code}' "$API/ready" || true)
    [ "$code" = "200" ] && break
    state=$(docker inspect -f '{{.State.Status}}' "$(compose ps -aq api)" 2>/dev/null || true)
    if [ "$state" = restarting ] || [ "$state" = exited ]; then
        die "the API container is $state (startup refused?)"
    fi
    sleep 2
done
[ "$code" = "200" ] || die "/ready: $code after ${READY_TIMEOUT} s"
pass "/ready 200 after $((SECONDS - start)) s"

code=$("${CURL[@]}" -s -o /dev/null -w '%{http_code}' "$API/health" || true)
[ "$code" = "200" ] && pass "/health 200" || fail "/health: $code"

"${CURL[@]}" -sf "$API/v1/models" >"$WORK/models.json" || die "/v1/models"
check_models() {
    local what=$1 expr=$2 want=$3 got
    got=$(json "$expr" <"$WORK/models.json" 2>&1) || got="unreadable ($got)"
    [ "$got" = "$want" ] && pass "/v1/models $what = $got" || fail "/v1/models $what: $got, expected $want"
}
check_models "release id" "(d.get('release') or {}).get('id')" r1
check_models "release overrides" "(d.get('release') or {}).get('overrides')" "[]"
check_models "retriever" "d['retriever']['name'] + ' ' + d['retriever']['label']" "base default"
check_models "reranker" "(d.get('reranker') or {}).get('name')" ms-minilm
check_models "reranker label" "(d.get('reranker') or {}).get('label')" default
check_models "reranker digest" "(d.get('reranker') or {}).get('digest')" "$DIGEST"
check_models "torch_threads" "d.get('torch_threads')" "$THREADS"
check_models "retriever qdrant" "d['retriever']['qdrant'] + ' ' + str(d['retriever']['points'])" \
    "server $chunks"

python3 -I -c 'import json, sys; [print(q["paper_id"], q["query"], sep="\t") for q in json.load(open(sys.argv[1]))["queries"]]' \
    "$FIXTURE/queries.json" >"$WORK/queries.tsv"
while IFS=$'\t' read -r paper query; do
    body=$(python3 -I -c 'import json, sys; print(json.dumps({"query": sys.argv[1], "k": 5}))' "$query")
    if ! top=$("${CURL[@]}" -sf -H 'Content-Type: application/json' -d "$body" "$API/v1/search" |
        json "' '.join(p['paper_id'] for p in d['passages'])"); then
        fail "search '$query': request failed"
    elif [[ " $top " == *" $paper "* ]]; then
        pass "search '$query' -> $paper in the top 5"
    else
        fail "search '$query': $paper not in the top 5 ($top)"
    fi
done <"$WORK/queries.tsv"

if compose exec -T api paperpilot serve smoke --url http://127.0.0.1:8000; then
    pass "serve smoke (search and a streamed, cited mock answer)"
else
    fail "serve smoke"
fi

uid=$(compose exec -T api id -u | tr -d '\r') || uid=unknown
[ "$uid" = "10001" ] && pass "API runs as uid $uid" || fail "API uid: $uid, expected 10001"

# ---------- d. a wrong reranker digest must be refused (strict) ----------
log "d. restarting the API with a release whose reranker digest is wrong"
PAPERPILOT_RELEASE_FILE=/e2e/release-bad.json compose up -d --no-build --pull never \
    --force-recreate api
start=$SECONDS
refused=0
while [ $((SECONDS - start)) -lt "$NEG_TIMEOUT" ]; do
    code=$("${CURL[@]}" -s -o /dev/null -w '%{http_code}' "$API/ready" || true)
    if [ "$code" = "200" ]; then
        fail "wrong digest: /ready answered 200"
        break
    fi
    line=$(compose logs --no-color api 2>/dev/null | grep -m 1 'reranker digest' || true)
    if [ -n "$line" ]; then
        refused=1
        log "refusal: ${line:0:240}"
        break
    fi
    sleep 2
done
if [ "$refused" = 1 ]; then
    sleep 3  # a late /ready 200 would still be a failure
    code=$("${CURL[@]}" -s -o /dev/null -w '%{http_code}' "$API/ready" || true)
    if [ "$code" = "200" ]; then
        fail "wrong digest: /ready answered 200"
    else
        pass "wrong reranker digest refused in $((SECONDS - start)) s (logs name it; /ready: $code)"
    fi
    # The refused API must have exited non-zero (restart: "no" in the e2e override).
    state=unknown
    for _ in $(seq 30); do
        state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$(compose ps -aq api)" \
            2>/dev/null || echo unknown)
        [ "${state%% *}" = exited ] && break
        sleep 1
    done
    if [ "${state%% *}" = exited ] && [ "${state#* }" != 0 ]; then
        pass "wrong digest: the API container exited (code ${state#* })"
    else
        fail "wrong digest: API container state '$state', expected exited with a non-zero code"
    fi
elif [ "$FAILED" -eq 0 ]; then
    fail "wrong digest: no 'reranker digest' in the logs after ${NEG_TIMEOUT} s"
fi

[ "$FAILED" -eq 0 ]
