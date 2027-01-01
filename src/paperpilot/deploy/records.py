"""Where deploy records live between workflow runs, and what the scheduled smoke may see of them.

- `RecordStore`: the full history, in a private Cloud Storage bucket used for nothing else
  (`settings.deploy_records_uri`). A rollback needs all of it. Records are only ever added. The
  bucket has no folder in it: `gcloud storage rsync` accepts an empty bucket (the first deploy)
  but fails on a folder that does not exist yet.
- the marker: a directory with `marker.json` (`{"schema": "deploy-marker-v1", "paused": bool}`)
  and the newest record as `record.json`. deploy.yml publishes it as a workflow artifact, so
  that smoke.yml needs no cloud identity. A record holds no secret (see `deploy.record`).

`paused` is in the marker because a workflow's own token cannot write repository variables: pause
and resume cannot flip `SMOKE_ENABLED`, so the smoke skips itself when the marker says paused.
"""

import json
from pathlib import Path

from paperpilot.deploy.record import DeployRecord, dumps_deploy_record
from paperpilot.deploy.rollout import RolloutError
from paperpilot.deploy.verify import Runner, run_command


class RecordStore:
    """The bucket `uri` (gs://<bucket>) behind the local records `directory`, through gcloud."""

    def __init__(self, uri: str, directory: Path, run: Runner = run_command) -> None:
        self.uri = uri
        self.directory = directory
        self.run = run

    def download(self) -> None:
        """Bring every record of the bucket into the directory (local extras stay)."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.run(["gcloud", "storage", "rsync", self.uri, str(self.directory), "--quiet"])

    def upload(self, path: Path) -> None:
        """Add one record file; an object of that name is never overwritten."""
        target = f"{self.uri}/{path.name}"
        self.run(["gcloud", "storage", "cp", "--no-clobber", str(path), target, "--quiet"])


def write_marker(directory: Path, newest: DeployRecord | None, *, paused: bool) -> None:
    """Write the marker files. Only a paused service may have no record: nothing smokes it."""
    if newest is None and not paused:
        raise RolloutError("no deploy record, so nothing says what a smoke test must see")
    directory.mkdir(parents=True, exist_ok=True)
    marker = {"schema": "deploy-marker-v1", "paused": paused}
    (directory / "marker.json").write_text(json.dumps(marker) + "\n", encoding="utf-8")
    if newest is not None:
        (directory / "record.json").write_text(dumps_deploy_record(newest), encoding="utf-8")
