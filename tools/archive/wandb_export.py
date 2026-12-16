"""Export the run record from W&B, which is the only place it still exists.

``tools/archive/pin.py`` shows that 22 of the ``tox21`` stage's values -- the
architecture and the optimisation recipe -- are declared ``bestcfg_only`` in
``scripts/ci/bestcfg_policy.yml`` and are read at run time from the best-config
produced by a W&B hyperparameter sweep. The workflow pins which sweeps, under
entity ``karthik-iyer-la-trobe-university``, project ``m-jepa``. So the
published hyperparameters are not in Git and not in any surviving CI artifact.
They are in that W&B project, and this script copies them out.

It also answers, by measurement rather than assumption, whether W&B holds the
*weights*: ``--verdict`` lists every file attached to the runs that would have
saved a checkpoint and counts those with a weight extension.

This talks to the GraphQL endpoint over plain HTTPS rather than through the
``wandb`` client, which on recent versions defaults to a different host and
blocks on a local service process. Authentication is HTTP Basic with username
``api``; the key comes from ``WANDB_API_KEY`` or from a network proxy that
injects it.

    PYTHONPATH=. python -m tools.archive.wandb_export --verdict
    PYTHONPATH=. python -m tools.archive.wandb_export --out /data/mjepa/archive/wandb

Nothing here needs a GPU. Run it before the owning account's access changes.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from tools.archive.manifest import (
    ArchiveManifest,
    ArtifactRecord,
    canonical_config_hash,
    capture_environment,
    git_describe,
)
from tools.archive.pin import REPO_ROOT, load_workflow_env
from tools.archive.storage import sha256_file

__all__ = [
    "WEIGHT_SUFFIXES",
    "WandbError",
    "DEFAULT_DOWNLOAD_PREFIXES",
    "download_run_files",
    "export",
    "graphql",
    "main",
    "sweep_targets",
    "weights_verdict",
]

GRAPHQL_URL = "https://api.wandb.ai/graphql"

# Extensions a PyTorch checkpoint would carry. Matched case-insensitively
# against the full stored file name.
WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")
_WEIGHT_RE = re.compile(r"\.(pt|pth|ckpt|safetensors|bin)$", re.IGNORECASE)

# Runs that would have written weights, by display name. The pretrain stage
# writes ``encoder.pt``; finetune and tox21 write head/full checkpoints.
WEIGHT_WRITING_STAGES = ("pretrain", "finetune", "tox21", "grid", "sweep")


class WandbError(RuntimeError):
    """The W&B API refused or failed."""


def sweep_targets(event_name: str = "push") -> dict[str, Any]:
    """Read entity, project and sweep ids from the workflow, never typed here."""

    env = load_workflow_env(event_name=event_name)
    sweeps = [
        env.get(key)
        for key in ("WANDB_SWEEP_ID1", "WANDB_SWEEP_ID2")
        if isinstance(env.get(key), str) and env.get(key)
    ]
    return {
        "entity": env.get("WANDB_ENTITY"),
        "project": env.get("WANDB_PROJECT"),
        "sweeps": sweeps,
    }


def graphql(query: str, variables: dict[str, Any], *, timeout: int = 120) -> dict[str, Any]:
    """POST one GraphQL query and return ``data``, raising on any error."""

    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    request = urllib.request.Request(GRAPHQL_URL, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    key = os.environ.get("WANDB_API_KEY")
    if key:
        token = base64.b64encode(f"api:{key}".encode("utf-8")).decode("ascii")
        request.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise WandbError(f"HTTP {exc.code} from the W&B API: {detail}") from exc
    except urllib.error.URLError as exc:
        raise WandbError(f"could not reach the W&B API: {exc.reason}") from exc
    if payload.get("errors"):
        raise WandbError(json.dumps(payload["errors"])[:500])
    data = payload.get("data")
    if data is None:
        raise WandbError("the W&B API returned no data")
    return data


_RUN_PAGE = """
query($e:String!,$p:String!,$f:JSONString,$after:String,$files:Int!){
  project(name:$p, entityName:$e){
    runs(first:50, filters:$f, after:$after, order:"-createdAt"){
      totalCount
      pageInfo{ hasNextPage endCursor }
      edges{ node{
        name displayName jobType state createdAt group sweepName
        config summaryMetrics
        files(first:$files){ edges{ node{ name sizeBytes } } }
      } }
    }
  }
}
"""


def iter_runs(
    entity: str,
    project: str,
    *,
    name_regex: str | None = None,
    max_runs: int = 200,
    files_per_run: int = 200,
) -> Iterator[dict[str, Any]]:
    """Page through runs, newest first, optionally filtered by display name."""

    filters = json.dumps({"display_name": {"$regex": name_regex}}) if name_regex else None
    after: str | None = None
    seen = 0
    while seen < max_runs:
        data = graphql(
            _RUN_PAGE,
            {
                "e": entity,
                "p": project,
                "f": filters,
                "after": after,
                "files": files_per_run,
            },
        )
        runs = data["project"]["runs"]
        for edge in runs["edges"]:
            yield edge["node"]
            seen += 1
            if seen >= max_runs:
                return
        if not runs["pageInfo"]["hasNextPage"]:
            return
        after = runs["pageInfo"]["endCursor"]


def weights_verdict(
    entity: str, project: str, *, runs_per_stage: int = 40
) -> dict[str, Any]:
    """Measure whether W&B holds any checkpoint files.

    Returns per-stage counts of runs inspected, files seen, and files whose name
    ends in a weight extension. A verdict of zero is evidence, not an
    assumption: the file listing it is computed from is included.
    """

    per_stage: dict[str, Any] = {}
    total_weight_files = 0
    total_unreadable = 0
    for stage in WEIGHT_WRITING_STAGES:
        runs_seen = 0
        files_seen = 0
        weight_files: list[dict[str, Any]] = []
        example_names: set[str] = set()
        unreadable: list[dict[str, Any]] = []
        try:
            for run in iter_runs(
                entity, project, name_regex=stage, max_runs=runs_per_stage
            ):
                runs_seen += 1
                for node in _file_nodes(run, unreadable):
                    files_seen += 1
                    example_names.add(node["name"].split("/")[-1])
                    if _WEIGHT_RE.search(node["name"]):
                        weight_files.append(
                            {
                                "run": run["displayName"],
                                "file": node["name"],
                                "bytes": node["sizeBytes"],
                            }
                        )
        except WandbError as exc:
            per_stage[stage] = {"error": str(exc)}
            continue
        total_weight_files += len(weight_files)
        total_unreadable += len(unreadable)
        per_stage[stage] = {
            "runs_inspected": runs_seen,
            "files_seen": files_seen,
            "weight_files": weight_files,
            "distinct_file_names": sorted(example_names)[:25],
            "runs_with_unreadable_file_list": unreadable,
        }
    return {
        "weight_suffixes": list(WEIGHT_SUFFIXES),
        "total_weight_files_found": total_weight_files,
        "weights_recoverable_from_wandb": total_weight_files > 0,
        # A verdict of "no weights" is only evidence if every file list was
        # actually read. A run whose ``files`` came back null was not inspected,
        # so finding nothing in it is not the same as it holding nothing.
        "runs_with_unreadable_file_list": total_unreadable,
        "verdict_is_complete": total_unreadable == 0
        and all("error" not in s for s in per_stage.values()),
        "per_stage": per_stage,
    }


_RUN_FILES = """
query($e:String!,$p:String!,$r:String!,$names:[String!]){
  project(name:$p, entityName:$e){
    run(name:$r){
      displayName
      files(first:500, names:$names){ edges{ node{ name sizeBytes directUrl } } }
    }
  }
}
"""

# Files worth pulling out of a run. ``config.yaml`` is the resolved
# hyperparameters; the ``tox21/`` CSVs are per-molecule predictions, which make
# metric and calibration analyses recomputable without the weights.
DEFAULT_DOWNLOAD_PREFIXES = ("config.yaml", "wandb-metadata.json", "tox21/")


def download_run_files(
    entity: str,
    project: str,
    run_name: str,
    out_dir: str | Path,
    *,
    prefixes: tuple[str, ...] = DEFAULT_DOWNLOAD_PREFIXES,
    max_bytes: int = 64 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Fetch a run's stored files and hash what lands.

    Returns one record per file with its path, byte count and SHA-256, so the
    download can be verified later the same way a checkpoint is.
    """

    data = graphql(_RUN_FILES, {"e": entity, "p": project, "r": run_name, "names": None})
    run = data["project"]["run"]
    if run is None:
        raise WandbError(f"run {run_name!r} not found in {entity}/{project}")

    target = Path(out_dir) / run_name
    records: list[dict[str, Any]] = []
    budget = max_bytes
    gaps: list[dict[str, Any]] = []
    nodes = _file_nodes(run, gaps)
    if gaps:
        # Here a null file list is fatal rather than skippable: the caller named
        # this run to get its files, so returning "0 files, all fine" would be a
        # silent empty download.
        raise WandbError(f"run {run_name!r} returned no readable file list: {gaps}")
    for node in nodes:
        name = node["name"]
        if not any(name == p or name.startswith(p) for p in prefixes):
            continue
        size = int(node.get("sizeBytes") or 0)
        if size > budget:
            records.append({"file": name, "skipped": "byte budget exhausted", "bytes": size})
            continue
        url = node.get("directUrl")
        if not url:
            records.append({"file": name, "skipped": "no download url", "bytes": size})
            continue
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            records.append({"file": name, "error": str(exc), "bytes": size})
            continue
        dest.write_bytes(payload)
        budget -= len(payload)
        records.append(
            {
                "file": name,
                "bytes": len(payload),
                "sha256": sha256_file(dest),
                "path": str(dest.relative_to(Path(out_dir))),
            }
        )
    return records


_SWEEP = """
query($e:String!,$p:String!,$s:String!){
  project(name:$p, entityName:$e){
    sweep(sweepName:$s){ id name state config bestLoss runCount }
  }
}
"""

_PROJECT = """
query($e:String!,$p:String!){ project(name:$p, entityName:$e){ id name runCount } }
"""


def _decode(value: Any) -> Any:
    """W&B returns config and summary as JSON strings; parse where possible."""

    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def _file_nodes(run: dict[str, Any], errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten a run's ``files`` connection, tolerating a null one.

    W&B returns ``files: null`` for some runs on deeper pages rather than an
    empty connection. Indexing it raised ``TypeError`` and aborted the whole
    export, which is the opposite of what an export whose purpose is rescuing a
    record should do: one unreadable file list must not cost the other runs.
    The run is kept with an empty list and the gap is recorded.
    """

    files = run.get("files")
    if not isinstance(files, dict):
        errors.append({"run": run.get("name"), "files": f"unavailable ({files!r})"})
        return []
    edges = files.get("edges")
    if not isinstance(edges, list):
        errors.append({"run": run.get("name"), "files": f"no edges ({edges!r})"})
        return []
    nodes = []
    for edge in edges:
        if isinstance(edge, dict) and isinstance(edge.get("node"), dict):
            nodes.append(edge["node"])
    return nodes


def export(
    out_dir: str | Path,
    *,
    event_name: str = "push",
    max_runs: int = 200,
    include_verdict: bool = True,
    download_runs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Pull sweeps, recent runs and the weights verdict into ``out_dir``."""

    target = sweep_targets(event_name)
    if not target["entity"] or not target["project"]:
        raise WandbError(f"could not read entity/project from the workflow: {target}")
    entity, project = target["entity"], target["project"]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"target": target, "sweeps": {}, "errors": []}
    payload["project"] = graphql(_PROJECT, {"e": entity, "p": project})["project"]

    for sweep_id in target["sweeps"]:
        try:
            sweep = graphql(_SWEEP, {"e": entity, "p": project, "s": sweep_id})["project"]["sweep"]
        except WandbError as exc:
            payload["errors"].append({"sweep": sweep_id, "error": str(exc)})
            continue
        payload["sweeps"][sweep_id] = sweep

    runs: list[dict[str, Any]] = []
    try:
        for run in iter_runs(entity, project, max_runs=max_runs):
            run["config"] = _decode(run.get("config"))
            run["summaryMetrics"] = _decode(run.get("summaryMetrics"))
            run["files"] = _file_nodes(run, payload["errors"])
            runs.append(run)
    except WandbError as exc:
        payload["errors"].append({"runs_error": str(exc)})
    except Exception as exc:  # noqa: BLE001 - keep the runs already collected
        # Anything unexpected past this point would otherwise discard every run
        # gathered so far. A partial export with the failure recorded is worth
        # far more than a traceback, because the point of the export is to get
        # the record out of an account whose access is ending.
        payload["errors"].append(
            {
                "runs_error": f"{type(exc).__name__}: {exc}",
                "runs_collected_before_failure": len(runs),
            }
        )
    payload["runs"] = runs
    payload["n_runs_exported"] = len(runs)

    if include_verdict:
        try:
            payload["weights_verdict"] = weights_verdict(entity, project)
        except WandbError as exc:
            payload["errors"].append({"verdict_error": str(exc)})

    downloads: dict[str, Any] = {}
    for run_name in download_runs:
        try:
            downloads[run_name] = download_run_files(entity, project, run_name, out / "files")
        except WandbError as exc:
            payload["errors"].append({"download": run_name, "error": str(exc)})
    if download_runs:
        payload["downloads"] = downloads

    export_path = out / "wandb_export.json"
    export_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    verdict = payload.get("weights_verdict", {})
    manifest = ArchiveManifest(
        run_id="wandb-export",
        stage="wandb_export",
        dataset=f"{entity}/{project}",
        seeds=[],
        config={"target": target},
        config_sha256=canonical_config_hash({"target": target}),
        splits=[],
        artifacts=[
            ArtifactRecord(
                path="wandb_export.json",
                role="run_record",
                file_sha256=sha256_file(export_path),
                bytes=export_path.stat().st_size,
            ),
            *[
                ArtifactRecord(
                    path=f"files/{record['path']}",
                    role="run_file",
                    file_sha256=record["sha256"],
                    bytes=record["bytes"],
                )
                for records in payload.get("downloads", {}).values()
                for record in records
                if "sha256" in record
            ],
        ],
        metrics={
            "project_run_count": payload["project"].get("runCount"),
            "n_sweeps": len(payload["sweeps"]),
            "n_runs_exported": payload["n_runs_exported"],
            "weights_recoverable_from_wandb": verdict.get("weights_recoverable_from_wandb"),
            "total_weight_files_found": verdict.get("total_weight_files_found"),
            "n_errors": len(payload["errors"]),
        },
        source=git_describe(REPO_ROOT),
        environment=capture_environment(),
        result_class="production",
        notes=(
            "Sweep configs, run configs and summary metrics exported from W&B. "
            "These are the hyperparameters bestcfg_policy.yml marks as "
            "unavailable from the repository. Includes a measured verdict on "
            "whether W&B holds any checkpoint files."
        ),
    )
    manifest.write(out / "manifest.json")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="directory to write the export into")
    parser.add_argument(
        "--verdict",
        action="store_true",
        help="only report whether W&B holds checkpoint files, and exit",
    )
    parser.add_argument("--event", default="push", choices=["push", "workflow_dispatch"])
    parser.add_argument("--max-runs", type=int, default=200)
    parser.add_argument(
        "--download",
        action="append",
        default=[],
        metavar="RUN",
        help="also download this run's config.yaml, metadata and tox21 score CSVs; repeatable",
    )
    args = parser.parse_args(argv)

    target = sweep_targets(args.event)
    print(f"entity/project : {target['entity']}/{target['project']}")
    print(f"sweeps         : {', '.join(target['sweeps']) or '<none found>'}")

    if args.verdict:
        verdict = weights_verdict(target["entity"], target["project"])
        print(f"\nweight files found: {verdict['total_weight_files_found']}")
        for stage, info in verdict["per_stage"].items():
            if "error" in info:
                print(f"  {stage:9s}: error: {info['error']}")
                continue
            print(
                f"  {stage:9s}: {info['runs_inspected']:3d} runs, "
                f"{info['files_seen']:5d} files, "
                f"{len(info['weight_files'])} with a weight extension"
            )
        print(
            "\nverdict: weights are "
            + ("RECOVERABLE" if verdict["weights_recoverable_from_wandb"] else "NOT recoverable")
            + " from W&B"
        )
        return 0

    if not args.out:
        parser.error("--out is required unless --verdict is given")

    payload = export(
        args.out,
        event_name=args.event,
        max_runs=args.max_runs,
        download_runs=tuple(args.download),
    )
    print(f"project runs   : {payload['project'].get('runCount')}")
    print(f"runs exported  : {payload['n_runs_exported']}")
    for sweep_id, sweep in payload["sweeps"].items():
        print(f"  sweep {sweep_id}: {sweep.get('runCount')} runs, state={sweep.get('state')}")
    verdict = payload.get("weights_verdict", {})
    if verdict:
        print(f"weight files   : {verdict['total_weight_files_found']}")
    for run_name, records in payload.get("downloads", {}).items():
        got = [r for r in records if "sha256" in r]
        print(f"  downloaded {len(got)} file(s) from {run_name}")
        for record in got:
            print(f"    {record['file']}  {record['bytes']} B  {record['sha256'][:16]}")
    if payload["errors"]:
        print("errors:")
        for err in payload["errors"]:
            print(f"  {err}")
    print(f"wrote {Path(args.out) / 'wandb_export.json'}")
    return 0 if not payload["errors"] else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
