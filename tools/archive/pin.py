"""Pin the commit and the effective config for a run.

The manuscript runs were launched by ``.github/workflows/ci-vast.yml``, which
feeds ``scripts/ci/train_jepa_ci.yml`` through shell parameter expansion.  Almost
every hyperparameter in that YAML is written ``${VAR:-default}``, so "the
published config" is not a file you can read: it is the YAML *plus* the
workflow's ``env:`` block *plus* whatever the runtime supplied.

This module resolves as much of that as the repository can supply and, just as
importantly, reports what it cannot.  Three categories come out:

``pinned``      resolved to a concrete value from the repository alone.
``runtime``     supplied by the execution context (run ids, secrets, dispatch
                inputs).  Reproducible only if recorded at run time.
``unpinnable``  sourced from the W&B hyperparameter sweep, per
                ``scripts/ci/bestcfg_policy.yml``.  These are the values the
                repository genuinely does not contain.

The third category is the one that decides whether a rerun reproduces the paper
or merely resembles it, so it is reported first and loudly.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from tools.archive.manifest import canonical_config_hash, git_describe

__all__ = [
    "PinReport",
    "WANDB_SWEEP_ENV_KEYS",
    "load_workflow_env",
    "pin_stage",
    "resolve_shell_expansions",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_CONFIG = REPO_ROOT / "scripts" / "ci" / "train_jepa_ci.yml"
BESTCFG_POLICY = REPO_ROOT / "scripts" / "ci" / "bestcfg_policy.yml"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-vast.yml"

# Env keys whose values point at the W&B sweeps that chose the published
# hyperparameters. If these sweeps are unreachable, the "bestcfg_only" values
# below cannot be recovered from anywhere.
WANDB_SWEEP_ENV_KEYS = ("WANDB_SWEEP_ID1", "WANDB_SWEEP_ID2", "WANDB_ENTITY", "WANDB_PROJECT")

_SHELL_VAR = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^{}]*))?\}")
_GH_EXPR = re.compile(r"^\$\{\{(?P<body>.*)\}\}$", re.DOTALL)


class Unresolved(str):
    """A value the repository cannot supply, carrying its reason.

    Subclasses :class:`str` so it survives YAML round-tripping and JSON dumps
    without special-casing, while remaining identifiable by ``isinstance``.
    """

    reason: str

    def __new__(cls, raw: str, reason: str) -> "Unresolved":
        obj = super().__new__(cls, raw)
        obj.reason = reason
        return obj


def _evaluate_github_expression(body: str, *, event_name: str) -> tuple[bool, Any]:
    """Resolve the narrow set of GitHub expression shapes this workflow uses.

    Returns ``(resolved, value)``.  Anything outside the recognised shapes is
    reported unresolved rather than guessed, because a wrong guess here silently
    changes what gets pinned.
    """

    text = " ".join(body.split())

    if text.startswith("secrets."):
        return True, Unresolved(f"${{{{ {text} }}}}", "secret, never recorded in an archive")
    if text.startswith("github.run_id"):
        return True, Unresolved(f"${{{{ {text} }}}}", "per-run identifier assigned by GitHub")

    # Shape: <condition> && <A> || <B>
    match = re.match(r"^(?P<cond>.+?)\s&&\s(?P<a>.+?)\s\|\|\s(?P<b>.+)$", text)
    if not match:
        return False, None

    cond = match.group("cond").strip()
    branch_true = match.group("a").strip().strip("'\"")
    branch_false = match.group("b").strip().strip("'\"")

    # Every condition in this workflow is gated on the trigger. On a push the
    # trigger term alone settles it: a disjunction containing
    # ``event_name != 'workflow_dispatch'`` is true, and a conjunction headed by
    # ``event_name == 'workflow_dispatch'`` is false, whatever the other terms
    # say. Under workflow_dispatch the other terms (dispatch inputs) decide, and
    # those are not in the repository, so the value is reported unresolved.
    verdict: bool | None = None
    if event_name == "push":
        if "github.event_name != 'workflow_dispatch'" in cond:
            verdict = True
        elif "github.event_name == 'workflow_dispatch'" in cond:
            verdict = False
    elif cond == "github.event_name == 'workflow_dispatch'":
        verdict = True

    if verdict is None:
        return True, Unresolved(
            f"${{{{ {text} }}}}",
            f"condition depends on workflow_dispatch inputs under event {event_name!r}",
        )

    chosen = branch_true if verdict else branch_false
    if chosen.startswith("fromJSON(") or chosen.startswith("github."):
        return True, Unresolved(
            f"${{{{ {text} }}}}", "depends on workflow_dispatch inputs supplied at launch"
        )
    return True, chosen


def load_workflow_env(
    workflow_path: str | Path = WORKFLOW, *, event_name: str = "push"
) -> dict[str, Any]:
    """Read the workflow's top-level ``env:`` block, resolved for ``event_name``."""

    raw = yaml.safe_load(Path(workflow_path).read_text(encoding="utf-8"))
    env_block = raw.get("env") or {}
    resolved: dict[str, Any] = {}
    for key, value in env_block.items():
        if not isinstance(value, str):
            resolved[key] = value
            continue
        expr = _GH_EXPR.match(value.strip())
        if not expr:
            resolved[key] = value
            continue
        ok, out = _evaluate_github_expression(expr.group("body"), event_name=event_name)
        resolved[key] = out if ok else Unresolved(value, "unrecognised GitHub expression")
    return resolved


def resolve_shell_expansions(node: Any, env: dict[str, Any]) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` throughout a parsed YAML tree."""

    if isinstance(node, dict):
        return {k: resolve_shell_expansions(v, env) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_shell_expansions(v, env) for v in node]
    if not isinstance(node, str):
        return node

    # A value that is exactly one variable keeps its resolved type/marker;
    # embedded variables are substituted textually.
    whole = _SHELL_VAR.fullmatch(node.strip())
    if whole:
        name = whole.group("name")
        default = whole.group("default")
        if name in env:
            # Including an Unresolved value: the workflow sets this variable, so
            # the YAML default is not what runs, and the reason travels with it.
            return env[name]
        if default is not None:
            return resolve_shell_expansions(default, env) if "${" in default else default
        return Unresolved(node, f"environment variable {name} is unset and has no default")

    def _sub(match: re.Match[str]) -> str:
        name = match.group("name")
        default = match.group("default")
        if name in env and not isinstance(env[name], Unresolved):
            return str(env[name])
        if default is not None:
            return default
        return match.group(0)

    return _SHELL_VAR.sub(_sub, node)


def _bestcfg_keys(stage: str, policy_path: str | Path = BESTCFG_POLICY) -> set[str]:
    policy = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8")) or {}
    keys: set[str] = set(policy.get("default", {}).get("bestcfg_only", []) or [])
    keys |= set((policy.get(stage) or {}).get("bestcfg_only", []) or [])
    return keys


def _walk(node: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk(value, f"{prefix}[{index}]")
    else:
        yield prefix, node


@dataclass
class PinReport:
    """The outcome of pinning one stage."""

    stage: str
    source: dict[str, Any]
    config: dict[str, Any]
    config_sha256: str
    pinned: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, str] = field(default_factory=dict)
    unpinnable: dict[str, str] = field(default_factory=dict)
    sweep_pointers: dict[str, Any] = field(default_factory=dict)

    @property
    def is_fully_pinned(self) -> bool:
        return not self.unpinnable and not self.runtime

    def to_json(self) -> str:
        return json.dumps(
            {
                "stage": self.stage,
                "source": self.source,
                "config": self.config,
                "config_sha256": self.config_sha256,
                "pinned": self.pinned,
                "runtime": self.runtime,
                "unpinnable": self.unpinnable,
                "sweep_pointers": self.sweep_pointers,
                "is_fully_pinned": self.is_fully_pinned,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )

    def summary_lines(self) -> list[str]:
        lines = [
            f"stage              : {self.stage}",
            f"commit             : {self.source.get('commit')}"
            + ("  (DIRTY TREE)" if self.source.get("dirty") else ""),
            f"config sha256      : {self.config_sha256}",
            f"pinned values      : {len(self.pinned)}",
            f"runtime-supplied   : {len(self.runtime)}",
            f"NOT pinnable       : {len(self.unpinnable)}",
        ]
        if self.unpinnable:
            lines.append("")
            lines.append(
                "These hyperparameters came from the W&B sweep, not the repository. "
                "A rerun without them is a new experiment, not a reproduction:"
            )
            for key, reason in sorted(self.unpinnable.items()):
                lines.append(f"  - {key}: {reason}")
            lines.append("")
            lines.append("Sweep pointers recorded in the workflow:")
            for key, value in sorted(self.sweep_pointers.items()):
                lines.append(f"  - {key} = {value}")
        return lines


def pin_stage(
    stage: str,
    *,
    stage_config_path: str | Path = STAGE_CONFIG,
    workflow_path: str | Path = WORKFLOW,
    policy_path: str | Path = BESTCFG_POLICY,
    event_name: str = "push",
    extra_env: dict[str, Any] | None = None,
) -> PinReport:
    """Resolve one stage's effective config and classify every value."""

    stage_yaml = yaml.safe_load(Path(stage_config_path).read_text(encoding="utf-8")) or {}
    if stage not in stage_yaml:
        raise KeyError(
            f"stage {stage!r} not in {stage_config_path}; known: "
            f"{sorted(k for k in stage_yaml if not k.startswith('common'))}"
        )

    env = load_workflow_env(workflow_path, event_name=event_name)
    if extra_env:
        env.update(extra_env)

    resolved = resolve_shell_expansions(stage_yaml[stage], env)
    bestcfg = _bestcfg_keys(stage, policy_path)

    pinned: dict[str, Any] = {}
    runtime: dict[str, str] = {}
    unpinnable: dict[str, str] = {}

    for path, value in _walk(resolved):
        leaf = path.split(".")[-1].split("[")[0]
        if leaf in bestcfg:
            unpinnable[path] = (
                "declared bestcfg_only in bestcfg_policy.yml, so it is read from the "
                "exported best-config produced by the W&B sweep at run time"
            )
            continue
        if isinstance(value, Unresolved):
            runtime[path] = value.reason
            continue
        pinned[path] = value

    # Keys the stage YAML never mentions but the policy says the stage consumes
    # from the best-config are still unpinnable; record them so the gap is the
    # full gap, not only the part that happens to appear in the YAML.
    mentioned = {p.split(".")[-1].split("[")[0] for p, _ in _walk(resolved)}
    for key in sorted(bestcfg - mentioned):
        unpinnable[f"{stage}.<bestcfg>.{key}"] = (
            "consumed from the exported best-config; absent from the stage YAML entirely"
        )

    sweep_pointers = {
        key: env.get(key) for key in WANDB_SWEEP_ENV_KEYS if key in env
    }
    sweep_pointers["CI_PHASE1_FORCE_REUSE_GRID"] = env.get("CI_PHASE1_FORCE_REUSE_GRID")
    sweep_pointers["CI_PHASE2_FORCE_REUSE_PHASE2_IDS"] = env.get(
        "CI_PHASE2_FORCE_REUSE_PHASE2_IDS"
    )
    sweep_pointers["GRID_MODE"] = env.get("GRID_MODE")

    config = json.loads(json.dumps(resolved, default=str))
    return PinReport(
        stage=stage,
        source=git_describe(REPO_ROOT),
        config=config,
        config_sha256=canonical_config_hash(config),
        pinned=pinned,
        runtime=runtime,
        unpinnable=unpinnable,
        sweep_pointers=sweep_pointers,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="tox21",
        help="stage block in scripts/ci/train_jepa_ci.yml (pretrain, finetune, bench, tox21, grid_search)",
    )
    parser.add_argument(
        "--event",
        default="push",
        choices=["push", "workflow_dispatch"],
        help="which trigger to resolve the workflow env for (the manuscript runs used push)",
    )
    parser.add_argument("--out", help="write the full pin report as JSON to this path")
    args = parser.parse_args(argv)

    report = pin_stage(args.stage, event_name=args.event)
    print("\n".join(report.summary_lines()))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report.to_json(), encoding="utf-8")
        print(f"\nwrote {args.out}")
    # Non-zero when the config is not fully pinned, so a launch script can stop.
    return 0 if report.is_fully_pinned else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
