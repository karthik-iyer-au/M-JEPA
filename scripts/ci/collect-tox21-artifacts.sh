#!/usr/bin/env bash
set -euo pipefail

: "${SSH_KEY:?SSH_KEY secret required}"
: "${VAST_USER:?VAST_USER required}"
: "${VAST_HOST:?VAST_HOST required}"
: "${VAST_PORT:?VAST_PORT required}"
: "${EXPERIMENTS_ROOT:?EXPERIMENTS_ROOT required}"

stage_label="${1:-baseline}"
dest_root_input="${2:-${RUNNER_TEMP:-/tmp}/tox21_artifacts}"
if [[ -z "${dest_root_input}" ]]; then
  dest_root_input="${RUNNER_TEMP:-/tmp}/tox21_artifacts"
fi

dest_root="${dest_root_input%/}"
if [[ -n "${stage_label}" ]]; then
  dest_root="${dest_root}/${stage_label}"
fi
mkdir -p "$dest_root" ~/.ssh

key_path=~/.ssh/vast_key
trap 'rm -f "$key_path"' EXIT
if [[ "$SSH_KEY" != *$'\n' ]]; then
  printf '%s\n' "$SSH_KEY" >"$key_path"
else
  printf '%s' "$SSH_KEY" >"$key_path"
fi
chmod 600 "$key_path"

REMOTE="${VAST_USER}@${VAST_HOST}"
SSH_OPTS=(-i "$key_path" -p "$VAST_PORT" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
copy_with_rsync=0
rsync_path=""
if command -v rsync >/dev/null 2>&1; then
  rsync_path="$(command -v rsync)"
  if [[ -x "$rsync_path" ]] && rsync --version >/dev/null 2>&1; then
    copy_with_rsync=1
  else
    echo "[collect][warn] rsync present at ${rsync_path:-unknown} but unusable; falling back" >&2
  fi
else
  echo "[collect][warn] rsync unavailable; will use scp/ssh fallbacks" >&2
fi
RSYNC=(rsync -avz --chmod=ugo=rwX -e "ssh ${SSH_OPTS[*]}")
SCP=(scp -p -i "$key_path" -P "$VAST_PORT" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)

check_remote_reachable() {
  if ssh "${SSH_OPTS[@]}" "$REMOTE" "echo ok" >/dev/null 2>&1; then
    return 0
  fi

  echo "[collect][fatal] unable to reach ${REMOTE} via SSH on port ${VAST_PORT}; tox21 collector cannot proceed" >&2
  echo "[collect][hint] verify VAST_HOST/VAST_PORT and that the runner can reach the Vast machine" >&2
  exit 1
}

check_remote_reachable

remote_root="${EXP_ROOT:-}"
if [[ -z "$remote_root" ]]; then
  if [[ -n "${EXP_ID:-}" ]]; then
    remote_root="${EXPERIMENTS_ROOT%/}/${EXP_ID}"
  elif [[ -n "${PRETRAIN_EXP_ID:-}" ]]; then
    remote_root="${EXPERIMENTS_ROOT%/}/${PRETRAIN_EXP_ID}"
  else
    echo "[collect][fatal] unable to determine remote experiment root" >&2
    exit 2
  fi
fi
remote_root="${remote_root%/}"

remote_tox21="${TOX21_DIR:-}" 
if [[ -z "$remote_tox21" ]]; then
  remote_tox21="${remote_root}/tox21"
fi
remote_gate="${remote_root}/tox21_gate.env"
remote_logs="${LOG_DIR:-}" 
if [[ -z "$remote_logs" ]]; then
  remote_logs="${APP_DIR:-/srv/mjepa}/logs"
fi
remote_logs="${remote_logs%/}"

collect_dir() {
  local remote_path="$1"
  local local_path="$2"
  local label="$3"
  if [[ -z "$remote_path" ]]; then
    echo "[collect][warn] ${label}: remote path unset" >&2
    return 0
  fi
  if ! ssh "${SSH_OPTS[@]}" "$REMOTE" "test -d '$remote_path'" >/dev/null 2>&1; then
    echo "[collect][warn] ${label}: remote directory missing: $remote_path" >&2
    return 0
  fi
  mkdir -p "$local_path"
  if (( copy_with_rsync )); then
    if "${RSYNC[@]}" "$REMOTE:${remote_path%/}/" "$local_path/" >/dev/null 2>&1; then
      return 0
    fi
    echo "[collect][warn] ${label}: rsync failed for $remote_path; attempting scp" >&2
  else
    echo "[collect][warn] ${label}: rsync unavailable; attempting scp/ssh" >&2
  fi

  if command -v scp >/dev/null 2>&1; then
    if "${SCP[@]}" -r "$REMOTE:${remote_path%/}/." "$local_path/" >/dev/null 2>&1; then
      return 0
    fi
    echo "[collect][warn] ${label}: scp failed for $remote_path; attempting tar stream" >&2
  fi

  local parent="${remote_path%/*}" basename="${remote_path##*/}"
  [[ -z "$parent" || "$parent" == "$remote_path" ]] && parent="/"
  # The archive is rooted at "$basename/", while "$local_path" already names
  # that directory, so extracting as-is produced <local>/stage-outputs/
  # stage-outputs/... and downstream steps looking for the reports found an
  # empty directory. Strip the leading component so the contents land in
  # "$local_path" itself, matching what rsync and scp do.
  if ssh "${SSH_OPTS[@]}" "$REMOTE" "cd '$parent' && tar -cf - '$basename'" | tar -xf - --strip-components=1 -C "$local_path"; then
    return 0
  fi

  echo "[collect][warn] ${label}: all copy strategies failed for $remote_path" >&2
  return 0
}

collect_files_matching() {
  local remote_dir="$1"
  local local_dir="$2"
  shift 2
  local patterns=("$@")
  if [[ -z "$remote_dir" ]]; then
    return 0
  fi
  if ! ssh "${SSH_OPTS[@]}" "$REMOTE" "test -d '$remote_dir'" >/dev/null 2>&1; then
    return 0
  fi
  mkdir -p "$local_dir"
  if (( copy_with_rsync )); then
    local rsync_filters=()
    rsync_filters+=(--include='*/')
    local pattern
    for pattern in "${patterns[@]}"; do
      [[ -z "$pattern" ]] && continue
      rsync_filters+=(--include="$pattern")
    done
    rsync_filters+=(--exclude='*')
    if "${RSYNC[@]}" "${rsync_filters[@]}" "$REMOTE:${remote_dir%/}/" "$local_dir/" >/dev/null 2>&1; then
      return 0
    fi
    echo "[collect][warn] ${remote_dir}: rsync include filters failed; falling back to per-file copy" >&2
  fi
  local pattern
  for pattern in "${patterns[@]}"; do
    if [[ -z "$pattern" ]]; then
      continue
    fi
    local found=""
    if found=$(ssh "${SSH_OPTS[@]}" "$REMOTE" "cd '$remote_dir' && find . -maxdepth 1 \\( -type f -o -type l \\) -name '$pattern' -printf '%P\n'" 2>/dev/null); then
      if [[ -n "$found" ]]; then
        local rel
        while IFS= read -r rel; do
          [[ -z "$rel" ]] && continue
          local dest_path="${local_dir}/${rel}"
          mkdir -p "$(dirname "$dest_path")"
          # Best-effort: one unreadable report must not abandon the rest.
          copy_file "${remote_dir}/${rel}" "$dest_path" "${remote_dir}/${rel}" || true
        done <<<"$found"
      fi
    fi
  done
}

copy_file() {
  local remote_path="$1"
  local local_path="$2"
  local label="$3"
  if [[ -z "$remote_path" ]]; then
    return 0
  fi
  if ! ssh "${SSH_OPTS[@]}" "$REMOTE" "test -f '$remote_path'" >/dev/null 2>&1; then
    echo "[collect][warn] ${label}: remote file missing: $remote_path" >&2
    return 0
  fi
  mkdir -p "$(dirname "$local_path")"
  if (( copy_with_rsync )); then
    if "${RSYNC[@]}" "$REMOTE:${remote_path}" "$local_path" >/dev/null 2>&1; then
      return 0
    fi
    echo "[collect][warn] ${label}: rsync failed for $remote_path; attempting scp" >&2
  fi

  if command -v scp >/dev/null 2>&1; then
    if "${SCP[@]}" "$REMOTE:${remote_path}" "$local_path" >/dev/null 2>&1; then
      return 0
    fi
    echo "[collect][warn] ${label}: scp failed for $remote_path; attempting ssh stream" >&2
  fi

  # Stream to a temporary file, not to $local_path directly. The shell creates
  # and truncates the redirect target *before* ssh runs, so a mid-stream
  # failure would otherwise leave a truncated file where a complete one is
  # expected -- present, non-empty, and unloadable. Only a clean exit, with a
  # byte count matching the remote, is allowed to become the real file.
  local tmp_path="${local_path}.partial"
  if ssh "${SSH_OPTS[@]}" "$REMOTE" "cat '$remote_path'" >"$tmp_path"; then
    local remote_size local_size
    remote_size="$(ssh "${SSH_OPTS[@]}" "$REMOTE" "stat -c '%s' '$remote_path'" 2>/dev/null || true)"
    local_size="$(stat -c '%s' "$tmp_path" 2>/dev/null || echo "")"
    if [[ -n "$remote_size" && -n "$local_size" && "$remote_size" != "$local_size" ]]; then
      rm -f "$tmp_path"
      echo "[collect][warn] ${label}: ssh stream truncated for $remote_path (${local_size} of ${remote_size} bytes); discarded" >&2
      return 1
    fi
    mv -f "$tmp_path" "$local_path"
    local mtime
    mtime="$(ssh "${SSH_OPTS[@]}" "$REMOTE" "stat -c '%y' '$remote_path'" 2>/dev/null || true)"
    if [[ -n "$mtime" ]]; then
      touch -d "$mtime" "$local_path" 2>/dev/null || true
    fi
    echo "[collect] copied ${label} from $remote_path via ssh stream" >&2
    return 0
  fi
  rm -f "$tmp_path"

  echo "[collect][warn] ${label}: all copy strategies failed for $remote_path" >&2
  return 1
}

# Stage outputs (tox21_*.json) live under stage-outputs/
collect_dir "${remote_tox21}/stage-outputs" "$dest_root/stage-outputs" "stage-outputs"

# Integrated Gradients explanations live under tox21_dir/ig_explanations/<task>/.
collect_dir "${remote_tox21}/ig_explanations" "$dest_root/ig_explanations" "ig-explanations"

# Motif-level Integrated Gradients explanations live under tox21_dir/ig_motif_explanations/<task>/.
collect_dir "${remote_tox21}/ig_motif_explanations" "$dest_root/ig_motif_explanations" "ig-motif-explanations"

# Per-task CSV/JSON manifests and summary files at the root of tox21_dir.
collect_files_matching "$remote_tox21" "$dest_root" '*.json' '*.csv' '*.tsv'

# Copy logs directory within tox21_dir if present (e.g., calibrator or sweep traces).
collect_dir "${remote_tox21}/logs" "$dest_root/logs" "tox21-logs"

# Explicitly copy aggregated metrics CSVs when present.
copy_file "${remote_tox21}/tox21_pretrain_frozen_metrics.csv" "${dest_root}/tox21_pretrain_frozen_metrics.csv" "tox21-baseline-csv" || true
copy_file "${remote_tox21}/tox21_fine_tuned_metrics.csv" "${dest_root}/tox21_fine_tuned_metrics.csv" "tox21-eval-csv" || true

# Copy the tox21 gate env file for downstream steps.
copy_file "$remote_gate" "$dest_root/tox21_gate.env" "tox21-gate" || true

# Copy the aggregated tox21 log from the global LOG_DIR.
copy_file "${remote_logs}/tox21.log" "$dest_root/logs/tox21.log" "tox21-log" || true

# ---------------------------------------------------------------------------
# Fine-tuned weights.
#
# Everything above collects reports, metrics, explanations and logs -- enough
# to *report* a result, not enough to *reproduce* one. Without the fine-tuned
# checkpoints a green run proves only that the numbers were printed. The
# weights live under the finetune checkpoint root, laid out by
# scripts/commands/finetune.py as:
#
#   <ckpt_dir>/<assay>/seed_<seed>/ft_best.pt     <- the per-cell checkpoint
#   <ckpt_dir>/<assay>/seed_<seed>/ft_epoch_N.pt  <- per-epoch snapshots (bulk)
#   <ckpt_dir>/<assay>/head.pt                    <- link to the best head
#   <ckpt_dir>/<assay>/encoder_ft_<alias>.pt      <- exported fine-tuned encoder
#
# Per-epoch snapshots are excluded by default because they dominate the upload
# size and the best checkpoint supersedes them; set TOX21_COLLECT_EPOCH_CKPTS=1
# to include them.
# ---------------------------------------------------------------------------

remote_finetune="${FINETUNE_DIR:-}"
if [[ -z "$remote_finetune" ]]; then
  remote_finetune="${remote_root}/finetune"
fi
remote_finetune="${remote_finetune%/}"

weights_root="$dest_root/weights"

collect_weights() {
  local remote_path="$1"
  local local_path="$2"
  if ! ssh "${SSH_OPTS[@]}" "$REMOTE" "test -d '$remote_path'" >/dev/null 2>&1; then
    echo "[collect][warn] weights: remote checkpoint root missing: $remote_path" >&2
    return 0
  fi
  mkdir -p "$local_path"

  local includes=(--include='*/' --include='ft_best.pt' --include='head.pt' --include='encoder_ft*.pt' --include='calibrator*.json')
  if [[ "${TOX21_COLLECT_EPOCH_CKPTS:-0}" == "1" ]]; then
    includes+=(--include='ft_epoch_*.pt')
  fi
  includes+=(--exclude='*')

  if (( copy_with_rsync )); then
    if "${RSYNC[@]}" "${includes[@]}" "$REMOTE:${remote_path}/" "$local_path/" >/dev/null 2>&1; then
      echo "[collect] copied weights from $remote_path via rsync" >&2
      return 0
    fi
    echo "[collect][warn] weights: rsync failed for $remote_path; falling back to per-file copy" >&2
  fi

  # Per-file fallback: enumerate remotely, then copy each one. Unlike the
  # report helpers this reports failure, because a half-collected checkpoint
  # set is the exact condition this stage exists to catch.
  local patterns=(-name 'ft_best.pt' -o -name 'head.pt' -o -name 'encoder_ft*.pt' -o -name 'calibrator*.json')
  if [[ "${TOX21_COLLECT_EPOCH_CKPTS:-0}" == "1" ]]; then
    patterns+=(-o -name 'ft_epoch_*.pt')
  fi
  local found rc=0
  if found=$(ssh "${SSH_OPTS[@]}" "$REMOTE" "cd '$remote_path' && find . -type f \\( ${patterns[*]} \\) -printf '%P\n'" 2>/dev/null); then
    local rel
    while IFS= read -r rel; do
      [[ -z "$rel" ]] && continue
      if ! copy_file "${remote_path}/${rel}" "${local_path}/${rel}" "weights/${rel}"; then
        rc=1
      fi
    done <<<"$found"
  else
    echo "[collect][warn] weights: could not enumerate $remote_path" >&2
    return 1
  fi
  return "$rc"
}

weights_copy_rc=0
collect_weights "$remote_finetune" "$weights_root" || weights_copy_rc=$?

# Emit summary for debugging.
if command -v find >/dev/null 2>&1; then
  echo "[collect] contents of $dest_root:" >&2
  find "$dest_root" -maxdepth 2 -mindepth 1 -print >&2 || true
fi

# ---------------------------------------------------------------------------
# Gate: hash what was collected and fail if a declared weight is missing.
#
# TOX21_TASKS and TOX21_SEEDS declare the expected (assay, seed) grid. The
# expectation is declared, never inferred -- inferring it from what landed on
# disk would make a run that exported nothing "expect" nothing and pass, which
# is the defect this gate exists to close.
#
# Set TOX21_REQUIRE_WEIGHTS=0 to downgrade the gate to a warning. Do that only
# for a stage that genuinely trains nothing; a run whose numbers you intend to
# publish needs its weights.
# ---------------------------------------------------------------------------

verifier="$(dirname "${BASH_SOURCE[0]}")/verify_weight_export.py"
require_weights="${TOX21_REQUIRE_WEIGHTS:-1}"

if [[ ! -f "$verifier" ]]; then
  echo "[collect][warn] weight verifier not found at $verifier; skipping the weight gate" >&2
elif ! command -v python3 >/dev/null 2>&1; then
  echo "[collect][warn] python3 unavailable; skipping the weight gate" >&2
else
  mkdir -p "$weights_root"
  python3 "$verifier" manifest "$weights_root" || true

  verify_args=(verify "$weights_root")
  if [[ -n "${TOX21_TASKS:-}" && -n "${TOX21_SEEDS:-}" ]]; then
    # Strongest form: every (assay, seed) cell must be present.
    verify_args+=(--assays "${TOX21_TASKS}" --seeds "${TOX21_SEEDS}")
  elif [[ -n "${TOX21_TASKS:-}" ]]; then
    # The seed grid lives in the stage config rather than the workflow, so the
    # assay list alone is the usual declaration. Each assay must still have
    # produced at least one checkpoint.
    verify_args+=(--assays "${TOX21_TASKS}")
    echo "[collect] TOX21_SEEDS unset: requiring at least one checkpoint per declared assay. Set TOX21_SEEDS to require the full grid." >&2
  else
    echo "[collect][warn] TOX21_TASKS unset: the gate can only check that *some* checkpoints were collected, not that every assay is present. Set TOX21_TASKS to make the assay list a hard requirement." >&2
  fi
  if [[ "$require_weights" != "1" ]]; then
    verify_args+=(--allow-empty)
  fi

  verify_rc=0
  python3 "$verifier" "${verify_args[@]}" || verify_rc=$?

  if (( verify_rc != 0 || weights_copy_rc != 0 )); then
    if [[ "$require_weights" == "1" ]]; then
      echo "[collect][fatal] fine-tuned weights are missing or incomplete for stage '${stage_label}'; failing so the run is not recorded as reproducible" >&2
      exit 4
    fi
    echo "[collect][warn] weight export incomplete (TOX21_REQUIRE_WEIGHTS=${require_weights}); continuing" >&2
  fi
fi
