"""The pretrain collector's tar fallback put directories in the wrong place.

``tar -cf - /abs/path`` stores its members as ``abs/path/...`` -- tar strips
only the leading slash -- so extracting that stream rebuilt the entire remote
hierarchy under the destination:

    <dest>/srv/mjepa/experiments/<id>/graphs/...

instead of ``<dest>/graphs/...`` where the rsync, scp and local-cp branches all
put it. The fallback runs only when rsync and scp have both failed, which is
why nobody saw it.

The stub ``ssh`` here reads stdin *only* for the ``bash -s`` commands that the
script genuinely pipes a heredoc into, and checks which command it was handed
before reading. The equivalent stub in ``test_phase2_artifacts.py`` reads stdin
unconditionally whenever it is not a tty, which blocks forever under pytest;
that test is a known hang.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
COLLECTOR = REPO_ROOT / "scripts" / "ci" / "collect-pretrain-artifacts.sh"

# A prefix that does not exist on the test machine, so the script's
# ``if [[ -e "$remote_path" ]]`` local shortcut cannot swallow the call and the
# real ssh path is exercised.
REMOTE_PREFIX = "/remote-mjepa-does-not-exist"


def _write_stub(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _make_stubs(stub_dir: pathlib.Path, real_root: pathlib.Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)

    _write_stub(
        stub_dir / "ssh",
        f"""#!/usr/bin/env bash
# Drop the transport options and the user@host argument, map the fake remote
# prefix onto the real directory, then run the command locally.
#
# Options only ever precede the host, so stop stripping at the first
# non-option argument. Stripping every "-*" would also eat the command's own
# flags -- it turns `bash -s -- /path` into `bash /path`, which then tries to
# execute the directory as a script.
while (($#)); do
  case "$1" in
    -i|-p|-o|-l|-b|-c|-D|-E|-F|-I|-J|-L|-m|-O|-Q|-R|-S|-W|-w)
      shift 2; continue ;;
    -*) shift; continue ;;
    *) break ;;
  esac
done
if (($# < 2)); then exit 0; fi
shift            # the user@host argument
cmd=("$@")

joined="${{cmd[*]}}"
joined="${{joined//{REMOTE_PREFIX}/{real_root}}}"

# Only these are given a heredoc by the script. Read stdin for them and for
# nothing else, so no invocation can block waiting on a pipe that never comes.
if [[ "${{cmd[0]}}" == bash ]]; then
  payload="$(cat)"
  exec bash -c "$joined" <<<"$payload"
fi
exec bash -c "$joined" </dev/null
""",
    )

    # Unusable, so copy_with_rsync is 0 and the script moves on to scp.
    _write_stub(
        stub_dir / "rsync",
        "#!/usr/bin/env bash\nexit 1\n",
    )
    # Fails, so directory copies fall through to the tar stream under test.
    _write_stub(stub_dir / "scp", "#!/usr/bin/env bash\nexit 1\n")


@pytest.fixture
def remote(tmp_path):
    """A plausible remote experiment root, holding two directories."""

    root = tmp_path / "real_remote"
    (root / "graphs").mkdir(parents=True)
    (root / "graphs" / "loss_curve.png").write_bytes(b"\x89PNG" + b"\x00" * 64)
    (root / "graphs" / "nested").mkdir()
    (root / "graphs" / "nested" / "deep.svg").write_text("<svg/>", encoding="utf-8")
    (root / "reports").mkdir()
    (root / "reports" / "summary.json").write_text('{"ok": true}', encoding="utf-8")
    return root


def _run(tmp_path, real_root, dest):
    stub_dir = tmp_path / "stubs"
    _make_stubs(stub_dir, real_root)
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(
        {
            "PATH": f"{stub_dir}:{env['PATH']}",
            "SSH_KEY": "dummy",
            "VAST_USER": "user",
            "VAST_HOST": "host",
            "VAST_PORT": "22",
            "PRETRAIN_EXPERIMENT_ROOT": REMOTE_PREFIX,
            "HOME": str(home),
        }
    )
    return subprocess.run(
        ["bash", str(COLLECTOR), str(dest)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=300,
    )


def test_tar_fallback_places_directories_beside_the_other_artifacts(tmp_path, remote):
    dest = tmp_path / "out"
    proc = _run(tmp_path, remote, dest)

    # The collector is best-effort about missing files; what matters is where
    # the directories it did copy ended up.
    assert (dest / "graphs" / "loss_curve.png").is_file(), proc.stderr[-3000:]
    assert (dest / "graphs" / "nested" / "deep.svg").is_file()
    assert (dest / "reports" / "summary.json").is_file()


def test_tar_fallback_does_not_rebuild_the_remote_path_hierarchy(tmp_path, remote):
    """The actual defect: members stored as ``abs/path/...`` were extracted
    verbatim, burying the files under a replica of the remote tree."""

    dest = tmp_path / "out"
    _run(tmp_path, remote, dest)

    stray = [
        p.relative_to(dest).as_posix()
        for p in dest.rglob("loss_curve.png")
        if p.relative_to(dest).as_posix() != "graphs/loss_curve.png"
    ]
    assert stray == [], f"file also landed at unexpected paths: {stray}"

    # The first component of the fake remote prefix must not appear as a
    # directory in the destination.
    first_component = REMOTE_PREFIX.lstrip("/").split("/")[0]
    assert not (dest / first_component).exists(), (
        f"the remote hierarchy was rebuilt under {dest / first_component}"
    )


def test_the_tar_stream_was_the_branch_that_ran(tmp_path, remote):
    """Guards the test itself: if rsync or scp had succeeded, these tests
    would pass without exercising the fallback at all."""

    dest = tmp_path / "out"
    proc = _run(tmp_path, remote, dest)
    assert "used tar stream for directory" in proc.stderr
    assert "used rsync for" not in proc.stderr
    assert "used scp for directory" not in proc.stderr
