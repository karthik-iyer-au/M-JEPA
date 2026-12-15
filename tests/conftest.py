import importlib
import os
import shutil
import sys
import os
import sys
import shutil
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(Path(__file__).resolve().parent.parent))


def pytest_addoption(parser):
    """Allow parsing ``--cov`` flags even when pytest-cov is absent."""

    try:
        import pytest_cov  # type: ignore  # noqa: F401
    except Exception:
        group = parser.getgroup("cov", "coverage reporting")
        group.addoption(
            "--cov",
            action="append",
            default=[],
            metavar="PATH",
            help="No-op placeholder because pytest-cov is not installed.",
        )
        group.addoption(
            "--cov-report",
            action="append",
            default=[],
            metavar="TYPE",
            help="No-op placeholder because pytest-cov is not installed.",
        )
        group.addoption(
            "--cov-fail-under",
            action="store",
            default=0,
            metavar="MIN",
            type=int,
            help="No-op placeholder because pytest-cov is not installed.",
        )


# conftest.py (append)
import importlib, sys, types


# --------------------------------------------------------
# adding this to support MurckoScaffold failures  in moleculenet_dc tests
def pytest_sessionstart(session):

    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold as MS
        if not hasattr(MS, "MurckoScaffoldSmiles"):

            def MurckoScaffoldSmiles(*, smiles=None, mol=None, includeChirality=False):
                if mol is None:
                    if smiles is None:
                        raise ValueError("Provide SMILES or mol")
                    mol = Chem.MolFromSmiles(smiles)
                scaf = MS.GetScaffoldForMol(mol)
                return Chem.MolToSmiles(scaf, isomericSmiles=includeChirality)
            
            MS.MurckoScaffoldSmiles = MurckoScaffoldSmiles
    except Exception:
        # If RDKit isn't present at all, relevant tests will skip/fail as usual.
        pass

@pytest.fixture(autouse=True)
def _safe_grid_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GRID_DIR", str(tmp_path / "grid"))

@pytest.fixture(autouse=True)
def _safe_log_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))

@pytest.fixture(autouse=True)
def _writable_data_dir(tmp_path, monkeypatch):
    """
    Ensure every test (and its subprocesses) write under a per-test folder,
    never /data.
    """
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / ".cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))

@pytest.fixture(scope="session")
def tiny_parquet(tmp_path_factory):
    # Create a tiny parquet with just a few SMILES
    pd = pytest.importorskip("pandas")
    p = tmp_path_factory.mktemp("data") / "tiny.parquet"
    df = pd.DataFrame(
        {
            "smiles": [
                "CCO",
                "CCC",
                "CCN",
                "c1ccccc1",
                "COC",
                "CCCl",
                "CNC",
            ]
        }
    )
    try:
        df.to_parquet(p, index=False)
    except Exception:
        # If pyarrow/fastparquet not installed, fall back to csv;
        # tests will handle this gracefully.
        p = p.with_suffix(".csv")
        df.to_csv(p, index=False)
    return p


@pytest.fixture(scope="session")
def toy_smiles():
    return ["CCO", "CCC", "CCN", "c1ccccc1", "COC", "CCCl", "CNC"]


@pytest.fixture(scope="session")
def wb():
    import contextlib
    import os

    wandb = pytest.importorskip("wandb")

    project = os.getenv("WANDB_PROJECT", "m-jepa")
    mode = "online" if os.getenv("WANDB_API_KEY") else "offline"

    # self-heal if another test has finished our run
    if wandb.run is None:
        wandb.init(
            project=project,
            mode=mode,
            reinit="return_previous",
            settings=wandb.Settings(start_method="thread"),
        )
   

    # Optional: belt-and-suspenders assert so failures point here
    assert wandb.run is not None, "wandb.init() did not create a run"

    yield wandb
    with contextlib.suppress(Exception):
        wandb.finish()


_ARTIFACT_DIRS = ("outputs", "reports", "ckpts", "analysis", "cache", "wandb")


def _tracked_by_git(path: Path) -> bool:
    """True when ``path`` holds files committed to the repository it sits in.

    Resolved from the working directory, because that is where the cleanup
    below resolves ``path``. A directory outside any git checkout reports
    False; the "existed before the session" guard covers that case.
    """

    import subprocess

    try:
        out = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", str(path)],
            capture_output=True,
            text=True,
            cwd=Path.cwd(),
        )
    except Exception:
        return False
    return out.returncode == 0


@pytest.fixture(scope="session", autouse=True)
def clean_artifacts():
    """Remove artifact directories the suite itself created.

    This used to ``rmtree`` every name in ``_ARTIFACT_DIRS`` unconditionally,
    relative to the working directory. Run from the repository root that
    deleted the committed ``reports/`` tree -- including
    ``reports/ig_grid_data/ig_grid_snapshot.tgz``, which exists precisely so the
    IG-ablation evidence survives container reclamation, and the round-2
    response letter. On a Vast instance it also deleted live stage outputs.

    Two guards now apply: a directory is removed only if it did not exist when
    the session started, and never if git tracks files under it.
    """

    pre_existing = {d for d in _ARTIFACT_DIRS if Path(d).exists()}
    yield
    for name in _ARTIFACT_DIRS:
        path = Path(name)
        if not path.exists():
            continue
        if name in pre_existing:
            continue
        if _tracked_by_git(path):
            continue
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _suite_default_ddp_off(monkeypatch):
    monkeypatch.setenv("DISABLE_DDP", "1")