"""path_ready and missing_paths tell a missing file from an unreachable shared data root."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import config_utils  # noqa: E402
from hpc_common import missing_paths  # noqa: E402


class _Os:
    """`os` stand-in for config_utils: stat/scandir of `unreachable` paths fail, `flaky` ones fail n times."""

    def __init__(self, unreachable=(), flaky=None):
        self.unreachable = {os.path.normcase(str(p)) for p in unreachable}
        self.flaky = {os.path.normcase(str(p)): n for p, n in (flaky or {}).items()}

    def __getattr__(self, name):
        return getattr(os, name)

    def stat(self, path):
        key = os.path.normcase(str(path))
        if key in self.unreachable:
            raise FileNotFoundError(2, "The system cannot find the path specified", str(path))
        if self.flaky.get(key, 0) > 0:
            self.flaky[key] -= 1
            raise OSError(5, "Input/output error", str(path))
        return os.stat(path)

    def scandir(self, path):
        if os.path.normcase(str(path)) in self.unreachable:
            raise FileNotFoundError(2, "The system cannot find the path specified", str(path))
        return os.scandir(path)


def _forbid_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_utils, "UNREACHABLE_BACKOFF_S", (1000.0,))
    monkeypatch.setattr(config_utils.time, "sleep", lambda s: pytest.fail(f"waited {s} s"))


def test_existing_file_is_ready(tmp_path: Path) -> None:
    f = tmp_path / "waterdepth.tif"
    f.write_bytes(b"x")
    assert config_utils.path_ready(f)


def test_missing_file_in_reachable_folder_is_not_ready_without_waiting(tmp_path: Path, monkeypatch) -> None:
    _forbid_waiting(monkeypatch)
    assert not config_utils.path_ready(tmp_path / "waterdepth.tif")


def test_missing_file_under_folders_not_created_yet_is_not_ready_without_waiting(tmp_path: Path, monkeypatch) -> None:
    _forbid_waiting(monkeypatch)
    assert not config_utils.path_ready(tmp_path / "123" / "results" / "waterdepth.tif")


def test_unreachable_share_raises_after_the_backoff(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "123" / "waterdepth.tif"
    monkeypatch.setattr(config_utils, "os", _Os(unreachable=[target, *target.parents]))
    monkeypatch.setattr(config_utils, "UNREACHABLE_BACKOFF_S", (1.0, 2.0))
    pauses = []
    monkeypatch.setattr(config_utils.time, "sleep", pauses.append)
    with pytest.raises(OSError, match="shared data root"):
        config_utils.path_ready(target)
    assert pauses == [1.0, 2.0]


def test_blip_that_ends_reads_as_ready(tmp_path: Path, monkeypatch) -> None:
    f = tmp_path / "waterdepth.tif"
    f.write_bytes(b"x")
    monkeypatch.setattr(config_utils, "os", _Os(flaky={f: 1}))
    monkeypatch.setattr(config_utils, "UNREACHABLE_BACKOFF_S", (3.0,))
    pauses = []
    monkeypatch.setattr(config_utils.time, "sleep", pauses.append)
    assert config_utils.path_ready(f)
    assert pauses == [3.0]


def test_missing_paths_lists_each_folder_once_and_keeps_input_order(tmp_path: Path, monkeypatch) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "1.tif").write_bytes(b"")
    (b / "2.tif").write_bytes(b"")
    paths = [str(a / "1.tif"), str(a / "3.tif"), str(b / "2.tif"), str(b / "4.tif"), str(tmp_path / "c" / "5.tif")]
    listed = []
    real_listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda d: listed.append(d) or real_listdir(d))
    n, first = missing_paths(paths, limit=2)
    assert n == 3
    assert first == [paths[1], paths[3]]
    assert sorted(listed) == sorted([str(a), str(b), str(tmp_path / "c")])
