from unittest.mock import Mock

import pytest
from pdf2zh_next import pool_runtime
from pdf2zh_next import prepared_worker as worker


@pytest.fixture
def spare(monkeypatch):
    parts = tuple(Mock() for _ in range(5))
    monkeypatch.setattr(worker, "_idle", parts)
    yield parts
    worker.close()


def test_claim_passes_job_settings_once(spare, monkeypatch, tmp_path):
    process, pipe, progress, cancel, logs = spare
    monkeypatch.setenv("ZOTERO_PDF2ZH_LAYOUT_CACHE", "1-" + "a" * 64)
    pdf = tmp_path / "paper.pdf"
    assert worker.claim(str, "settings", pdf, tmp_path) == (process, progress, cancel, logs)
    target, settings, file, directory, env = pipe.send.call_args.args[0]
    assert (target, settings, file, directory) == (str, "settings", pdf, tmp_path)
    assert env["ZOTERO_PDF2ZH_LAYOUT_CACHE"] == "1-" + "a" * 64
    pipe.close.assert_called_once()
    assert worker.claim(str, "second", pdf, None) is None
    worker.close()
    process.kill.assert_not_called()


def test_stale_worker_falls_back_before_dispatch(spare):
    process, pipe, progress, cancel, logs = spare
    process.is_alive.return_value = False
    assert worker.claim(str, None, None, None) is None
    pipe.send.assert_not_called()
    for channel in (pipe, progress, cancel, logs):
        channel.close.assert_called_once()


def test_broken_worker_after_dispatch_is_not_retried(spare):
    process, pipe, *_ = spare
    pipe.send.side_effect = BrokenPipeError
    with pytest.raises(BrokenPipeError):
        worker.claim(str, None, None, None)
    pipe.send.assert_called_once()
    process.kill.assert_called_once()
    assert worker._idle is None


def test_prepared_model_has_one_owner(monkeypatch):
    model = object()
    monkeypatch.setattr(worker, "_layout", model)
    pool = pool_runtime.PoolLayoutModel()
    assert pool.model is model and worker.take_layout() is None
    pool.close()
    assert pool.model is None
