import os
import subprocess
import sys
import time

import pytest


def _layout_worker(ready, env=None):
    # Windows venv python.exe may be a launcher. Exit the interpreter that
    # holds the lock, so the test never leaves a live worker behind.
    code = (
        'from pdf2zh_next.pool_runtime import layout_permit\n'
        'import pathlib, sys, os\n'
        'with layout_permit(lambda: None):\n'
        '    pathlib.Path(sys.argv[1]).touch()\n'
        '    sys.stdin.buffer.read(1)\n'
        '    os._exit(0)\n'
    )
    return subprocess.Popen([sys.executable, '-c', code, str(ready)], env=env, stdin=subprocess.PIPE)


def test_layout_permit_is_released_after_worker_termination_and_on_errors(tmp_path):
    from pdf2zh_next.pool_runtime import layout_permit

    gate = tmp_path / 'layout.lock'
    env = dict(os.environ, ZOTERO_PDF2ZH_LAYOUT_LOCK=str(gate))
    first = _layout_worker(tmp_path / 'ready', env)
    try:
        end = time.monotonic() + 20
        while not (tmp_path / 'ready').exists():
            assert first.poll() is None and time.monotonic() < end
            time.sleep(0.05)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv('ZOTERO_PDF2ZH_LAYOUT_LOCK', str(gate))

            def stop():
                raise InterruptedError()

            with pytest.raises(InterruptedError), layout_permit(stop):
                pytest.fail('a second PDF entered inference')
    finally:
        first.communicate(timeout=5)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('ZOTERO_PDF2ZH_LAYOUT_LOCK', str(gate))
        with pytest.raises(ValueError), layout_permit(lambda: None):
            raise ValueError()
        with layout_permit(lambda: None):
            pass


def test_pool_cache_is_private_even_for_identical_sources(tmp_path):
    code = (
        'from pdf2zh_next.translator.cache import TranslationCache\n'
        'cache = TranslationCache("openai", {"model":"same"})\n'
        'assert cache.get("input") is None\n'
        'cache.set("input", "translation")\n'
    )
    for name in ('a', 'b'):
        folder = tmp_path / name
        subprocess.run(
            [sys.executable, '-c', code],
            check=True,
            timeout=25,
            env=dict(
                os.environ, ZOTERO_PDF2ZH_JOB_DIR=str(folder), USERPROFILE=str(tmp_path), HOME=str(tmp_path)
            ),
        )
        assert (folder / 'cache.v1.db').is_file()


def test_two_layout_permits_across_processes_block_a_third_and_recover(tmp_path, monkeypatch):
    from pdf2zh_next.pool_runtime import layout_permit

    monkeypatch.setenv('ZOTERO_PDF2ZH_LAYOUT_LOCK', str(tmp_path / 'layout.lock'))
    monkeypatch.setenv('ZOTERO_PDF2ZH_LAYOUT_SLOTS', '2')
    ready = [tmp_path / str(i) for i in range(2)]
    workers = [_layout_worker(path) for path in ready]

    def stop():
        raise InterruptedError()

    try:
        end = time.monotonic() + 10
        while not all(path.exists() for path in ready):
            assert all(p.poll() is None for p in workers) and time.monotonic() < end
            time.sleep(0.05)
        with pytest.raises(InterruptedError), layout_permit(stop):
            pytest.fail('a third PDF entered inference')
        workers[0].communicate(timeout=5)
        with layout_permit(stop):
            pass
    finally:
        for process in workers:
            if process.poll() is None:
                process.communicate(timeout=5)
