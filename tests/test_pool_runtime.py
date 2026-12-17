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


def test_layout_permit_creates_missing_state_directory(tmp_path, monkeypatch):
    from pdf2zh_next.pool_runtime import layout_permit

    lock_path = tmp_path / 'translated' / '.task-state' / 'layout.lock'
    monkeypatch.setenv('ZOTERO_PDF2ZH_LAYOUT_LOCK', str(lock_path))
    with layout_permit(lambda: pytest.fail('an unused slot should be available')):
        assert lock_path.is_file()


def test_two_ordinary_workers_can_enter_while_pool_slot_is_taken(tmp_path, monkeypatch):
    from pdf2zh_next.pool_runtime import layout_permit

    monkeypatch.setenv('ZOTERO_PDF2ZH_LAYOUT_LOCK', str(tmp_path / 'layout.lock'))
    monkeypatch.setenv('ZOTERO_PDF2ZH_LAYOUT_SLOTS', '1')
    ordinary = dict(os.environ, ZOTERO_PDF2ZH_LAYOUT_STATE=str(tmp_path))
    ordinary.pop('ZOTERO_PDF2ZH_LAYOUT_LOCK')
    ordinary.pop('ZOTERO_PDF2ZH_LAYOUT_SLOTS')
    with layout_permit(lambda: pytest.fail('pool slot already occupied')):
        ready = [tmp_path / str(i) for i in range(2)]
        workers = [_layout_worker(path, ordinary) for path in ready]
        try:
            end = time.monotonic() + 10
            while not all(path.exists() for path in ready):
                assert all(p.poll() is None for p in workers) and time.monotonic() < end
                time.sleep(.05)
        finally:
            for worker in workers:
                worker.communicate(timeout=5)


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
        'import sys, pathlib\n'
        'from pdf2zh_next.pool_runtime import configure_job\n'
        'from pdf2zh_next.translator.cache import TranslationCache\n'
        'configure_job(sys.argv[1], sys.argv[2])\n'
        'cache = TranslationCache("openai", {"model":"same"})\n'
        'assert cache.get("input") is None\n'
        'cache.set("input", sys.argv[1])\n'
        'assert cache.get("input") == sys.argv[1]\n'
    )
    for name in ('a', 'b'):
        folder = tmp_path / f'pdf2zh-config-{name}-123'
        folder.mkdir()
        config = folder / 'config.toml'
        config.write_text(f'[openaicompatible_detail]\nopenai_compatible_base_url="http://127.0.0.1:8855/internal/pool/{name}/v1"\nopenai_compatible_api_key="temporary"')
        subprocess.run(
            [sys.executable, '-c', code, name, str(config)],
            check=True,
            timeout=25,
            env=dict(
                os.environ, ZOTERO_PDF2ZH_JOB_DIR=str(tmp_path / "stale"), USERPROFILE=str(tmp_path), HOME=str(tmp_path)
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


def test_imports_ignore_stale_job_and_have_no_directory_side_effects(tmp_path):
    code = '''
import os, pathlib
from pdf2zh_next import const, pool_runtime
from pdf2zh_next.translator import cache
assert pool_runtime.job_directory() is None
assert not const.DEFAULT_CONFIG_DIR.exists()
assert not (pathlib.Path.home() / '.cache' / 'pdf2zh_next').exists()
'''
    subprocess.run([sys.executable, '-c', code], check=True, timeout=30, env=dict(
        os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), ZOTERO_PDF2ZH_JOB_DIR=str(tmp_path / 'stale')))
    assert not (tmp_path / 'stale').exists()


def test_pool_requires_owned_absolute_config_and_matching_callback(tmp_path):
    from pdf2zh_next import pool_runtime
    path = tmp_path / 'pdf2zh-config-job-xyz' / 'config.toml'
    path.parent.mkdir()
    path.write_text('[openaicompatible_detail]\nopenai_compatible_base_url="http://127.0.0.1:8888/internal/pool/different/v1"')
    for file in ['relative.toml', str(path)]:
        with pytest.raises(ValueError):
            pool_runtime.configure_job('job', file)
    assert pool_runtime.job_directory() is None


def test_cache_switches_do_not_reuse_a_previous_job_database(tmp_path):
    code = """
from pathlib import Path
import sys
from pdf2zh_next.pool_runtime import set_worker_directory
from pdf2zh_next.translator.cache import TranslationCache
caches = []
for name in ('one', 'two', None):
    set_worker_directory(Path(sys.argv[1]) / name if name else None)
    cache = TranslationCache('same')
    assert cache.get('sample') is None
    cache.set('sample', name or 'ordinary')
    assert cache.get('sample') == (name or 'ordinary')
    caches.append(cache)
assert [c.get('sample') for c in caches] == ['one', 'two', 'ordinary']
"""
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], check=True, timeout=30,
                   env=dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path)))
