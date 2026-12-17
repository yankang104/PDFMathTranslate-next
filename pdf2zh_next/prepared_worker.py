"""One supervised Windows worker per PDF. No listener or reusable job state."""

import logging
import multiprocessing as mp
import os
from contextlib import nullcontext

logger = logging.getLogger(__name__)
_idle = None
_layout = None


def take_layout():
    global _layout
    model, _layout = _layout, None
    return model


def _serve(control, progress, cancel, logs):
    global _layout
    from babeldoc.assets import assets
    from babeldoc.docvision.base_doclayout import DocLayoutModel

    from pdf2zh_next import high_level  # noqa: F401 - pre-import before receiving a job

    with assets.verification_scope():
        assets.warmup()
        _layout = DocLayoutModel.load_available()
        control.send('ready')
        try:
            target, settings, file, directory, env = control.recv()
        except EOFError:
            return
        finally:
            control.close()
        os.environ.clear()
        os.environ.update(env)
        target(settings, file, progress, cancel, logs, directory)


def prepare():
    global _idle
    if _idle is not None:
        raise RuntimeError('A spare translation worker already exists')
    ctx = mp.get_context('spawn')
    progress, send = ctx.Pipe(duplex=False)
    recv, cancel = ctx.Pipe(duplex=False)
    parent, child = ctx.Pipe()
    logs = ctx.Queue()
    worker = ctx.Process(target=_serve, args=(child, send, recv, logs))
    worker.start()
    child.close()
    send.close()
    recv.close()
    _idle = worker, parent, progress, cancel, logs
    try:
        if not parent.poll(60) or parent.recv() != 'ready':
            raise RuntimeError('Translation worker was not ready')
    except BaseException:
        close()
        raise


def close():
    global _idle
    if _idle is None:
        return
    (worker, parent, progress, cancel, logs), _idle = _idle, None
    parent.close()
    worker.join(2)
    if worker.is_alive():
        worker.kill()
        worker.join()
    progress.close()
    cancel.close()
    logs.close()


def claim(target, settings, file, directory):
    global _idle
    if _idle is None:
        return None
    worker, parent, progress, cancel, logs = _idle
    if not worker.is_alive():
        close()
        return None
    try:
        parent.send((target, settings, file, directory, dict(os.environ)))
    except BaseException:
        # The job may already have been received. Never retry a dispatched job.
        close()
        raise
    parent.close()
    _idle = None
    logger.info('Using one preloaded translation worker')
    return worker, progress, cancel, logs


def run_cold(target, *args):
    from babeldoc.assets import assets

    scope = getattr(assets, 'verification_scope', nullcontext)
    with scope():
        target(*args)
