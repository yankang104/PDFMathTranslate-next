"""Process-local settings for a server-managed translation job."""

import errno
import os
import re
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

_job_dir: Path | None = None


def configure_job(task_id, config_file):
    """Accept only a server-created, task-specific CLI configuration."""
    global _job_dir
    _job_dir = None
    os.environ.pop('ZOTERO_PDF2ZH_JOB_DIR', None)
    if task_id is None:
        return
    path = Path(config_file or '')
    try:
        if (not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', task_id) or not path.is_absolute()
                or path.resolve(strict=True) != path or not path.parent.name.startswith(f'pdf2zh-config-{task_id}-')):
            raise ValueError
        with path.open('rb') as stream:
            detail = tomllib.load(stream)['openaicompatible_detail']
        url = urlsplit(detail['openai_compatible_base_url'])
        if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', '::1') or not url.port
                or url.username is not None or url.query or url.fragment
                or url.path != f'/internal/pool/{task_id}/v1' or not detail['openai_compatible_api_key']):
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise ValueError('Invalid server pool task or callback configuration') from None
    _job_dir = path.parent


def job_directory():
    return _job_dir


def set_worker_directory(directory):
    # Spawned workers receive the validated directory over the private process pipe.
    global _job_dir
    _job_dir = directory


class PoolLayoutModel:
    """Load once per document, before competing for an inference slot."""

    def __init__(self):
        from pdf2zh_next.prepared_worker import take_layout

        self.model = take_layout()

    def prepare_layout(self, checkpoint):
        from babeldoc.docvision.base_doclayout import DocLayoutModel

        checkpoint()
        if self.model is None:
            self.model = DocLayoutModel.load_available()
        checkpoint()

    def handle_document(self, pages, mupdf_doc, translate_config, save_debug_image):
        if self.model is None:  # Also work with older paired layout services.
            self.prepare_layout(translate_config.raise_if_cancelled)
        yield from self.model.handle_document(pages, mupdf_doc, translate_config, save_debug_image)

    def close(self):
        self.model = None


@contextmanager
def layout_permit(checkpoint):
    """Limit simultaneous layout predictions across PDFs, including split parts.

    Closing the handle releases the OS lock even if the worker is killed.
    """
    path = os.environ.get('ZOTERO_PDF2ZH_LAYOUT_LOCK')
    if not path:
        yield
        return
    # A separate file per slot also works with POSIX flock (whole-file locks).
    # Keep slot zero compatible with the original single-slot runtime.
    slots = [Path(path)]
    if os.environ.get('ZOTERO_PDF2ZH_LAYOUT_SLOTS') == '2':
        slots.append(Path(path + '.1'))
    while True:
        for slot in slots:
            slot.parent.mkdir(parents=True, exist_ok=True)
            with slot.open('a+b') as handle:
                try:
                    if os.name == 'nt':
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    continue
                yield
                return
        checkpoint()
        time.sleep(0.1)
