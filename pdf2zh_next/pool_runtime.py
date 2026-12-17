"""Process-local settings for a server-managed translation job."""

import errno
import os
import time
from contextlib import contextmanager
from pathlib import Path


def job_directory():
    value = os.environ.get('ZOTERO_PDF2ZH_JOB_DIR')
    return Path(value) if value else None


class PoolLayoutModel:
    """Keep the local ONNX session inside BabelDOC's layout permit, including model loading."""

    def handle_document(self, pages, mupdf_doc, translate_config, save_debug_image):
        from babeldoc.docvision.base_doclayout import DocLayoutModel

        model = DocLayoutModel.load_available()
        yield from model.handle_document(pages, mupdf_doc, translate_config, save_debug_image)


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
