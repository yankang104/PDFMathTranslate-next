import sys
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def gui(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["pytest"])
    import pdf2zh_next.gui as gui_module

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(gui_module.LLM_support_index_map, "test-service", True)
    return gui_module


@pytest.mark.parametrize(
    "bad_file",
    [
        b"",
        b"source,target\n",
        b"source,translation\nhello,bonjour\n",
        b"source,source,target\na,b,c\n",
        b"source,target\nhello\n",
        b"source,target\nhello,  \n",
        b"source,target\nhello,wrong,extra\n",
        b'source,target\nhello,"unclosed\n',
    ],
)
def test_invalid_glossary_stops_preview_and_entire_upload(gui, tmp_path, bad_file):
    files = [b"source,target\nfirst,premier\n", bad_file]
    with pytest.raises(gui.gr.Error):
        gui.on_glossary_file_change(files)
    with pytest.raises(gui.gr.Error):
        gui._build_glossary_list(files, "test-service")
    assert not list(tmp_path.glob("*.csv"))


def test_glossary_preview_and_engine_agree_for_quoted_multilingual_csv(gui):
    from babeldoc.glossary import Glossary

    raw = 'target,tgt_lng,source\r\n"光,纤",zh-CN,"fiber, optic"\r\n流,en,flow\r\n'
    files = [raw.encode("utf-8-sig")]
    result = gui.on_glossary_file_change(files)
    assert result["value"] == [["fiber, optic", "光,纤"], ["flow", "流"]]
    saved = Path(gui._build_glossary_list(files, "test-service"))
    glossary = Glossary.from_csv(saved, target_lang_out="zh-CN")
    assert [(item.source, item.target) for item in glossary.entries] == [
        ("fiber, optic", "光,纤")
    ]


def test_glossary_disabled_or_absent_skips_file_processing(gui):
    assert gui._build_glossary_list([b"bad"], "disabled") is None
    assert gui._build_glossary_list([], "test-service") is None
    assert gui.on_glossary_file_change([])["visible"] is False
