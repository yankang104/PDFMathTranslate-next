import tomllib
from pathlib import Path

import babeldoc
import pdf2zh_next
from pdf2zh_next import const
from pdf2zh_next import main


def test_distribution_matches_runtime_and_babeldoc_source():
    project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
    metadata = tomllib.loads(project_file.read_text(encoding="utf-8"))
    version = metadata["project"]["version"]
    assert "+yk." in version
    assert version == metadata["bumpver"]["current_version"]
    assert version == pdf2zh_next.__version__ == const.__version__ == main.__version__

    engine = babeldoc.__version__
    assert "+yk." in engine
    assert f"babeldoc=={engine}" in metadata["project"]["dependencies"]
    assert metadata["tool"]["uv"]["sources"]["babeldoc"] == {
        "git": "https://github.com/yankang104/BabelDOC.git",
        "tag": "v" + engine.replace("+", "-"),
    }
