import ast
import sys
from pathlib import Path
from string import Formatter
from types import SimpleNamespace

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@pytest.fixture(scope="module")
def translations():
    path = PROJECT_ROOT / "pdf2zh_next" / "gui_translation.yaml"
    loader = _UniqueKeyLoader(path.read_text(encoding="utf-8"))
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


@pytest.fixture
def gui(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pytest"])
    import pdf2zh_next.gui as gui_module

    return gui_module


def _placeholders(text):
    return sorted(name for _, name, _, _ in Formatter().parse(text) if name is not None)


def test_every_literal_gui_translation_exists_in_every_locale(gui, translations):
    from babeldoc.format.pdf.high_level import TRANSLATE_STAGES

    gui_path = PROJECT_ROOT / "pdf2zh_next" / "gui.py"
    gui_tree = ast.parse(gui_path.read_text(encoding="utf-8"))
    translation_keys = {
        node.args[0].value
        for node in ast.walk(gui_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    translation_keys.update(
        node.slice.value
        for node in ast.walk(gui_tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in {"messages", "default_messages"}
        and isinstance(node.slice, ast.Constant)
    )
    model = gui_path.parent / "config" / "translate_engine_model.py"
    descriptions = {
        arg.value.value
        for arg in ast.walk(ast.parse(model.read_text(encoding="utf-8")))
        if isinstance(arg, ast.keyword)
        and arg.arg == "description"
        and isinstance(arg.value, ast.Constant)
    }
    stages = {name for name, _ in TRANSLATE_STAGES}
    assert descriptions and stages
    assert translations.keys() == {code for _, code in gui.LANGUAGES}
    english = translations["en"]
    assert translation_keys | descriptions | stages <= english.keys()
    for locale, messages in translations.items():
        assert messages.keys() == english.keys(), locale
        for key, value in messages.items():
            assert isinstance(value, str) and value.strip(), (locale, key)
            assert _placeholders(key) == _placeholders(value), (locale, key)
            if locale != "en" and key in descriptions | stages:
                assert value != english[key], (locale, key)


def test_switching_language_preserves_settings_and_glossary(gui, translations):
    from gradio.blocks import LocalContext
    from gradio_i18n.i18n import TranslateContext

    callback = next(
        fn
        for fn in gui.demo.fns.values()
        if fn.fn and fn.fn.__name__ == "on_lang_change"
    )
    request = SimpleNamespace(session_hash="test-gui-locales")
    token = LocalContext.request.set(request)
    try:
        for locale, messages in translations.items():
            result = callback.fn(request, locale, None)
            updates = dict(zip(callback.outputs, result, strict=True))
            assert (
                gui.page_titles[locale]
                == messages["PDFMathTranslate - PDF Translation with preserved formats"]
            )
            labels = [gui.gui_translations[locale][name] for name in gui.lang_map]
            assert all(labels) and len(set(labels)) == len(gui.lang_map)
            for component in (gui.lang_from, gui.lang_to):
                assert updates[component]["choices"] == [
                    (gui.gui_translations[locale][name], name) for name in gui.lang_map
                ]
            follow = "Follow main translation engine"
            assert updates[gui.term_service]["choices"] == [
                (messages[follow], follow),
                *(
                    (m.translate_engine_type, m.translate_engine_type)
                    for m in gui.TERM_EXTRACTION_ENGINE_METADATA
                ),
            ]
            for component, fields in (
                (gui.detail_text_inputs, gui.detail_text_input_fields),
                (gui.term_detail_text_inputs, gui.term_detail_text_input_fields),
            ):
                for control, field in zip(component, fields, strict=True):
                    assert updates[control]["label"] == messages[field.description]
            assert updates[gui.primary_font_family]["choices"] == [
                (messages[name], name)
                for name in ("Auto", "serif", "sans-serif", "script")
            ]
            for mode in (gui.rate_limit_mode, gui.term_rate_limit_mode):
                assert updates[mode]["choices"] == [
                    (messages["RPM (Requests Per Minute)"], "RPM"),
                    (messages["Concurrent Requests"], "Concurrent Threads"),
                    (messages["Custom"], "Custom"),
                ]
            rows = [["source example", "示例"]]
            table, details = gui._localized_details(locale, rows)
            assert table["headers"] == [messages["source"], messages["target"]]
            assert table["value"] == rows
            assert messages["Technical details"] in details
            assert gui.__version__ in details and gui.babeldoc_version in details
            assert "https://github.com/funstory-ai/BabelDOC" in details
    finally:
        LocalContext.request.reset(token)
        TranslateContext.lang_per_session.pop(request.session_hash, None)


def test_rate_limit_validation_messages_follow_language(gui, translations):
    from gradio.blocks import LocalContext
    from gradio_i18n.i18n import TranslateContext

    request = SimpleNamespace(session_hash="test-gui-rate-limit")
    token = LocalContext.request.set(request)
    cases = [
        ("RPM", {"rpm_input": 0}, "RPM must be a positive integer"),
        (
            "Concurrent Threads",
            {"concurrent_threads": 0},
            "Concurrent threads must be a positive integer",
        ),
        ("Custom", {"custom_qps": 0}, "QPS must be a positive integer"),
        (
            "Custom",
            {"custom_qps": 1, "custom_pool_workers": -1},
            "Pool workers must be a non-negative integer",
        ),
    ]
    try:
        for locale, messages in translations.items():
            TranslateContext.set_current_language(request, locale)
            for mode, inputs, key in cases:
                valid, message = gui._validate_rate_limit_inputs(mode, **inputs)
                assert not valid
                assert str(message) == messages[key], (locale, key, message)
                with pytest.raises(ValueError) as error:
                    gui._calculate_rate_limit_params(mode, inputs)
                assert str(error.value) == messages[key]
            with pytest.raises(gui.gr.Error) as error:
                gui._prepare_input_file("Link", None, "", PROJECT_ROOT)
            assert error.value.title == messages["Error"]
            assert error.value.message == messages["No link input provided"]
    finally:
        LocalContext.request.reset(token)
        TranslateContext.lang_per_session.pop(request.session_hash, None)


def test_static_user_visible_gradio_text_uses_gettext():
    gui_path = PROJECT_ROOT / "pdf2zh_next" / "gui.py"
    gui_tree = ast.parse(gui_path.read_text(encoding="utf-8"))
    visible_texts = []

    def add_if_literal(node, context):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Buttons may expose a standalone icon as their accessible label.
            # Those glyphs have no translatable language content.
            if any(character.isalpha() for character in node.value):
                visible_texts.append((node.lineno, context, node.value))
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_"
        ):
            return

    component_names = {
        "Accordion",
        "Blocks",
        "Button",
        "Checkbox",
        "Dataframe",
        "Dropdown",
        "Error",
        "File",
        "Info",
        "Markdown",
        "Number",
        "Radio",
        "Slider",
        "Textbox",
    }

    for node in ast.walk(gui_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_gui_error"
            and node.args
        ):
            add_if_literal(node.args[0], "error message")
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in component_names:
            continue

        if node.func.attr in {"Markdown", "Button", "Accordion", "Error", "Info"}:
            if node.args:
                add_if_literal(node.args[0], f"{node.func.attr} text")

        for keyword in node.keywords:
            if keyword.arg in {"label", "info", "title", "placeholder"}:
                add_if_literal(keyword.value, f"{node.func.attr}.{keyword.arg}")
            elif keyword.arg in {"choices", "headers"} and isinstance(
                keyword.value, (ast.List, ast.Tuple)
            ):
                for choice in keyword.value.elts:
                    if isinstance(choice, (ast.List, ast.Tuple)) and choice.elts:
                        add_if_literal(choice.elts[0], f"{node.func.attr} choice label")
                    else:
                        add_if_literal(choice, f"{node.func.attr}.{keyword.arg}")

    assert not visible_texts, "\n".join(
        f"gui.py:{line} {context} bypasses gettext: {text!r}"
        for line, context, text in visible_texts
    )
