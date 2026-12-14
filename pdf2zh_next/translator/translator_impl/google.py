import unicodedata
from html.parser import HTMLParser

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.text_segmentation import SegmentedRequests
from pdf2zh_next.translator.text_segmentation import translate_chunks


def remove_control_characters(s):
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cc" or ch.isspace())


class _ResultParser(HTMLParser):
    """Collect text only inside the first complete translation container."""

    _void = frozenset(
        "area base br col embed hr img input link meta param source track wbr".split()
    )

    def __init__(self):
        super().__init__()
        self.tags = []
        self.parts = []
        self.complete = False

    def handle_starttag(self, tag, attrs):
        if self.complete:
            return
        if not self.tags:
            classes = (dict(attrs).get("class") or "").split()
            if not {"t0", "result-container"}.intersection(classes):
                return
        if tag == "br":
            self.parts.append("\n")
        if tag not in self._void:
            self.tags.append(tag)

    def handle_data(self, data):
        if self.tags:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if self.tags and tag not in self._void:
            if self.tags.pop() != tag:
                raise ValueError("Google returned an incomplete translation container")
            self.complete = not self.tags

    def result(self, markup):
        self.feed(markup)
        self.close()
        if not self.complete:
            raise ValueError("Google returned an incomplete translation container")
        return remove_control_characters("".join(self.parts))


class GoogleTranslator(BaseTranslator):
    name = "google"
    max_length = 5000
    lang_map = {"zh": "zh-CN"}

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        policy = SegmentedRequests(rate_limiter.wait)
        super().__init__(settings, rate_limiter, text_policy=policy)
        self.add_cache_impact_parameters("segment_length", self.max_length)
        self.session = policy.session
        self.endpoint = "https://translate.google.com/m"
        self.headers = {
            "User-Agent": "Mozilla/4.0 (compatible;MSIE 6.0;Windows NT 5.1;SV1;.NET CLR 1.1.4322;.NET CLR 2.0.50727;.NET CLR 3.0.04506.30)"  # noqa: E501
        }

    def do_translate(self, text, rate_limit_params=None):
        return translate_chunks(
            text, self.max_length, self._translate_chunk, rate_limit_params
        )

    def _translate_chunk(self, text):
        response = self.session.get(
            self.endpoint,
            params={"tl": self.lang_out, "sl": self.lang_in, "q": text},
            headers=self.headers,
        )
        response.raise_for_status()
        return _ResultParser().result(response.text)
