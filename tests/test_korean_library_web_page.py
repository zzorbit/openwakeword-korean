"""Page configuration is data; localhost review still saves bound answers."""
import json
import re

import pytest

from korean_openwakeword.web_page import render_page_config


def config_in(page):
    return json.loads(re.search(r'<script id="koww-page-config" type="application/json">(.*?)</script>', page).group(1))


def test_page_config_is_nonexecutable_json_and_escapes_html_and_line_separators():
    value = '</script><img src=x onerror="bad()">&\u2028\u2029'
    template = '<head><!--KOWW_PAGE_CONFIG--></head><script src="client.js"></script>'
    page = render_page_config(template, {"token": value, "queue_url": "/queue?one=1&two=2"})
    assert config_in(page) == {"token": value, "queue_url": "/queue?one=1&two=2"}
    assert page.count("</script>") == 2
    assert '<img' not in page and "\u2028" not in page and "\u2029" not in page
    assert "\\u003c" in page and "\\u003e" in page and "\\u0026" in page
    assert render_page_config("<!--KOWW_PAGE_CONFIG-->").endswith("{}</script>")


@pytest.mark.parametrize("template", ["no slot", "<!--KOWW_PAGE_CONFIG--><!--KOWW_PAGE_CONFIG-->"])
def test_page_config_requires_one_explicit_slot(template):
    with pytest.raises(ValueError, match="one configuration slot"):
        render_page_config(template, {"token": "fixture"})


def test_page_config_rejects_nonfinite_values():
    with pytest.raises(ValueError):
        render_page_config("<!--KOWW_PAGE_CONFIG-->", {"value": float("nan")})
