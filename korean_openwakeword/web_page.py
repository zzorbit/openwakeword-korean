"""Fill an explicit, non-executable page configuration slot."""
import json
from importlib.resources import files


DESKTOP_LAYOUT_ASSETS = ("desktop_layout.css", "desktop_layout.js")
RESULTS_VIEW_ASSETS = (*DESKTOP_LAYOUT_ASSETS, "results_scope.js", "results_ui.js", "results.css",
                       "audio_listening.css", "listening_player.js")


def render_results_page(resources, *, paged=False):
    page = (resources / "results.html").read_bytes()
    if paged:
        return page.replace(b'src="results.js"', b'src="results_paged.js"', 1)
    return page


def render_page_config(template, config=None):
    marker = "<!--KOWW_PAGE_CONFIG-->"
    if template.count(marker) != 1:
        raise ValueError("Page requires one configuration slot")
    # Keep the viewport gate and listening controls with standalone and embedded pages.
    resources = files("korean_openwakeword") / "resources"
    for name in ("desktop_layout.css", "audio_listening.css"):
        tag = f'<link rel="stylesheet" href="/{name}">'
        if tag in template:
            attribute = " data-koww-listening" if name == "audio_listening.css" else ""
            css = (resources / name).read_text(encoding="utf-8")
            template = template.replace(tag, f"<style{attribute}>{css}</style>")
    for name in ("desktop_layout.js", "listening_player.js"):
        tag = f'<script src="/{name}"></script>'
        if tag in template:
            javascript = (resources / name).read_text(encoding="utf-8")
            template = template.replace(tag, f"<script>{javascript}</script>")
    # ASCII JSON also escapes U+2028/U+2029. Escape HTML delimiters so no
    # supplied text can close the data script or introduce markup.
    data = json.dumps(config or {}, ensure_ascii=True, allow_nan=False)
    for character, escaped in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026")):
        data = data.replace(character, escaped)
    return template.replace(marker, '<script id="koww-page-config" type="application/json">' + data + "</script>")
