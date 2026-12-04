"""Render the method diagrams (figures.js) to PNG and SVG in build/.

rough.js and Excalidraw's Excalifont are fetched once with `npm pack` into ~/.cache/em_influence_diagrams.

    uv run --with playwright python reports/paper/diagrams/build.py [figure ...]
"""
import base64
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
OUT = HERE / "build"
CACHE = Path.home() / ".cache" / "em_influence_diagrams"
PACKAGES = {"roughjs@4.6.6": "package/bundled/rough.js",
            "@excalidraw/excalidraw@0.18.1": "package/dist/prod/fonts/Excalifont/Excalifont-Regular-a88b72a24fb54c9f94e3b5fdaa7481c9.woff2"}


def fetch(spec: str, member: str) -> Path:
    target = CACHE / Path(member).name
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        name = subprocess.run(["npm", "pack", spec, "--silent"], cwd=CACHE, check=True, capture_output=True,
                              text=True).stdout.split()[-1]
        with tarfile.open(CACHE / name) as tar:
            target.write_bytes(tar.extractfile(member).read())
    return target


def main():
    rough, font = (fetch(spec, member) for spec, member in PACKAGES.items())
    font_b64 = base64.b64encode(font.read_bytes()).decode()
    face = f"@font-face{{font-family:Excalifont;src:url(data:font/woff2;base64,{font_b64}) format('woff2')}}"
    page = (f"<!doctype html><html><head><style>{face} body{{margin:0}} svg{{display:block}}</style>"
            f"<script>{rough.read_text()}</script><script>{(HERE / 'lib.js').read_text()}</script>"
            f"<script>window.EXAMPLE = {(HERE / 'example.json').read_text()};</script>"
            f"<script>{(HERE / 'figures.js').read_text()}</script></head><body></body></html>")
    OUT.mkdir(exist_ok=True)
    wanted = set(sys.argv[1:])
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page(device_scale_factor=2)
        tab.set_content(page)
        tab.evaluate("document.fonts.load('22px Excalifont')")
        tab.wait_for_function("document.fonts.check('22px Excalifont')")
        tab.evaluate("window.FIGURES.forEach(draw => draw())")
        for svg in tab.query_selector_all("svg"):
            name = svg.get_attribute("id")
            if wanted and name not in wanted:
                continue
            svg.screenshot(path=str(OUT / f"{name}.png"))
            markup = svg.evaluate("s => new XMLSerializer().serializeToString(s)")
            (OUT / f"{name}.svg").write_text(markup.replace(">", f"><style>{face}</style>", 1))
            print("wrote", OUT / f"{name}.png")
        browser.close()


if __name__ == "__main__":
    main()
