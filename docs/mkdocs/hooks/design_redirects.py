# SPDX-License-Identifier: Apache-2.0
"""Keep published bookmarks after the design documents were numbered."""

from pathlib import Path

RENAMES = {
    "iluvatar_plugin_design": "0-iluvatar-plugin-design",
    "bf16_moe_design": "3-bf16-moe-design",
}


def on_post_build(config, **kwargs):
    design = Path(config["site_dir"]) / "design"
    for old, new in RENAMES.items():
        dest = f"{new}/" if config["use_directory_urls"] else f"{new}.html"
        page = design / dest
        if not (page / "index.html" if page.is_dir() else page).is_file():
            raise FileNotFoundError(f"Missing design page {dest}")
        # Both legacy URLs used .html. Keep deep links and the query string.
        (design / f"{old}.html").write_text(
            '<!doctype html><meta charset="utf-8">\n'
            f"<title>{new}</title>\n"
            f'<script>location.replace("{dest}"+location.search+location.hash)</script>\n'
            f'<noscript><meta http-equiv="refresh" content="0;url={dest}"></noscript>\n'
            f'<a href="{dest}">{new}</a>\n',
            encoding="utf-8",
        )
