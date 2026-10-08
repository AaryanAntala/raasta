"""Render the documents named in the submission form as static pages in web/dist/pages (served by the application).

    uv run --with markdown python scripts/build_pages.py

Pages: documentation, testing-report, dataset-note, privacy-and-compliance, licences, decisions, feature-status. Links between them
are rewritten to the page names; links to repository files that are not published become plain text.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

PAGES = {
    "documentation": ("docs/submission/documentation.md", "Documentation"),
    "testing-report": ("docs/testing_report.md", "Testing report"),
    "dataset-note": ("docs/submission/dataset_note.md", "Dataset note"),
    "privacy-and-compliance": (
        "docs/submission/privacy_compliance.md",
        "Data privacy and compliance",
    ),
    "licences": ("docs/licences.md", "Licences and open-source components"),
    "feature-status": ("docs/feature_status.md", "Feature status"),
    "decisions": ("docs/decisions.md", "Design decisions"),
}
BY_FILE = {Path(src).name: name for name, (src, _) in PAGES.items()}
CSS = """body{font:16px/1.6 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1rem 1rem 4rem;color:#1d2433;background:#fff}
@media(prefers-color-scheme:dark){body{background:#12151c;color:#e6e9f0}a{color:#8ab4ff}th{background:#1c2230}td,th{border-color:#2c3446}code{background:#1c2230}}
nav{display:flex;flex-wrap:wrap;gap:.4rem 1rem;padding:.6rem 0;border-bottom:1px solid #8883;margin-bottom:1rem;font-size:.9rem}
table{border-collapse:collapse;display:block;overflow-x:auto}td,th{border:1px solid #ccd;padding:.35rem .6rem;text-align:left;vertical-align:top}th{background:#eef1f8}
code{background:#eef1f8;padding:.1em .3em;border-radius:3px;font-size:.9em}pre{overflow-x:auto;background:#eef1f8;padding:.8rem;border-radius:6px}pre code{background:none}h1{line-height:1.2}"""


def link(m: re.Match[str]) -> str:
    text, target = m.group(1), m.group(2)
    name = BY_FILE.get(Path(target.split("#")[0]).name)
    if target.startswith(("http://", "https://", "#")):
        return m.group(0)
    return f"[{text}]({name}.html)" if name else text


def main() -> None:
    out = Path("web/dist/pages")
    out.mkdir(parents=True, exist_ok=True)
    nav = " ".join(f'<a href="{n}.html">{html.escape(t)}</a>' for n, (_, t) in PAGES.items())
    nav += ' <a href="/docs">API (interactive)</a> <a href="/">Open the application</a>'
    for name, (src, title) in PAGES.items():
        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, Path(src).read_text())
        body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
        (out / f"{name}.html").write_text(
            f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Raasta: {html.escape(title)}</title><style>{CSS}</style></head><body><nav>{nav}</nav>{body}</body></html>"
        )
    (out / "index.html").write_text((out / "documentation.html").read_text())
    print("wrote", len(PAGES) + 1, "pages to", out)


if __name__ == "__main__":
    main()
