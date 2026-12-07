"""Render the repository README (with the guide) to PDF, the way GitHub shows it.

Markdown -> HTML with Python-Markdown (GitHub-style anchors, tables, alerts,
<details> opened), math typeset with KaTeX, then printed by a headless
Chromium browser (Microsoft Edge or Google Chrome).

Usage:  python build_pdf.py [--md ../../README.md] [--pdf ../clustering_guide.pdf] [--browser PATH]
Needs:  pip install markdown   (and an installed Edge or Chrome; KaTeX is loaded from jsDelivr)
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"

CSS = r"""
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
        @bottom-center { content: counter(page); font: 9pt "Segoe UI", sans-serif; color: #59636e; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       font-size: 10.3pt; line-height: 1.55; color: #1f2328; background: #ffffff; margin: 0; }
h1 { font-size: 25pt; line-height: 1.2; margin: 0 0 6pt; letter-spacing: -0.01em; }
h1 + p { font-size: 12pt; }
h2 { font-size: 16.5pt; border-bottom: 1px solid #d1d9e0; padding-bottom: 4pt; margin: 0 0 10pt;
     break-before: auto; margin-top: 22pt; }
h3 { font-size: 12.5pt; margin: 16pt 0 6pt; }
h2#-contents { break-before: auto; margin-top: 18pt; } h1 { break-before: page; } h1:first-of-type { break-before: auto; } td img { max-height: 60mm; } img[src*="shields.io"] { display: inline-block; margin: 0 3px; } table.banner td, td[width] { border: 0; }
h2, h3, h4 { break-after: avoid; }
p, li { orphans: 3; widows: 3; }
a { color: #0969da; text-decoration: none; }
hr { display: none; }
img { display: block; max-width: 100%; max-height: 205mm; margin: 6pt auto 2pt; }
p.figure { margin: 8pt 0 0; break-inside: avoid; break-after: avoid; text-align: center; }
p.caption { font-size: 9pt; color: #59636e; margin: 2pt 4mm 12pt; break-before: avoid; text-align: center; }
table { border-collapse: collapse; margin: 8pt 0 12pt; font-size: 9pt; break-inside: avoid;
        max-width: 100%; }
th, td { border: 1px solid #d1d9e0; padding: 3.5pt 7pt; vertical-align: top; }
th { background: #f6f8fa; font-weight: 600; text-align: left; }
tr:nth-child(2n) td { background: #fbfbfc; }
code { font-family: "Cascadia Mono", Consolas, "DejaVu Sans Mono", monospace; font-size: 8.6pt;
       background: #eff1f3; padding: 0.5pt 3pt; border-radius: 4px; }
pre { background: #f6f8fa; border: 1px solid #e3e6ea; border-radius: 6px; padding: 8pt 10pt;
      white-space: pre-wrap; word-break: break-word; break-inside: avoid; font-size: 8.4pt;
      line-height: 1.4; }
pre code { background: none; padding: 0; font-size: inherit; }
blockquote { border-left: 4px solid #d1d9e0; color: #59636e; margin: 8pt 0; padding: 0 10pt; }
.callout { border-left: 4px solid; border-radius: 0 6px 6px 0; padding: 4pt 10pt; margin: 10pt 0;
           break-inside: avoid; }
.callout p { margin: 4pt 0; }
.callout-title { font-weight: 600; }
.callout-note { border-color: #0969da; background: #f2f7fd; } .callout-note .callout-title { color: #0969da; }
.callout-tip { border-color: #1a7f37; background: #f1f8f3; } .callout-tip .callout-title { color: #1a7f37; }
.callout-important { border-color: #8250df; background: #f7f3fd; } .callout-important .callout-title { color: #8250df; }
.callout-warning { border-color: #9a6700; background: #fdf8ec; } .callout-warning .callout-title { color: #9a6700; }
.callout-caution { border-color: #cf222e; background: #fdf2f2; } .callout-caution .callout-title { color: #cf222e; }
details { border: 1px solid #d1d9e0; border-radius: 6px; padding: 4pt 10pt; margin: 10pt 0;
          break-inside: avoid; }
summary { font-weight: 600; margin-bottom: 4pt; }
.math-display { margin: 7pt 0; text-align: center; break-inside: avoid; }
.katex { font-size: 1.04em; }
.katex-display { margin: 0; }
ul, ol { padding-left: 18pt; }
li { margin: 2pt 0; }
"""

TEMPLATE = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<base href="{base}">
<title>{title}</title>
<link rel="stylesheet" href="{katex}/katex.min.css">
<script src="{katex}/katex.min.js"></script>
<style>{css}</style>
</head><body>
{body}
<script>
document.querySelectorAll('.math-inline, .math-display').forEach(function (el) {{
  try {{
    katex.render(el.textContent, el, {{displayMode: el.classList.contains('math-display'),
                                      throwOnError: false, strict: 'ignore'}});
  }} catch (e) {{ el.style.color = 'red'; }}
}});
document.body.setAttribute('data-math-done', '1');
</script>
</body></html>
"""

ALERTS = {"NOTE": "Note", "TIP": "Tip", "IMPORTANT": "Important", "WARNING": "Warning", "CAUTION": "Caution"}


def gh_slug(value, separator="-"):
    """Anchor ids the way GitHub builds them, so the links of the table of contents work."""
    value = value.strip().lower()
    value = re.sub(r"[^\w\- ]", "", value)
    return value.replace(" ", separator)


def convert(md_text):
    stash = []

    def keep(kind, payload):
        stash.append((kind, payload))
        return f"@@STASH{len(stash) - 1}@@"

    # 1) fenced blocks: ```math becomes display math, the rest stays code
    def fenced(m):
        lang, body = m.group(1).strip(), m.group(2)
        if lang == "math":
            return "\n" + keep("display", body.strip()) + "\n"
        return "\n" + keep("code", (lang, body.rstrip("\n"))) + "\n"
    md_text = re.sub(r"^```([^\n]*)\n(.*?)\n```[ \t]*$", fenced, md_text, flags=re.S | re.M)

    # 2) inline math written as $`...`$ (the form GitHub never mixes with Markdown),
    #    then inline code, then inline math written as $...$
    md_text = re.sub(r"\$`([^`\n]+)`\$", lambda m: keep("inline", m.group(1)), md_text)
    md_text = re.sub(r"`([^`\n]+)`", lambda m: keep("icode", m.group(1)), md_text)
    md_text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep("display", m.group(1)), md_text, flags=re.S)
    md_text = re.sub(r"(?<![\\$])\$(?=\S)((?:[^$\\\n]|\\.)+?)(?<=\S)\$", lambda m: keep("inline", m.group(1)), md_text)

    # 3) let Python-Markdown read the markdown inside <details>, and keep two consecutive
    #    alerts apart (CommonMark ends a blockquote at a blank line; Python-Markdown merges them)
    md_text = md_text.replace("<details>", '<details markdown="1">').replace("<table>", '<table markdown="1">').replace("<tr>", '<tr markdown="1">').replace("<td>", '<td markdown="1">')
    md_text = re.sub(r"(^>[^\n]*\n)\n(?=> ?\[!)", "\\1\n<div></div>\n\n", md_text, flags=re.M)

    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "md_in_html", "sane_lists", "toc"],
        extension_configs={"toc": {"slugify": gh_slug}},
    )

    # 4) GitHub alerts  > [!NOTE]
    def alert(m):
        kind = m.group(1).upper()
        inner = m.group(2).strip()
        inner = re.sub(r"^(<br\s*/?>|\s)+", "", inner)
        if not inner.startswith("<"):
            inner = "<p>" + inner
        return (f'<div class="callout callout-{kind.lower()}"><p class="callout-title">{ALERTS.get(kind, kind)}</p>'
                f"{inner}</div>")
    html_body = re.sub(r"<blockquote>\s*<p>\[!(\w+)\]\s*(.*?)</blockquote>", alert, html_body, flags=re.S)

    # 5) figures and captions; an animated GIF becomes its strip of keyframes in print
    html_body = re.sub(r"<p>(<img [^>]+>)</p>", r'<p class="figure">\1</p>', html_body)
    html_body = re.sub(r"<p><em>(Figure \d+\..*?)</em></p>", r'<p class="caption">\1</p>', html_body, flags=re.S)
    html_body = re.sub(
        r'(<p class="figure"><img [^>]*src=")([^"]*figures/anim_[^"]+)\.gif("[^>]*></p>\s*<p class="caption">)(.*?)(</p>)',
        r"\1\2_frames.png\3\4 (Four frames of the animation; on GitHub it moves.)\5", html_body, flags=re.S)
    html_body = html_body.replace("<details", "<details open")

    # 6) put the stashed pieces back
    def restore(m):
        kind, payload = stash[int(m.group(1))]
        if kind == "display":
            return f'<div class="math-display">{html.escape(payload)}</div>'
        if kind == "inline":
            return f'<span class="math-inline">{html.escape(payload)}</span>'
        if kind == "icode":
            return f"<code>{html.escape(payload)}</code>"
        lang, body = payload
        return f'<pre><code class="language-{html.escape(lang)}">{html.escape(body)}</code></pre>'
    for _ in range(3):  # stashes can be nested inside each other's text
        html_body = re.sub(r"<p>\s*@@STASH(\d+)@@\s*</p>", restore, html_body)
        html_body = re.sub(r"@@STASH(\d+)@@", restore, html_body)
    return html_body


def find_browser(arg):
    if arg:
        return arg
    for cand in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                 "msedge", "google-chrome", "chromium", "chromium-browser", "chrome"]:
        if Path(cand).exists() or shutil.which(cand):
            return cand
    raise SystemExit("No Edge/Chrome found; pass --browser PATH")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(HERE.parent.parent / "README.md"))
    ap.add_argument("--pdf", default=str(HERE.parent / "clustering_guide.pdf"))
    ap.add_argument("--browser")
    args = ap.parse_args()
    md_path, pdf_path = Path(args.md).resolve(), Path(args.pdf).resolve()
    body = convert(md_path.read_text(encoding="utf-8"))
    title = "Clustering-py"
    page = TEMPLATE.format(base=md_path.parent.as_uri() + "/", title=title, katex=KATEX, css=CSS, body=body)
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "guide.html"
        html_path.write_text(page, encoding="utf-8")
        cmd = [find_browser(args.browser), "--headless=new", "--disable-gpu", "--no-first-run",
               "--allow-file-access-from-files", f"--user-data-dir={Path(tmp) / 'profile'}",
               "--no-pdf-header-footer", "--virtual-time-budget=60000",
               f"--print-to-pdf={pdf_path}", html_path.as_uri()]
        subprocess.run(cmd, check=True, timeout=300)
    print("wrote", pdf_path)


if __name__ == "__main__":
    main()
