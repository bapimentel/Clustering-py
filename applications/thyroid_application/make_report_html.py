"""Convert the REPORT.md of an application into readable HTML (tables, lists, code, formulas and figures)."""
import html
import re
import sys
from pathlib import Path

CSS = """
:root{--bg:#fbfaf7;--fg:#1f2328;--muted:#5b6470;--line:#d9dde3;--card:#ffffff;--accent:#2f5d9e;--code:#f1f3f5}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#15181c;--fg:#e6e8eb;--muted:#9aa4b0;--line:#30363d;--card:#1c2026;--accent:#7aa7e6;--code:#22272e}}
:root[data-theme="dark"]{--bg:#15181c;--fg:#e6e8eb;--muted:#9aa4b0;--line:#30363d;--card:#1c2026;--accent:#7aa7e6;--code:#22272e}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 Georgia,"Times New Roman",serif}
main{max-width:920px;margin:0 auto;padding:32px 16px 80px}
h1{font-size:1.9rem;line-height:1.25;margin:0 0 1.2rem}
h2{font-size:1.4rem;margin:2.4rem 0 .8rem;padding-bottom:.3rem;border-bottom:1px solid var(--line)}
h3{font-size:1.15rem;margin:1.8rem 0 .6rem}
p,li{color:var(--fg)}
a{color:var(--accent)}
code{font-family:Consolas,Menlo,monospace;font-size:.88em;background:var(--code);padding:.1em .35em;border-radius:4px}
pre{background:var(--code);padding:12px 14px;border-radius:6px;overflow-x:auto}
pre code{background:none;padding:0}
blockquote{margin:1rem 0;padding:.6rem 1rem;border-left:4px solid var(--accent);background:var(--card);color:var(--muted)}
.table-wrap{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;font-size:.92rem;min-width:60%}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--card)}
tr:nth-child(even) td{background:color-mix(in srgb,var(--card) 60%,transparent)}
figure{margin:1.4rem 0;background:#fff;border:1px solid var(--line);border-radius:6px;padding:10px}
figure img{max-width:100%;height:auto;display:block;margin:0 auto}
figcaption{font-size:.85rem;color:#5b6470;text-align:center;margin-top:6px;font-family:Consolas,Menlo,monospace}
.toc{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 18px;font-size:.92rem}
.toc ol{margin:.3rem 0;padding-left:1.2rem}
"""

KATEX = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false})"></script>
"""


def inline(text, math):
    def keep_math(m):
        math.append(m.group(0))
        return f"\x00{len(math) - 1}\x00"
    text = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", keep_math, text)
    codes = []
    def keep_code(m):
        codes.append(html.escape(m.group(1)))
        return f"\x01{len(codes) - 1}\x01"
    text = re.sub(r"`([^`]+)`", keep_code, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    text = text.replace("\\|", "|")
    text = re.sub(r"\x01(\d+)\x01", lambda m: f"<code>{codes[int(m.group(1))]}</code>", text)
    text = re.sub(r"\x00(\d+)\x00", lambda m: html.escape(math[int(m.group(1))], quote=False), text)
    return text


def split_row(line):
    line = line.strip().strip("|")
    cells = re.split(r"(?<!\\)\|", line)
    return [c.strip() for c in cells]


def convert(md):
    lines = md.split("\n")
    out, i, math, heads = [], 0, [], []
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            buf = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(html.escape(lines[i]))
                i += 1
            out.append("<pre><code>" + "\n".join(buf) + "</code></pre>")
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m:
            level = len(m.group(1))
            anchor = f"s{len(heads)}"
            if level == 2:
                heads.append((anchor, inline(m.group(2), math)))
            out.append(f'<h{level} id="{anchor}">{inline(m.group(2), math)}</h{level}>')
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
            t = "<div class='table-wrap'><table><thead><tr>" + "".join(f"<th>{inline(c, math)}</th>" for c in head)
            t += "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c, math)}</td>" for c in r) + "</tr>"
                                                  for r in body) + "</tbody></table></div>"
            out.append(t)
            continue
        if s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            out.append("<blockquote><p>" + inline(" ".join(buf), math) + "</p></blockquote>")
            continue
        if re.match(r"^\s*([-*]|\d+\.)\s+", line):
            out.append(render_list(lines, i, math))
            while i < len(lines) and (re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) or
                                      (lines[i].startswith("  ") and lines[i].strip())):
                i += 1
            continue
        if not s:
            i += 1
            continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||>|```|\s*([-*]|\d+\.)\s)", lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(buf), math) + "</p>")
    return "\n".join(out), heads


def render_list(lines, i, math):
    items = []  # (indent, ordered, text)
    while i < len(lines):
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", lines[i])
        if m:
            items.append([len(m.group(1)), m.group(2)[-1] == ".", m.group(3)])
        elif lines[i].startswith("  ") and lines[i].strip() and items:
            items[-1][2] += " " + lines[i].strip()
        else:
            break
        i += 1

    def build(pos, indent):
        tag = "ol" if items[pos][1] else "ul"
        html_ = f"<{tag}>"
        while pos < len(items) and items[pos][0] >= indent:
            if items[pos][0] > indent:
                sub, pos = build(pos, items[pos][0])
                html_ = html_[:-5] + sub + "</li>"
                continue
            html_ += f"<li>{inline(items[pos][2], math)}</li>"
            pos += 1
        return html_ + f"</{tag}>", pos

    return build(0, items[0][0])[0]


def main(app_dir):
    app = Path(app_dir)
    md = (app / "REPORT.md").read_text(encoding="utf-8")
    body, heads = convert(md)
    title_m = re.search(r"^#\s+(.*)", md, re.M)
    title = title_m.group(1) if title_m else "Report"
    import base64
    toc = "<nav class='toc'><strong>Sections</strong><ul style='list-style:none;padding-left:0'>" + "".join(
        f'<li><a href="#{a}">{t}</a></li>' for a, t in heads) + "<li><a href='#figures'>Figures</a></li></ul></nav>"
    body = body.replace("</h1>", "</h1>" + toc, 1)
    figs = [f for f in sorted((app / "results" / "figures").rglob("*.png")) if not f.stem.endswith("_new")]
    gallery = "<h2 id='figures'>Figures</h2>" + "".join(
        f"<figure><img loading='lazy' src='data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}' "
        f"alt='{f.stem}'><figcaption>{f.relative_to(app).as_posix()}</figcaption></figure>"
        for f in figs)
    doc = (f"<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
           f"<meta name='viewport' content='width=device-width, initial-scale=1'><title>{html.escape(title)}</title>"
           f"<style>{CSS}</style>{KATEX}</head><body><main>{body}{gallery}</main></body></html>")
    (app / "REPORT.html").write_text(doc, encoding="utf-8")
    print(app / "REPORT.html", len(figs), "figures")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
