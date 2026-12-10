"""Render a repo Markdown doc as one self-contained HTML page (owner: Dev A, lead).

    python3 tools/md2html.py docs/lab_runbook.md            # -> docs/lab_runbook.html

Standard library only (no pandoc / markdown package needed). Supports the
Markdown used in docs/: headings, paragraphs, bold/italic/code/links,
ordered and bulleted lists (nested), task lists, tables, fenced code, rules.
The page has a contents sidebar, copy buttons on code blocks, checklist
ticks saved in the browser, and a print layout.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- inline


def inline(text: str) -> str:
    codes: list[str] = []

    def keep(m):
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    t = re.sub(r"`([^`]+)`", keep, text)
    t = html.escape(t, quote=False)
    t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    t = t.replace("(once)", '<span class="once">once</span>')
    t = re.sub(r"\bS([1-7])\b(?=[\s:,).]|$)", r'<span class="shot">S\1</span>', t)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], t)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")


# ---------------------------------------------------------------- code


def code_block(lang: str, lines: list[str]) -> str:
    raw = "\n".join(lines)
    out = []
    for ln in lines:
        m = re.search(r"(^|\s)(#.*)$", ln) if lang in ("bash", "sh", "python", "") else None
        body, comment = (ln[:m.start(2)], m.group(2)) if m else (ln, "")
        b = html.escape(body)
        if comment:
            c = html.escape(comment)
            c = re.sub(r"← screenshot (S\d)", r'<span class="shot">📸 \1</span>', c)
            c = re.sub(r"📸 (S\d)", r'<span class="shot">📸 \1</span>', c)
            b += f'<span class="cm">{c}</span>'
        out.append(b)
    label = f'<span class="lang">{html.escape(lang or "text")}</span>'
    return (f'<div class="code">{label}<button class="copy" type="button">Copy</button>'
            f'<pre data-raw="{html.escape(raw, quote=True)}"><code>' + "\n".join(out) + "</code></pre></div>")


# ---------------------------------------------------------------- tables


def row_cells(line: str) -> list[str]:
    s = line.strip().strip("|")
    cells, cur, i = [], "", 0
    while i < len(s):                       # split on | but not on \| or inside `code`
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur += "|"; i += 2; continue
        if ch == "`":
            j = s.find("`", i + 1)
            if j != -1:
                cur += s[i:j + 1].replace("\\|", "|"); i = j + 1; continue
        if ch == "|":
            cells.append(cur.strip()); cur = ""
        else:
            cur += ch
        i += 1
    cells.append(cur.strip())
    return cells


def table(lines: list[str]) -> str:
    head, body = row_cells(lines[0]), [row_cells(l) for l in lines[2:]]
    h = "".join(f"<th>{inline(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


# ---------------------------------------------------------------- lists

LIST_RE = re.compile(r"^(\s*)([*-]|\d+\.)\s+(.*)$")


def render_list(items: list[tuple[int, str, str]]) -> str:
    """items = [(indent, marker, text)], with continuation text already joined."""
    out, stack = [], []                     # stack of (indent, tag)
    for indent, marker, text in items:
        tag = "ol" if marker[0].isdigit() else "ul"
        while stack and indent < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if stack and indent == stack[-1][0]:
            out.append("</li>")
        if not stack or indent > stack[-1][0]:
            task = tag == "ul" and re.match(r"\[[ xX]\]\s", text)
            out.append(f"<{tag} class='tasks'>" if task else f"<{tag}>")
            stack.append((indent, tag))
        m = re.match(r"\[([ xX])\]\s+(.*)", text)
        if m and tag == "ul":
            checked = " checked" if m.group(1).lower() == "x" else ""
            out.append(f'<li class="task"><label><input type="checkbox"{checked}> <span>{inline(m.group(2))}</span></label>')
        else:
            out.append(f"<li>{inline(text)}")
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "".join(out)


# ---------------------------------------------------------------- blocks


def convert(md: str):
    lines = md.splitlines()
    out, toc, i, title = [], [], 0, ""
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1; continue
        if ln.startswith("```"):
            lang, buf = ln[3:].strip(), []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            out.append(code_block(lang, buf)); i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1 and not title:
                title = text; i += 1; continue
            sid = slug(text)
            if level == 2:
                toc.append((sid, text, []))
            elif level == 3 and toc:
                toc[-1][2].append((sid, text))
            out.append(f'<h{level} id="{sid}">{inline(text)}<a class="anchor" href="#{sid}">#</a></h{level}>')
            i += 1; continue
        if re.match(r"^-{3,}\s*$", ln):
            out.append("<hr>"); i += 1; continue
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[i + 1]):
            buf = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                buf.append(lines[i]); i += 1
            out.append(table(buf)); continue
        if LIST_RE.match(ln):
            items = []
            while i < len(lines):
                cur = lines[i]
                lm = LIST_RE.match(cur)
                if lm:
                    items.append((len(lm.group(1)), lm.group(2), lm.group(3))); i += 1
                elif cur.strip() and cur.startswith(("  ", "\t")) and items and not cur.lstrip().startswith(("```", "|")):
                    ind, mk, tx = items[-1]
                    items[-1] = (ind, mk, tx + " " + cur.strip()); i += 1
                else:
                    break
            out.append(render_list(items)); continue
        buf = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("```", "#", "|")) \
                and not LIST_RE.match(lines[i]) and not re.match(r"^-{3,}\s*$", lines[i]):
            buf.append(lines[i].strip()); i += 1
        para = inline(" ".join(buf))
        cls = ' class="lead"' if not out else ""
        out.append(f"<p{cls}>{para}</p>")
    return title, toc, "\n".join(out)


# ---------------------------------------------------------------- page

CSS = r"""
:root{--bg:#f7f8fa;--card:#fff;--ink:#1d2330;--muted:#5d6779;--line:#e3e6ec;--accent:#2457d6;--accent-soft:#e8eefc;
--code-bg:#0f1729;--code-ink:#e6edf7;--cm:#8fa3bf;--warn:#b54708;--warn-soft:#fff4e5;--ok:#067647;--ok-soft:#e7f6ee;--shot:#6d28d9;--shot-soft:#f1eafe}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--card:#151b24;--ink:#e6e9ef;--muted:#9aa4b4;--line:#283142;--accent:#7aa2ff;
--accent-soft:#1b2640;--code-bg:#0a0f1a;--warn:#f5a25d;--warn-soft:#2a1d10;--ok:#4cc38a;--ok-soft:#10261b;--shot:#b794f6;--shot-soft:#221836}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:16px}
body{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif}
.layout{display:grid;grid-template-columns:270px minmax(0,1fr);max-width:1320px;margin:0 auto}
nav{position:sticky;top:0;height:100vh;overflow:auto;padding:28px 18px 28px 22px;border-right:1px solid var(--line)}
nav .brand{font-weight:700;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:14px}
nav ol{list-style:none;margin:0;padding:0}nav li{margin:1px 0}
nav a{display:block;padding:5px 10px;border-radius:7px;color:var(--ink);text-decoration:none;font-size:14px}
nav a:hover{background:var(--accent-soft)}nav a.active{background:var(--accent-soft);color:var(--accent);font-weight:600}
nav ol ol a{font-size:13px;color:var(--muted);padding-left:22px}
nav .progress{margin-top:18px;font-size:12.5px;color:var(--muted)}nav .bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:6px}
nav .bar i{display:block;height:100%;width:0;background:var(--ok);transition:width .2s}
main{padding:34px 48px 80px;min-width:0}
header.hero{background:linear-gradient(135deg,#2457d6,#6d28d9);color:#fff;border-radius:16px;padding:28px 32px;margin-bottom:28px}
header.hero h1{margin:0 0 6px;font-size:27px;line-height:1.25}header.hero .sub{opacity:.9;font-size:14px}
header.hero .chips{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}
header.hero .chips span{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.25);padding:3px 10px;border-radius:999px;font-size:12.5px}
h2{font-size:21px;margin:44px 0 12px;padding:14px 18px;background:var(--card);border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:10px}
h3{font-size:17px;margin:28px 0 10px}h2 .anchor,h3 .anchor{opacity:0;margin-left:8px;color:var(--muted);text-decoration:none;font-weight:400}
h2:hover .anchor,h3:hover .anchor{opacity:1}
p{margin:10px 0}p.lead{font-size:16.5px;color:var(--muted);max-width:820px}
a{color:var(--accent)}
code{font:13.2px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--accent-soft);padding:1px 6px;border-radius:5px;word-break:break-word}
strong{font-weight:650}
.once{display:inline-block;background:var(--warn-soft);color:var(--warn);border:1px solid currentColor;font-size:11.5px;font-weight:700;
 text-transform:uppercase;letter-spacing:.05em;padding:0 7px;border-radius:999px;vertical-align:1px}
.shot{display:inline-block;background:var(--shot-soft);color:var(--shot);font-weight:700;font-size:12px;padding:0 7px;border-radius:999px}
.code{position:relative;margin:14px 0 18px;border-radius:11px;background:var(--code-bg);border:1px solid #1f2a40;overflow:hidden}
.code pre{margin:0;padding:34px 18px 16px;overflow:auto}
.code pre code{background:none;padding:0;color:var(--code-ink);font-size:13px;line-height:1.6;white-space:pre;word-break:normal}
.code .cm{color:var(--cm);font-style:italic}.code .shot{font-style:normal;background:#2e1f52;color:#d6bcfa}
.code .lang{position:absolute;top:8px;left:14px;font:600 11px ui-monospace,Menlo,monospace;color:#7d8aa3;text-transform:uppercase;letter-spacing:.08em}
.code .copy{position:absolute;top:6px;right:8px;background:#1f2a40;color:#cfd8e6;border:1px solid #33415c;border-radius:6px;
 font-size:12px;padding:3px 10px;cursor:pointer}.code .copy:hover{background:#2a3754}.code .copy.done{background:var(--ok);border-color:var(--ok);color:#fff}
.tbl{overflow-x:auto;margin:14px 0 18px;border:1px solid var(--line);border-radius:11px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 13px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
th{background:var(--accent-soft);font-size:12.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
tbody tr:last-child td{border-bottom:none}tbody tr:hover td{background:rgba(36,87,214,.04)}
td:first-child{font-weight:600}td code{word-break:normal;overflow-wrap:normal}th code{background:none;padding:0;font-size:inherit}
ul,ol{padding-left:24px;margin:8px 0}li{margin:5px 0}li>ul,li>ol{margin:4px 0}
ul.tasks{list-style:none;padding-left:0}li.task label{display:flex;gap:10px;align-items:flex-start;padding:9px 12px;border:1px solid var(--line);
 border-radius:9px;background:var(--card);cursor:pointer}li.task input{margin-top:4px;width:17px;height:17px;accent-color:var(--ok)}
li.task input:checked+span{color:var(--muted);text-decoration:line-through}
hr{border:none;border-top:1px solid var(--line);margin:30px 0}
.foot{margin-top:50px;color:var(--muted);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px}
@media (max-width:900px){.layout{display:block}nav{position:static;height:auto;border-right:none;border-bottom:1px solid var(--line)}main{padding:22px 18px 60px}}
@media print{nav,.copy,.anchor{display:none!important}.layout{display:block}main{padding:0}body{background:#fff;font-size:11pt}
 header.hero{background:none;color:#000;border:2px solid #000}header.hero .chips span{border-color:#000}
 h2{break-after:avoid;background:none}.code,.tbl,li.task{break-inside:avoid}.code{border:1px solid #999}}
"""

JS = r"""
document.querySelectorAll('.code .copy').forEach(b=>b.addEventListener('click',()=>{
  const raw=b.parentElement.querySelector('pre').dataset.raw;
  navigator.clipboard.writeText(raw).then(()=>{b.textContent='Copied';b.classList.add('done');
    setTimeout(()=>{b.textContent='Copy';b.classList.remove('done')},1400)})}));
const KEY='sm-runbook-checks', boxes=[...document.querySelectorAll('li.task input')];
const saved=JSON.parse(localStorage.getItem(KEY)||'[]');
const bar=document.querySelector('nav .bar i'), lbl=document.querySelector('nav .progress b');
function upd(){const n=boxes.filter(b=>b.checked).length;if(bar){bar.style.width=(boxes.length?100*n/boxes.length:0)+'%';lbl.textContent=n+'/'+boxes.length}}
boxes.forEach((b,i)=>{if(saved[i])b.checked=true;b.addEventListener('change',()=>{
  localStorage.setItem(KEY,JSON.stringify(boxes.map(x=>x.checked)));upd()})});upd();
const links=[...document.querySelectorAll('nav a[href^="#"]')], map=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const obs=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){links.forEach(a=>a.classList.remove('active'));
  const a=map.get(e.target.id);if(a)a.classList.add('active')}}),{rootMargin:'0px 0px -75% 0px'});
document.querySelectorAll('h2[id],h3[id]').forEach(h=>obs.observe(h));
"""


def page(title: str, toc, body: str, src: str) -> str:
    nav = "".join(
        f'<li><a href="#{sid}">{inline(t)}</a>'
        + ("<ol>" + "".join(f'<li><a href="#{s}">{inline(x)}</a></li>' for s, x in subs) + "</ol>" if subs else "")
        + "</li>" for sid, t, subs in toc)
    head, _, sub = title.partition(":")
    chips = "".join(f"<span>{c}</span>" for c in
                    ("Group 127 · Variant V20", "Prayogshala · Jupyter only", "notebooks/lab_run.ipynb", "vLLM · Qwen2.5 7B / 3B", "≈ 1–2 h final run", "7 screenshots S1–S7"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><div class="layout">
<nav><div class="brand">ServiceMate · runbook</div><ol>{nav}</ol>
<div class="progress">Final checklist <b>0/0</b><div class="bar"><i></i></div></div></nav>
<main><header class="hero"><h1>{inline(head.strip())}</h1><div class="sub">{inline(sub.strip())}</div><div class="chips">{chips}</div></header>
{body}
<div class="foot">Generated from <code>{html.escape(src)}</code> by <code>tools/md2html.py</code>. Edit the Markdown, then re-run the script.</div>
</main></div><script>{JS}</script></body></html>
"""


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/lab_runbook.md")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".html")
    title, toc, body = convert(src.read_text(encoding="utf-8"))
    dst.write_text(page(title, toc, body, src.as_posix()), encoding="utf-8")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
