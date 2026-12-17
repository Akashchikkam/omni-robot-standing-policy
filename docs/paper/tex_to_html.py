"""Preview only: turn docs/paper/main.tex (this paper's simple LaTeX) into paper_preview.html, then print it to PDF
with the installed Chrome (no LaTeX needed). arXiv builds the real PDF from main.tex.
    python3 docs/paper/tex_to_html.py && "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless \
        --no-pdf-header-footer --print-to-pdf=docs/paper/paper_preview.pdf docs/paper/paper_preview.html"""
import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "main.tex").read_text()
body = s.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]

MATH = [(r"^\circ", "°"), (r"\pm", "±"), (r"\times", "×"), (r"\rightarrow", "→"), (r"\gamma", "γ"), (r"\pi", "π"),
        (r"\sqrt{gL}", "√(gL)"), (r"\in", "∈"), (r"\{", "{"), (r"\}", "}"), (r"10^{-4}", "10<sup>−4</sup>"),
        (r"-1", "−1"), (r"$-$", "−")]


def inline(t):
    t = t.replace(r"\%", "%").replace(r"\,", "\u2009").replace("~", "\u00a0").replace("---", "—").replace("--", "–")
    t = t.replace(r"{,}", ",").replace(r"\&", "&").replace(r"\_", "_").replace("``", "“").replace("''", "”")
    t = t.replace(r"\\", "<br>").replace("\\ ", " ")

    def math(m):
        x = m.group(1)
        for a, b in MATH:
            x = x.replace(a, b)
        x = re.sub(r"_([a-z])", r"<sub>\1</sub>", x)
        x = x.replace("\\", "")
        return x
    t = re.sub(r"\$([^$]+)\$", math, t)
    for cmd, tag in (("textbf", "b"), ("emph", "i"), ("texttt", "code")):
        t = re.sub(r"\\%s\{([^{}]*)\}" % cmd, r"<%s>\1</%s>" % (tag, tag), t)
    t = re.sub(r"\\url\{([^}]*)\}", r'<a href="\1">\1</a>', t)
    t = re.sub(r"\\cite\{([^}]*)\}", lambda m: "[" + ", ".join(str(CITE[c.strip()]) for c in m.group(1).split(",")) + "]", t)
    t = re.sub(r"(Table|Figure|Section|Figures)~?\\ref\{([^}]*)\}", lambda m: f"{m.group(1)} {REF[m.group(2)]}", t)
    t = re.sub(r"\\ref\{([^}]*)\}", lambda m: str(REF[m.group(1)]), t)
    t = re.sub(r"\\label\{[^}]*\}", "", t)
    t = t.replace(r"\large", "").replace(r"\centering", "")
    return t


# numbering: citations in bibliography order, figures/tables/sections in order of appearance
CITE = {k: i + 1 for i, k in enumerate(re.findall(r"\\bibitem\{([^}]+)\}", body))}
REF, nsec, nfig, ntab = {}, 0, 0, 0
for m in re.finditer(r"\\(section|subsection)\*?\{|\\begin\{(figure|table)\}|\\label\{([^}]+)\}", body):
    if m.group(1) == "section" and not body[m.end() - 2] == "*":
        nsec += 1; sub = 0; cur = str(nsec)
    elif m.group(1) == "subsection":
        sub += 1; cur = f"{nsec}.{sub}"
    elif m.group(2) == "figure":
        nfig += 1; cur = str(nfig)
    elif m.group(2) == "table":
        ntab += 1; cur = str(ntab)
    elif m.group(3):
        REF[m.group(3)] = cur

out, nsec, nfig, ntab = [], 0, 0, 0
title = inline(re.search(r"\\title\{(.*?)\}\n\\author", s, re.S).group(1))
author = inline(re.search(r"\\author\{(.*?)\}\n", s, re.S).group(1))
out.append(f'<h1 class="title">{title}</h1><p class="author">{author}<br>December 2026</p>')
blocks = re.split(r"(\\begin\{(?:abstract|figure|table|itemize|equation|thebibliography)\}.*?\\end\{(?:abstract|figure|table|itemize|equation|thebibliography)\})",
                  body.replace(r"\maketitle", ""), flags=re.S)
for b in blocks:
    if b.startswith(r"\begin{abstract}"):
        out.append('<div class="abstract"><b>Abstract.</b> ' + inline(b[16:-14]) + "</div>")
    elif b.startswith(r"\begin{figure}"):
        nfig += 1
        img = re.search(r"\\includegraphics\[width=([\d.]*)\\linewidth\]\{([^}]+)\}", b)
        w = float(img.group(1) or 1) * 100
        cap = inline(re.search(r"\\caption\{(.*)\}\s*\\label", b, re.S).group(1))
        out.append(f'<figure><img src="{img.group(2)}" style="width:{w:.0f}%"><figcaption><b>Figure {nfig}.</b> {cap}</figcaption></figure>')
    elif b.startswith(r"\begin{table}"):
        ntab += 1
        cap = inline(re.search(r"\\caption\{(.*?)\}\s*\\label", b, re.S).group(1))
        i = b.index(r"\begin{tabular}") + len(r"\begin{tabular}")
        depth = 0
        for k in range(i, len(b)):                       # skip the column spec {..{..}..} (nested braces)
            depth += {"{": 1, "}": -1}.get(b[k], 0)
            if depth == 0:
                break
        tab = b[k + 1:b.index(r"\end{tabular}")]
        rows, head = [], True
        for ln in tab.split(r"\\"):
            ln = ln.strip()
            for rule in (r"\toprule", r"\bottomrule"):
                ln = ln.replace(rule, "")
            mid = r"\midrule" in ln
            ln = ln.replace(r"\midrule", "").strip()
            if not ln:
                continue
            mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", ln)
            if mc:
                rows.append(f'<tr class="sub"><td colspan="{mc.group(1)}">{inline(mc.group(2))}</td></tr>')
                continue
            cells = [inline(c.strip()) for c in ln.split("&")]
            tag = "th" if head else "td"
            rows.append(("<tr class='rule'>" if mid and not head else "<tr>") + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
            head = False
        out.append(f'<div class="tbl"><p class="cap"><b>Table {ntab}.</b> {cap}</p><table>{"".join(rows)}</table></div>')
    elif b.startswith(r"\begin{itemize}"):
        items = [inline(i.strip()) for i in b[15:-13].split(r"\item") if i.strip()]
        out.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
    elif b.startswith(r"\begin{equation}"):
        x = b[16:-14].strip()
        x = x.replace(r"\frac{s_j\,q_j}{\pi}", "s<sub>j</sub> q<sub>j</sub> / π")
        out.append(f'<p class="eq">{inline("$" + x + "$")}&nbsp;&nbsp;&nbsp;(1)</p>')
    elif b.startswith(r"\begin{thebibliography}"):
        items = re.findall(r"\\bibitem\{[^}]+\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", b, re.S)
        out.append("<h2>References</h2><ol class='bib'>" + "".join(f"<li>{inline(re.sub(r'\\newblock', '', i).strip())}</li>" for i in items) + "</ol>")
    else:
        for part in re.split(r"(\\section\*?\{[^}]*\}|\\subsection\{[^}]*\}(?:\\label\{[^}]*\})?)", b):
            m = re.match(r"\\(section|subsection)(\*?)\{([^}]*)\}", part)
            if m:
                if m.group(1) == "section":
                    if m.group(2):
                        out.append(f"<h2>{inline(m.group(3))}</h2>")
                    else:
                        nsec += 1; sub = 0
                        out.append(f"<h2>{nsec}&nbsp;&nbsp;{inline(m.group(3))}</h2>")
                else:
                    sub += 1
                    out.append(f"<h3>{nsec}.{sub}&nbsp;&nbsp;{inline(m.group(3))}</h3>")
                continue
            for para in re.split(r"\n\s*\n", part):
                if para.strip():
                    out.append(f"<p>{inline(para.strip())}</p>")

css = """
@page { size: A4; margin: 22mm 20mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 11.5pt; line-height: 1.38; color: #111; }
h1.title { font-size: 19pt; text-align: center; margin: 0 0 8px; line-height: 1.25; }
p.author { text-align: center; margin: 0 0 18px; }
h2 { font-size: 14pt; margin: 18px 0 6px; page-break-after: avoid; } h3 { font-size: 12pt; margin: 12px 0 4px; page-break-after: avoid; }
p { text-align: justify; margin: 0 0 8px; }
.abstract { margin: 0 32px 16px; font-size: 10.8pt; text-align: justify; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figcaption { font-size: 10pt; text-align: left; margin-top: 4px; }
.tbl { margin: 12px 0; page-break-inside: avoid; }
.cap { font-size: 10pt; margin-bottom: 4px; }
table { border-collapse: collapse; margin: 0 auto; font-size: 10pt; border-top: 1.5px solid #000; border-bottom: 1.5px solid #000; }
th { border-bottom: 1px solid #000; padding: 3px 8px; text-align: left; }
td { padding: 2px 8px; vertical-align: top; } tr.rule td { border-top: 1px solid #000; }
tr.sub td { font-style: italic; border-top: 1px solid #000; }
p.eq { text-align: center; } code { font-family: Menlo, monospace; font-size: 9.5pt; }
ol.bib { font-size: 10pt; padding-left: 22px; } ul { margin: 4px 0 8px; }
a { color: #111; }
"""
(HERE / "paper_preview.html").write_text(
    f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>paper preview</title><style>{css}</style></head><body>'
    + "\n".join(out) + "</body></html>")
print("->", HERE / "paper_preview.html")
