"""Build eda_reports/report.html (self-contained) from 00_FINAL_REPORT.md and the figures. Run: python -I 06_build_html.py"""
import base64, io, pathlib, re
from html.parser import HTMLParser
import markdown
from PIL import Image

R = pathlib.Path(__file__).resolve().parent.parent / "eda_reports"

# file -> (markdown line prefix the figure goes BEFORE, caption)
FIGS = {
    "03_class_plane_distribution.png": ("### 1.4 ", "Распределение классов и плоскостей по train и test."),
    "02_leakage_examples.png": ("**A2. ", "Пары test (слева) / train (справа): идентичные файлы, копии того же среза и очень похожие срезы."),
    "03_resolutions.png": ("**A4. ", "Разрешения изображений: нестандартные размеры встречаются у no_tumor."),
    "03_sample_grid.png": ("**A5. ", "Примеры по классам и плоскостям в сохранённой ориентации, без применения EXIF."),
    "04_area_fraction_hist.png": ("**A7. ", "Доля площади опухоли в кадре, всего и по классам."),
    "04_overlays_grid.png": ("**A8. ", "Примеры изображений с наложенными масками."),
    "03_intensity_histograms.png": ("**A10. ", "Гистограммы яркости по классам."),
}

def data_uri(name):
    im = Image.open(R / name).convert("RGB")
    if im.width > 1400:
        im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
    out = []
    for fmt, kw in (("PNG", {"optimize": True}), ("JPEG", {"quality": 88, "optimize": True})):
        b = io.BytesIO()
        im.save(b, fmt, **kw)
        out.append((len(b.getvalue()), fmt.lower(), b.getvalue()))
    _, fmt, raw = min(out)
    return f"data:image/{fmt};base64,{base64.b64encode(raw).decode()}", im.size

src = (R / "00_FINAL_REPORT.md").read_text(encoding="utf-8")
src = re.sub(r"(?m)^   - ", "    - ", src)  # python-markdown needs 4 spaces for nested lists

def convert(text):
    return markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "sane_lists"],
                             extension_configs={"toc": {"slugify": lambda v, s: "s" + v.split()[0].strip(".").replace(".", "-")}})

body = convert(src)

md = src
for i, (name, (before, _)) in enumerate(FIGS.items()):
    md, n = re.subn(rf"(?m)^(?={re.escape(before)})", f"<div>FIG{i}</div>\n\n", md)
    assert n == 1, (name, n)
page = convert(md)
for i, (name, (_, cap)) in enumerate(FIGS.items()):
    uri, (w, h) = data_uri(name)
    page = page.replace(f"<div>FIG{i}</div>",
        f'<figure><img src="{uri}" width="{w}" height="{h}" alt="{cap}"><figcaption>{cap}</figcaption></figure>')

# text of the report must survive figure insertion untouched
squash = lambda h: re.sub(r"\n+", "\n", re.sub(r"<figure>.*?</figure>", "", h, flags=re.S))
assert squash(page) == squash(body)

LEVELS = {"Критическая": "crit", "Высокая": "high", "Средняя": "mid", "Низкая": "low"}
page = re.sub(r"<td([^>]*)><strong>(%s)</strong></td>" % "|".join(LEVELS),
              lambda m: f'<td{m[1]}><span class="badge {LEVELS[m[2]]}">{m[2]}</span></td>', page)
NUM = re.compile(r"^[\d\s.,%/()×–≈≥≤+-]*\d[\d\s.,%/()×–≈≥≤+-]*$")
page = re.sub(r"<td>(.*?)</td>", lambda m: f'<td class="num">{m[1]}</td>'
              if NUM.match(re.sub(r"<[^>]+>", "", m[1])) else m[0], page)
page = page.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")

toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in re.findall(r'<h2 id="(s\d)">(.*?)</h2>', page))
assert toc.count("<a ") == 5
# optional "Результаты" section (eda_scripts/13_analyze.py report); absent file = original page
extra = (R / "13_html_tech.html").read_text(encoding="utf-8") if (R / "13_html_tech.html").exists() else ""
if extra:
    toc += '<a href="#spre">Предобучение</a>'
    toc += '<a href="#s6">Результаты</a>'

PRE = """<h2 id="spre">Почему предобученная модель, а не с нуля</h2>
<ul><li>Архитектуры (U-Net, энкодер ResNet34) стандартные, из библиотеки <code>segmentation_models_pytorch</code>; мы их не изобретали.</li>
<li>Энкодер инициализирован весами ImageNet (около 1 млн обычных фотографий, МРТ среди них нет): он уже умеет находить края, формы и текстуры, о мозге не знает ничего. <b>Все 42 модели затем полностью обучены нами на BRISC MRI</b> (веса не замораживались).</li>
<li>Почему не с нуля: около 4 800 обучающих изображений мало, чтобы одновременно выучить низкоуровневые признаки и медицинскую задачу; сходимость медленнее; обобщение на невиданные данные обычно хуже, а наше главное слабое место как раз невиданная плоскость. Для малых медицинских датасетов это стандартная практика.</li>
<li><b>Честная оговорка:</b> эксперимент «с нуля» мы не запускали. Это одна настройка (<code>encoder_weights=None</code>) и примерно ещё одна ночь обучения.</li></ul>
"""

CARDS = [("6 000 / 4 793", "изображений classification / segmentation"),
         ("104", "test-среза с копией в train (99 meningioma)"),
         ("100% · 59.4% · 672", "shortcut no_tumor: RGB · нестандартные размеры · EXIF-поворот"),
         ("896 / 756", "cleaned test: classification / segmentation")]
cards = "".join(f"<div><b>{v}</b><span>{t}</span></div>" for v, t in CARDS)

CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c2128;--mut:#59636e;--line:#d8dee4;--soft:#f5f7f9;--link:#0b62c4}
@media (prefers-color-scheme:dark){:root{--bg:#0f1317;--fg:#e3e8ee;--mut:#9aa5b1;--line:#2d353d;--soft:#181e24;--link:#6cb0ff}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:4.5rem}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow-wrap:break-word}
main,header{max-width:960px;margin:0 auto;padding:0 20px}
nav{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);margin:1rem 0}
nav div{max-width:960px;margin:0 auto;padding:8px 20px;display:flex;gap:4px 18px;overflow-x:auto;white-space:nowrap;font-size:14px}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.9rem;line-height:1.25;margin:2rem 0 1rem}h2{margin-top:2.5rem;border-bottom:2px solid var(--line);padding-bottom:.3rem}h3{margin-top:1.8rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.cards div{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.cards b{display:block;font-size:1.35rem;font-variant-numeric:tabular-nums}.cards span{color:var(--mut);font-size:13px;line-height:1.35;display:block}
.tw{overflow-x:auto;margin:1rem 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;overflow-wrap:normal}
th,td{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}th{background:var(--soft)}
tbody tr:nth-child(even){background:var(--soft)}td.num{text-align:right;font-variant-numeric:tabular-nums}
code{background:var(--soft);border-radius:4px;padding:.1em .35em;font-size:.9em}pre{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;line-height:1.4}pre code{padding:0}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap;color:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.crit{background:#b3261e}.high{background:#b45309}.mid{background:#f2cc4d;color:#1c2128}.low{background:#4b6472}
figure{margin:1.5rem 0;text-align:center}img{max-width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px}figcaption{color:var(--mut);font-size:13px}
@media print{:root{--bg:#fff;--fg:#000;--mut:#444;--line:#bbb;--soft:#f3f3f3;--link:#000}nav{display:none}body{font-size:11pt}main,header{max-width:none;padding:0}
h2,h3{break-after:avoid}figure,tr,.cards{break-inside:avoid}.tw,pre{overflow:visible}pre{white-space:pre-wrap}table{font-size:9pt;overflow-wrap:anywhere}img{max-height:23cm;width:auto}}
"""

h1, rest = page.split("</h1>", 1)
title = re.sub(r"<[^>]+>", "", h1)
html = (f'<!DOCTYPE html>\n<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{title}</title><style>{CSS}</style></head><body>\n<header>{h1}</h1><section class="cards" aria-label="Ключевые числа">{cards}</section></header>\n'
        f'<nav aria-label="Содержание"><div>{toc}</div></nav>\n<main>{rest}{PRE if extra else ""}{extra}</main></body></html>\n')
(R / "report.html").write_text(html, encoding="utf-8", newline="\n")

class Check(HTMLParser):
    VOID = {"meta", "img", "br", "hr", "input", "link"}
    def __init__(self):
        super().__init__()
        self.stack, self.srcs, self.ids, self.refs = [], [], set(), []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in self.VOID: self.stack.append(tag)
        if tag == "img": self.srcs.append(a["src"])
        if "id" in a: self.ids.add(a["id"])
        if tag == "a": self.refs.append(a.get("href", ""))
    def handle_endtag(self, tag):
        if tag not in self.VOID:
            assert self.stack and self.stack.pop() == tag, f"unbalanced </{tag}> at {self.getpos()}"

c = Check()
c.feed((R / "report.html").read_text(encoding="utf-8"))
c.close()
assert not c.stack, c.stack
assert len(c.srcs) == len(FIGS) + extra.count("<img ") and all(s.startswith("data:image/") for s in c.srcs)
for s in c.srcs:
    Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1]))).verify()
assert all(r[1:] in c.ids for r in c.refs if r.startswith("#"))
assert not re.search(r'(src|href)="https?:|url\(|<script', html)
size = (R / "report.html").stat().st_size
assert size < 8 * 2**20
badges, tables = html.count("<span class=\"badge "), html.count("<table>")
print(f"OK: {size} bytes ({size / 2**20:.2f} MB), {len(c.srcs)}/{len(FIGS) + extra.count('<img ')} images embedded, "
      f"{badges} badges, {tables} tables, parsed without errors")
