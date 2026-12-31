"""Build outputs/report_simple.html (plain-language, self-contained). Run: python -I 07_build_simple_html.py"""
import base64, io, pathlib, re
from html.parser import HTMLParser
from PIL import Image

R = pathlib.Path(__file__).resolve().parents[2] / "outputs"

def figure(name, caption):
    im = Image.open(R / "figures" / name).convert("RGB")
    if im.width > 1400:
        im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88, optimize=True)
    uri = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    return (f'<figure><img src="{uri}" width="{im.width}" height="{im.height}" alt="{caption}">'
            f"<figcaption>{caption}</figcaption></figure>")

GLOSSARY = [
    ("МРТ-срез", "одна плоская «картинка» изнутри головы, как ломтик из буханки хлеба. МРТ (магнитно-резонансная томография) снимает тело с помощью магнитного поля."),
    ("Классификация", "программа отвечает, что на снимке: нет опухоли или опухоль такого-то типа."),
    ("Сегментация", "программа обводит, где именно на снимке находится опухоль."),
    ("Маска", "чёрная картинка того же размера, что и снимок, где белым закрашена опухоль. Это «правильный ответ»."),
    ("Train / test", "train (обучающая часть): примеры, на которых программа учится. Test (проверочная часть): «экзамен» из снимков, которых она не должна была видеть."),
    ("Утечка данных", "экзаменационный вопрос заранее попал в учебник, поэтому оценка выходит лучше настоящей."),
    ("Dice", "оценка от 0 до 1: насколько пятно, обведённое программой, совпало с пятном на маске. 1 означает полное совпадение, 0 означает, что пятна не пересеклись."),
]

CHECKS = [("Haiku", "всё ли на месте и цело (да)"), ("Sonnet", "нет ли одинаковых снимков в учебной и проверочной части"),
          ("Neon", "размеры, цвет, яркость"), ("Hydrogen", "маски и что пишут авторы")]

def box(title, text="", cls=""):
    return f'<div class="box {cls}"><b>{title}</b>{f"<span>{text}</span>" if text else ""}</div>'

ARROW = '<div class="arrow" aria-hidden="true">↓</div>'

flow = (box("Архив со снимками") + ARROW
        + '<div class="row four">' + "".join(box(n, t) for n, t in CHECKS) + "</div>" + ARROW
        + box("Итоговый отчёт", "всё, что нашли, в одном месте") + ARROW
        + box("Следующие шаги", "подготовить снимки, убрать повторы, обучить и сравнить"))

models = ('<div class="row two"><div class="col"><h4>Отдельные модели</h4>'
          '<div class="row two">' + box("Снимок") + box("Снимок") + "</div>"
          '<div class="row two">' + ARROW + ARROW + "</div>"
          '<div class="row two">' + box("Модель 1") + box("Модель 2") + "</div>"
          '<div class="row two">' + ARROW + ARROW + "</div>"
          '<div class="row two">' + box("Какой тип?") + box("Где опухоль?") + "</div></div>"
          '<div class="col"><h4>Одна модель с двумя задачами</h4>'
          + box("Снимок") + ARROW + box("Общая модель", "смотрит на снимок один раз", "accent") + ARROW
          + '<div class="row two">' + box("Какой тип?") + box("Где опухоль?") + "</div></div></div>")

planes = ('<div class="row three">' + box("Вид сверху", "учимся", "learn") + box("Вид спереди", "учимся", "learn")
          + box("Вид сбоку", "проверяем", "exam") + "</div>"
          '<p class="small">Потом меняемся: каждый из трёх видов по одному разу становится проверочным.</p>')

FINDINGS = f"""
<h3>1. Часть экзаменационных снимков есть среди учебных</h3>
<p><b>104 снимка</b> из 1 000 проверочных есть и в учебной части; <b>99 из них</b> с менингиомой. Это как если бы ученику на экзамене дали задачи, которые он решал дома: оценка будет завышена.</p>
<p><b>Что делать:</b> убрать их из проверки. Останется 896 снимков для классификации и 756 для сегментации.</p>
{figure("02_leakage_examples.png", "Сравните в каждой паре левую картинку (из проверки) с правой (из обучения): это тот же или почти тот же срез.")}

<h3>2. Снимки «без опухоли» оформлены по-другому</h3>
<p>По описаниям из внешних источников, они взяты из другого набора. Все они (<b>100%</b>) сохранены в «цветном» формате, хотя выглядят чёрно-белыми (среди снимков с опухолью так сохранена только часть). <b>59.4%</b> имеют необычный размер, которого нет у снимков с опухолью. У <b>672</b> в файле есть пометка «поверни меня», у снимков с опухолью таких пометок с поворотом нет.</p>
<p>Представьте, что все фото кошек квадратные, а собак прямоугольные. Тогда можно «узнавать» животных по форме фото, даже не глядя на них. Так и модель может жульничать по форме файла.</p>
<p><b>Что делать:</b> привести все снимки к одному виду. Это убирает явные подсказки, но, возможно, не все.</p>
{figure("03_sample_grid.png", "Посмотрите на нижний ряд (No Tumor, «без опухоли»): у картинок другая форма, а две из них лежат вверх ногами или на боку.")}

<h3>3. Опухоли маленькие</h3>
<p>У типичного снимка опухоль занимает всего <b>1.26%</b> площади. Программа, которая всегда отвечает «здесь опухоли нет», окажется права почти во всех точках картинки и при этом будет совершенно бесполезна. Поэтому мы измеряем <b>Dice</b>: насколько совпало именно пятно опухоли.</p>
{figure("04_area_fraction_hist.png", "Слева высокие столбики стоят у самого нуля, то есть большинство опухолей занимает лишь несколько процентов снимка (график считает и бледные краевые точки, поэтому средняя черта на нём 1.43%, а не 1.26%).")}

<h3>4. Края масок размыты</h3>
<p>Маска должна быть строго чёрно-белой, но во всех 4 793 масках есть серые точки. Правило простое: всё, что светлее середины между чёрным и белым, считаем белым (опухолью), остальное чёрным.</p>
{figure("04_overlays_grid.png", "Красное пятно показывает маску поверх снимка, а рваная жёлтая кайма вокруг него появляется из-за тех самых бледных краевых точек.")}

<h3>5. Нет номеров пациентов</h3>
<p>Мы не знаем, какой снимок чей. Поэтому нельзя проверить, не попали ли срезы одного человека и в обучение, и в проверку. Это мы честно указываем как ограничение.</p>
"""

# optional "Результаты" section (src/eda/13_analyze.py report); absent file = original page
extra = (R / "13_html_simple.html").read_text(encoding="utf-8") if (R / "13_html_simple.html").exists() else ""
PRE = """<h2>Почему мы взяли «подученную» модель, а не пустую</h2>
<p>Представьте двух стажёров-рентгенологов. Первый уже пару лет рассматривал тысячи обычных фотографий: умеет видеть контуры, формы, фактуру, но мозг никогда не видел. Второй не умеет вообще ничего. Если дать обоим только 4 800 снимков, первый научится гораздо быстрее и ошибаться будет реже. Поэтому мы взяли первого.</p>
<ul><li>Схемы моделей (U-Net и ResNet34) стандартные, готовые из библиотеки. Мы их не придумывали.</li>
<li>Заготовка «умеет видеть» взята из ImageNet: это миллион обычных фото, снимков мозга там нет. <b>Но все 42 модели мы потом полностью доучили сами на снимках мозга из BRISC.</b></li>
<li>Почему не с нуля: 4 800 снимков мало, чтобы выучить и «как смотреть вообще», и «как выглядит опухоль». Обучение шло бы дольше, а на новых снимках (особенно с непривычного направления) модель обычно ошибается чаще. В медицине с небольшими данными так делают почти всегда.</li>
<li><b>Честно:</b> вариант «с нуля» мы не проверяли. Это одна настройка и ещё примерно одна ночь обучения.</li></ul>
"""

terms = "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in GLOSSARY)
CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c2128;--mut:#57606a;--line:#d0d7de;--soft:#f4f6f8;--link:#0b62c4;--accent:#e3f0ff;--learn:#e4f5e6;--exam:#fdeccd}
@media (prefers-color-scheme:dark){:root{--bg:#0f1317;--fg:#e6ebf0;--mut:#a3aeba;--line:#313a43;--soft:#181e24;--link:#7ab8ff;--accent:#15304d;--learn:#163b22;--exam:#48360f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:19px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow-wrap:break-word}
main{max-width:800px;margin:0 auto;padding:16px 20px 48px}
h1{font-size:2rem;line-height:1.25}h2{margin-top:2.6rem;border-bottom:2px solid var(--line);padding-bottom:.3rem;line-height:1.3}h3{margin-top:2rem;line-height:1.3}h4{margin:0 0 .6rem;font-size:1rem;text-align:center}
a{color:var(--link)}dl{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:4px 20px 14px}dt{font-weight:700;margin-top:10px}dd{margin:0}
figure{margin:1.4rem 0;text-align:center}img{max-width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:8px}figcaption{color:var(--mut);font-size:16px;line-height:1.45}
.diagram{border:1px solid var(--line);border-radius:10px;padding:14px;margin:1rem 0;font-size:16px;line-height:1.35}
.row{display:grid;gap:8px}.two{grid-template-columns:1fr 1fr}.three{grid-template-columns:repeat(3,1fr)}.four{grid-template-columns:repeat(4,1fr)}.diagram>.row.two{gap:24px}
.box{background:var(--soft);border:2px solid var(--line);border-radius:8px;padding:8px;text-align:center}.box b{display:block}.box span{display:block;color:var(--mut);font-size:14px}
.accent{background:var(--accent)}.learn{background:var(--learn)}.exam{background:var(--exam)}.arrow{text-align:center;color:var(--mut);font-size:22px}.small{font-size:16px;color:var(--mut);text-align:center;margin:.6rem 0 0}
.more{display:block;margin-top:2.5rem;padding:14px;border:2px solid var(--link);border-radius:10px;text-align:center;font-weight:700}
@media (max-width:600px){.four{grid-template-columns:1fr 1fr}.diagram>.row.two{grid-template-columns:1fr}}
@media print{:root{--bg:#fff;--fg:#000;--mut:#333;--line:#999;--soft:#f3f3f3;--link:#000;--accent:#eee;--learn:#eee;--exam:#ddd}body{font-size:12pt}main{max-width:none;padding:0}
h2,h3{break-after:avoid}figure,.diagram,dl div{break-inside:avoid}.box{-webkit-print-color-adjust:exact;print-color-adjust:exact}img{max-height:22cm;width:auto}}
"""

html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Снимки мозга простыми словами</title><style>{CSS}</style></head><body><main>
<h1>Снимки мозга простыми словами: что мы проверили и что нашли</h1>

<h2>Словарик</h2>
<dl>{terms}</dl>

<h2>Что за данные и зачем</h2>
<p>У нас <b>6 000 снимков МРТ мозга</b>. Каждый снимок это один срез, как ломтик хлеба. Цель: научить программу (её называют <b>модель</b>) помогать врачу в двух делах:</p>
<ol><li><b>Классификация:</b> есть ли опухоль и какая. Видов три: глиома (растёт из вспомогательных клеток мозга), менингиома (из оболочек мозга) и опухоль гипофиза (маленькой железы под мозгом).</li>
<li><b>Сегментация:</b> обвести опухоль.</li></ol>
<p>Для этого у части снимков (у 4 793) есть <b>маска</b>: чёрная картинка, где белым закрашена опухоль. Это «правильный ответ».</p>

<h2>Что сделали</h2>
<p>Сначала проверили данные, как проверяют продукты перед готовкой. Работали четыре помощника, у каждого своё задание. Потом мы обучили модели, их результаты в самом конце страницы.</p>
<div class="diagram" role="group" aria-label="Схема работы: архив, четыре проверки, итоговый отчёт, следующие шаги">{flow}</div>

<h2>Что нашли</h2>
{FINDINGS}

<h2>Главный вопрос</h2>
<p>Станет ли модель умнее, если учить её сразу двум вещам: называть тип опухоли и обводить её?</p>
<p><b>Идея:</b> обводя опухоль, модель учится смотреть на неё, а не на размер файла. Это было только предположение; мы его проверили, итог в конце страницы: оно не подтвердилось.</p>
<div class="diagram" role="group" aria-label="Сравнение: две отдельные модели или одна модель с двумя задачами">{models}</div>
<p><b>Проверка:</b> учим на снимках, сделанных с двух направлений, а проверяем на третьем, которого модель не видела.</p>
<div class="diagram" role="group" aria-label="Учим на двух видах головы, проверяем на третьем">{planes}</div>

<h2>Что делали дальше (это уже сделано, итоги ниже)</h2>
<ol><li><b>Подготовить снимки:</b> один размер, чёрно-белые, без неправильных поворотов, маски строго чёрно-белые.</li>
<li><b>Убрать повторы из проверки.</b></li>
<li><b>Обучить «по отдельности» и «вместе»</b> и сравнить, что лучше.</li></ol>
<p>Это учебное исследование, а не медицинский прибор: ставить диагноз по такой программе нельзя.</p>

{PRE if extra else ""}{extra}
<a class="more" href="report.html">Подробный технический отчёт →</a>
</main></body></html>
"""
(R / "report_simple.html").write_text(html, encoding="utf-8", newline="\n")

class Check(HTMLParser):
    VOID = {"meta", "img", "br", "hr", "input", "link"}
    def __init__(self):
        super().__init__()
        self.stack, self.srcs, self.links = [], [], []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in self.VOID: self.stack.append(tag)
        if tag == "img": self.srcs.append(a["src"])
        if tag == "a": self.links.append(a["href"])
    def handle_endtag(self, tag):
        assert self.stack and self.stack.pop() == tag, f"unbalanced </{tag}> at {self.getpos()}"

c = Check()
c.feed(html)
c.close()
assert not c.stack, c.stack
assert len(c.srcs) == 4 + extra.count("<img ") and all(s.startswith("data:image/") for s in c.srcs)
for s in c.srcs:
    Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1]))).verify()
assert c.links == ["report.html"] and (R / "report.html").is_file()
assert not re.search(r'(src|href)="https?:|url\(|<script', html)
final = (R / "00_FINAL_REPORT.md").read_text(encoding="utf-8")
for n in ("6 000", "4 793", "104", "99", "100%", "59.4%", "672", "1.26%", "1.43%", "896", "756", "1 000"):
    assert n in final and n in html, n
size = (R / "report_simple.html").stat().st_size
assert size < 8 * 2**20
print(f"OK: {size} bytes ({size / 2**20:.2f} MB), {len(c.srcs)}/{4 + extra.count('<img ')} images embedded, parsed without errors")
