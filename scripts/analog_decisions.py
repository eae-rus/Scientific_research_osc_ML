"""Generate the private analog part of the single V3 review."""
import json
from hashlib import sha256
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlparse

from .analog_review import DEST, read, write

QUESTIONS = [
    ("710–711", (710,), "IВ1СШ и IВ2СШ без фазы", "10 DAT · 52 канала",
     "Оба ключа дают Bus-2, B. В шести записях по три одноимённых входа на ввод, в четырёх по два. Подписанных соседей A и C нет.",
     "Сохранить номер ввода 1 или 2 и позицию без фазы. Не выдавать эти входы за B.",
     "Оставить оба старых назначения B на Bus-2, сохранив дубли по позиции."),
    ("2233", (2233,), "iN с незавершённым кодом", "2 DAT · 2 канала",
     "В обеих записях A4 имеет единицу A и цепь 4 после iA, iB, iC. У одного прибора есть отдельный i0sef.",
     "Присвоить I | Bus-1 | phase: N только точному iN с пустой фазой в этом комплекте. i0sef не менять.",
     "Сохранить iN без назначения нейтрали до подтверждения схемы."),
    ("2360 и 774", (2360,), "IN и IN Sensible", "1 DAT · 2 канала",
     "A4 и A5 имеют одинаковые коэффициенты и один код N. Равенство шкал не доказывает взаимозаменяемость.",
     "Оставить IN основной нейтралью, IN Sensible хранить отдельным каналом без подстановки вместо IN.",
     "Оставить обе позиции с кодом N без выбора основной нейтрали."),
    ("50–52", (50,), "UaСШ, UbСШ, UcСШ", "6 687 DAT · 20 061 канал",
     "A4, A8, A16 подписаны A, B, C. Словарь даёт СШ1, на которой уже есть тройка A1–A3. Промежуточные каналы не удаляем.",
     "Сохранить явные фазы в отдельной группе без привязки к секции. Не переносить A1–A3 на КЛ.",
     "Подтвердить A4, A8, A16 как общую СШ0 только для этой схемы, оставить A1–A3 на СШ1."),
]


def read_decisions(path, *, folder=DEST, version="08b.1"):
    """Validate author choices against this exact local review. No dictionary writes."""
    doc = json.loads(Path(path).read_text("utf-8-sig"))
    basis = sha256((folder/"V3.csv").read_bytes()).hexdigest()
    if doc.get("version") != version or doc.get("basis") != basis:
        raise ValueError("different review snapshot")
    rows = doc["rows"]
    if [r["id"] for r in rows] != [r["id"] for r in read(folder/"V3.csv")]:
        raise ValueError("different review rows")
    if any(r["decision"] not in ("", "А", "Б", "Отложить") or not isinstance(r["note"],str) for r in rows):
        raise ValueError("invalid choice")
    return rows


def build():
    samples = read(DEST/"examples.csv")
    sample_counts = {(r["row"],len(r["positions"].split())):int(r["records"]) for r in samples}
    assert sample_counts == {("710",2):4, ("710",3):6, ("711",2):4, ("711",3):6,
                             ("50",1):6687, ("36",2):27, ("2233",1):2, ("2360",1):1}
    render(samples, QUESTIONS, DEST, write, 1, "08b", "08б", "Аналоговые каналы")


def render(samples, questions, folder, save, start, version, stage, heading):
    cards = []
    rules = []
    for number, (ids, indexes, title, count, difference, primary, alternative) in enumerate(questions, start):
        links = []
        evidence = [r for r in samples if int(r["row"]) in indexes]
        assert evidence
        for r in evidence:
            path = Path(unquote(urlparse(r["CFG"]).path[1:]))
            assert sha256(path.read_bytes()).hexdigest() == r["sha256"]
            assert path.with_suffix(".dat").is_file()
            links.append(f'<details><summary>{r["hash"]} · {r.get("kind","A")}{escape(r["positions"])}</summary>'
                         f'<small>SHA-256 CFG {r["sha256"]}</small><pre>{escape(r["details"])}</pre></details>'
                         f'<a href="{escape(r["CFG"])}">Открыть CFG</a> · '
                         f'<a href="{escape(path.with_suffix(".dat").as_uri())}">Парный DAT</a>')
        number_id = f"В3-{number}"
        rules.append(dict(id=number_id, rows=ids, title=title, count=count, difference=difference,
                          recommendation=primary, alternative=alternative,
                          examples=" ".join(r["hash"] for r in evidence),
                          sha256=" ".join(r["sha256"] for r in evidence), decision=""))
        cards.append(f"""<article id="q{number}"><small>{number_id} · строки {ids} · {count}</small>
<h2>{title}</h2><p>{difference}</p><p><b>А · Рекомендация</b> {primary}</p><p><b>Б</b> {alternative}</p>
{''.join(links)}<p><label>Решение <select onchange="refresh()"><option value="">Выберите</option>
<option>А</option><option>Б</option><option>Отложить</option></select></label>
<input placeholder="Уточнение или исключение"></p></article>""")
    save("V3.csv",rules)
    digest = sha256((folder/"V3.csv").read_bytes()).hexdigest()
    help_text = (f"Откройте V3.html в браузере. Выберите А, Б или «Отложить» в строках В3-{start}–В3-{start+len(cards)-1}. "
                 "Нажмите «Скачать решения» до закрытия вкладки и сообщите путь к JSON. "
                 "Можно ответить в чате номерами и буквами. Вымышленный пример — В3-0, датчик X, решение А, сохранить оба входа.")
    (folder/"README.txt").write_text(help_text,encoding="utf-8-sig")
    html = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><title>В3 · Аналоги · 08б</title>
<style>body{font:16px/1.45 system-ui;background:#f2f5f7;color:#183445;margin:auto;max-width:930px;padding:20px}
header{position:sticky;top:0;background:#183445;color:white;padding:13px;border-radius:9px}
button,select,input{font:inherit;padding:6px;border:1px solid #899ca4;border-radius:6px}
button{background:#9ce7d0}article{background:white;margin:16px 0;border-radius:10px;padding:20px}
input{width:50%}small,b,a{color:#00634f}summary{cursor:pointer}pre{overflow:auto;background:#eff6fa;padding:10px}
h2{margin:5px 0}a{margin-right:6px}</style><h1>В3 · Аналоговые каналы</h1>П7 · 08б · COMTRADE
<p>""" + help_text + """</p><header><select id="filter" onchange="refresh()"><option>Все</option>
<option>Без решения</option><option>С решением</option></select> <button onclick="downloadChoices()">Скачать решения</button>
<span id="count"></span></header>""" + "".join(cards) + """
<script>
const cards=[...document.querySelectorAll('article')];
function choices(){return cards.map((card,i)=>({id:'В3-'+(i+1),decision:card.querySelector('select').value,
note:card.querySelector('input').value}))}
function refresh(){const mode=document.getElementById('filter').selectedIndex, entries=choices();
cards.forEach((card,i)=>card.hidden=mode==1?!!entries[i].decision:mode==2?!entries[i].decision:false);
document.getElementById('count').textContent='Выбрано '+entries.filter(e=>e.decision).length+' из '+cards.length}
function downloadChoices(){const a=document.createElement('a');a.download='V3-08b.json';
a.href=URL.createObjectURL(new Blob([JSON.stringify({version:'08b.1',basis:'""" + digest + """',rows:choices()},null,2)],{type:'application/json'}));a.click()}
refresh()</script></html>"""
    html = (html.replace("Аналоговые каналы",heading).replace("Аналоги · 08б",heading+" · "+stage)
            .replace("П7 · 08б","П7 · "+stage).replace("08b.1",version+".1")
            .replace("V3-08b.json",f"V3-{version}.json").replace("В3-'+(i+1)",f"В3-'+(i+{start})"))
    (folder/"V3.html").write_text(html,encoding="utf8")
    print("V3",digest)


if __name__=="__main__":
    build()
