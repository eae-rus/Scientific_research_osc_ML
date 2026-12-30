"""Private 08a author table. Run after scripts.voltage_sources."""
import csv
import json
from collections import defaultdict, Counter
from hashlib import file_digest, sha256
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlparse

from osc_tools.data_management.analog_plan import analog_key, plan_analogs, VERSION
from .voltage_sources import CONFIG, OUT, header


def read(path, digest, encoding="utf-8-sig", delimiter=";"):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Review the changed snapshot first: {path.name}")
    with path.open(encoding=encoding, newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def templates():
    folder = OUT.parent / "voltage-v3"
    original = read(Path(CONFIG["dictionaries"][3]),
                    "f4e7b5fb82a2071ed6116744aa81bb69a8100b2d737ddd326c1d551fe4cfc12d", delimiter=",")
    base = read(folder/"templates.csv", "417762e834a04512e063f56f2746f9608eecd0bab7cdf28ee647f440b12938ac")
    author = read(folder/"analog-v4.1-review.csv",
                  "f4a147c21eef28c7b5a48afe4266497a3667b0d21f0030801b685de604f29712", "cp1251")
    damaged = []
    for i, (a, b, c) in enumerate(zip(original, base, author, strict=True), 2):
        assert b["row"] == c["row"] == str(i) and a.items() <= b.items()
        comment = c["Комментарий"]
        if c["Key"] != b["Key"]:
            damaged.append(i)
            assert not comment
        assert c["universal_code"] == b["universal_code"]
        b["Комментарий"] = comment
        b["v3"] = b["next_code"]
        if comment:
            b["next_code"] = c["next_code"]
        if i in (1331, 1332):
            b["next_code"] = f"U | BusBar-{i-1330} | phase: AB"
        if i in (1386, 1387):
            b["next_code"] = comment
        b["decision"] = "ОК показанного варианта" if comment.strip().upper() == "ОК" else (
            "Уточнение автора" if comment else "Без ответа")
        b["basis"] = "Исходный словарь v4.1"
        if i in (97, 98, 99, 774):
            b["basis"] = "Имя важнее поля фазы. Проверить комплект U после словаря"
        elif i in (326, 327, 337, 338):
            b["basis"] = "По вводу и числу соседних U. Строка 327 указывает КЛ1 вместо ввода 2. AB и BC между вводами только в полной схеме"
        elif i in (710, 711):
            b["basis"] = "Проверить Bus-2 по соседям. Порядок токов не доказывает фазу"
        elif i in (712,713,714,715,1331,1332,1386,1387):
            b["basis"] = "Предложено автором для точного ключа. В рабочий словарь не внесено"
        elif i in (1056, 2233):
            b["basis"] = "Нет основы или фазы. Не назначать автоматически"
        elif b["v3"] != b["universal_code"]:
            b["basis"] = "Предложение v3, проверять в контексте"
    assert damaged == [*range(3133,3157), *range(3165,3171)]
    assert len(base) == len({r["Key"] for r in base}) == 3169
    assert sum(bool(r["Комментарий"]) for r in base) == 56
    return base


def scale(path, pos):
    fields = path.read_bytes().splitlines()[pos+1].decode("ascii").split(",")
    a, b = map(float, fields[5:7])
    assert b"ASCII" in path.read_bytes()
    with path.with_suffix(".dat").open("rb") as dat:
        samples = [float(line.split(b",")[pos+1])*a+b for line in dat]
    rms = (sum(x*x for x in samples)/len(samples))**0.5
    return f"RMS {rms:.1f} {fields[4]}, a={a}, b={b}, P/S {fields[10:13] or 'нет'}, n={len(samples)}"


def local_link(path, key, digest):
    """Use byte-identical private copies only for paths beyond legacy MAX_PATH."""
    target = Path(str(path).removeprefix("\\\\?\\"))
    if not target.is_file() or not target.with_suffix(".dat").is_file():
        directory = OUT / "pairs" / digest
        directory.mkdir(parents=True, exist_ok=True)
        target = (directory / f"{key}.cfg").resolve()
        for suffix in (".cfg", ".dat"):
            dest = target.with_suffix(suffix)
            data = path.with_suffix(suffix).read_bytes()
            if not dest.exists():
                with dest.open("xb") as out:
                    out.write(data)
            assert dest.read_bytes() == data
    uri = target.as_uri()
    linked = Path(unquote(urlparse(uri).path[1:]))
    assert linked.is_file() and linked.with_suffix(".dat").is_file()
    return uri


def examples(rows):
    codes = {r["Key"]:r["universal_code"] for r in rows}
    contexts = defaultdict(dict)
    branches = defaultdict(set)
    layouts = {}
    historic = json.loads(Path(CONFIG["tables"]["A"]).read_text("utf-8-sig"))
    with (OUT/"sources.jsonl").open(encoding="utf8") as f:
        for line in f:
            w, path, digest, key, source = json.loads(line)
            branches[key].add(digest)
            if not any(analog_key(*s[:2]) in codes for s in source):
                continue
            layout = str(source)
            if layout not in layouts:
                layouts[layout] = plan_analogs(source, codes)
            for r in layouts[layout]:
                if r.key not in codes:
                    continue
                context = (r.name, r.conflict, r.reason)
                choices = contexts[r.key]
                rank = (len(path) >= 264, key not in historic, w == 0, len(path))
                if context not in choices or rank < choices[context][0]:
                    choices[context] = (rank, w, path, digest, key, r.position)
    checked = {}
    for row in rows:
        evidence = []
        issues = set()
        for _, w, raw, digest, key, pos in contexts[row["Key"]].values():
            path = Path(raw)
            if raw not in checked:
                source = json.loads(header((w, path, digest, key)))[4]
                with path.with_suffix(".dat").open("rb") as dat:
                    assert file_digest(dat, "md5").hexdigest() == key
                checked[raw] = plan_analogs(source, codes), local_link(path, key, digest)
            plan, uri = checked[raw]
            item = plan[pos-1]
            assert item.key == row["Key"]
            if item.conflict:
                issues.add(item.conflict)
            if row["row"] in ("1244","1254"):
                row["basis"] = scale(path, pos) + ". Масштаб согласуется с линейным напряжением этой сети"
            neighbors = " · ".join(f"A{r.position} {r.source[0]} [{r.source[1]}] → {r.name}"
                                   for r in plan[max(0,pos-4):pos+3])
            evidence.append(dict(hash=key, version=f"П3 W{w}, {'A' if key in historic else 'MD5 DAT'}, ветвей {len(branches[key])}",
                                 position=str(pos), CFG=uri, sha256=digest, neighbors=neighbors,
                                 result=f"{item.name} [{item.phase}] · {item.reason} {item.conflict}"))
        row["contexts"] = str(len(evidence))
        row["conflict"] = ", ".join(sorted(issues))
        for field in ("hash","version","position","CFG","sha256","neighbors","result"):
            row[field] = "\n".join(e[field] for e in evidence)
        if not evidence:
            row["result"] = "Нет точного ключа среди доступных пар CFG/DAT П3 W0–4"
        row["rule"] = VERSION
    print("verified pairs", len(checked))


def save(rows):
    with (OUT/"templates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    with (OUT/"templates.csv").open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.DictReader(f, delimiter=";")) == rows
    print(Counter(min(2,int(r["contexts"])) for r in rows))
    print([(r["row"], r["basis"]) for r in rows if r["row"] in ("1244","1254")])
    print("no example with comment", [r["row"] for r in rows if r["Комментарий"] and not r["hash"]])
    with (OUT/"templates.html").open("w", encoding="utf8") as f:
        f.write("""<!doctype html><meta charset=utf-8><title>П7 · 08а</title>
<style>body{font:15px system-ui;color:#15334a}header,th{position:sticky;top:0;background:#e5f4f2;padding:8px}
header{left:0;width:95vw;z-index:2}th{top:42px}td{vertical-align:top;border-bottom:1px solid #ccd;padding:7px;min-width:105px;white-space:pre-wrap}
td:nth-child(2),td:nth-child(7){min-width:210px}td:nth-child(5){min-width:480px}tr:hover{background:#fff6df}
textarea{width:200px;height:80px}</style><header>08а · 3169 ключей
<select onchange="filterRows(this.value)"><option value="focus">Комментарии и конфликты</option><option value="author">Автор</option>
<option value="all">Все</option></select> <input placeholder="Ключ, хеш или номер" oninput="searchRows(this.value)">
<button onclick="saveNotes()">Скачать правки JSON</button> Правки сохраняются только при скачивании.</header><table><thead><tr>""")
        fields = ["row","Key","Комментарий","CFG","neighbors","result","basis","decision","conflict",
                  "next_code","universal_code","Value","flags","v3","sha256"]
        f.write("".join(f"<th>{k}</th>" for k in fields+["Новый комментарий"])+"</tr></thead><tbody>")
        for r in rows:
            mode = "author" if r["Комментарий"] else "focus" if r["conflict"] or "code_format" in r["flags"] else "all"
            f.write(f'<tr class="{mode}" {"hidden" if mode=="all" else ""}>')
            for k in fields:
                value = escape(r[k])
                if k == "CFG" and r["hash"]:
                    value = "<br>".join(f'<a href="{escape(u)}">{h} · A{p}</a> {escape(v)}'
                        for u,h,p,v in zip(*(r[k].splitlines() for k in ("CFG","hash","position","version"))))
                f.write(f"<td>{value}</td>")
            f.write("<td><textarea></textarea></td></tr>")
        f.write("""</tbody></table><script>
let mode='focus',term='';
function filterRows(m){mode=m;for(const r of document.querySelectorAll('tbody tr'))
r.hidden=(m!='all' && r.className!=m && !(m=='focus'&&r.className=='author')) ||
(term && !r.textContent.toLowerCase().includes(term))}
function searchRows(s){term=s.toLowerCase();filterRows(mode)}
function saveNotes(){const data=[];for(const t of document.querySelectorAll('textarea'))if(t.value){
let c=t.closest('tr').cells;data.push({row:c[0].textContent,Key:c[1].textContent,universal_code:c[10].textContent,comment:t.value})}
let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
a.download='notes-08a.json';a.click()}</script>""")


if __name__ == "__main__":
    rows = templates()
    examples(rows)
    save(rows)
