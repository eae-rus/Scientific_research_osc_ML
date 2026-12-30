"""Continue V3 numbering without changing the signed 08b basis."""

from hashlib import md5
from pathlib import Path
from urllib.parse import unquote, urlparse

from .analog_decisions import render
from .analog_review import read, fields, evidence
from .digital_headers import ROOT
from .discrete_review import write


def main():
    old = read(ROOT / "name_review.csv")
    new = read(ROOT / "new_keys.csv")
    bits = read(ROOT / "discrete.csv")
    examples = []
    groups = [("check polarity", 6), ("IFB", 8), ("PDR", 6), ("U", 6)]
    totals = []
    for number, (tag, count) in enumerate(groups, 5):
        subset = [r for r in old + new if r["proposal"].split(" |")[0] == tag]
        assert len(subset) == count
        totals.append(
            f"{count} ключей · {sum(int(r['channels']) for r in subset)} позиций CFG"
        )
        if number == 8:
            for r in subset:
                if not r["Key"].startswith("UA"):
                    continue
                path = Path(unquote(urlparse(r["CFG"]).path[1:]))
                assert (
                    md5(path.with_suffix(".dat").read_bytes()).hexdigest() == r["hash"]
                )
                block = fields(path.read_bytes())
                i = int(r["position"])
                examples.append(
                    dict(
                        r,
                        row=number,
                        kind="A",
                        positions=str(i),
                        details="\n".join(
                            evidence(block, j) for j in range(i - 3, i + 3)
                        ),
                    )
                )
            continue
        keys = {r["Key"] for r in subset}
        if number == 5:
            keys.update(["D01. РПВ ВВ1", "D02. РПО ВВ1"])
        selected = [r for r in bits if r["name"] in keys]
        ranked = sorted(
            selected, key=lambda r: (r["constant"] == "True", r["position"])
        )
        used = set()
        for sample in ranked:
            h = sample["sha256"]
            if h in used:
                continue
            used.add(h)
            matches = [r for r in selected if r["sha256"] == h]
            details = []
            for r in matches:
                details.append(
                    f"D{r['position']} «{r['name']}» → {r['code'] or 'нет кода'}\n"
                    f"y={r['y']}, начало {r['first']}, конец {r['last']}, единиц {r['ones']}/{r['count']}\n"
                    f"0→1 {r['rising'][:160]}, 1→0 {r['falling'][:160]}"
                )
            examples.append(
                dict(
                    sample,
                    row=number,
                    kind="D",
                    positions=sample["position"],
                    details="\n".join(details),
                )
            )
            if len(used) == 3:
                break
    questions = [
        (
            "D01–D06",
            (5,),
            "РПВ и РПО выключателей Q1–Q3",
            totals[0],
            "В v4 РПВ Q1–Q3 означает open, РПО — close. У аналогичных ВВ1–ВВ3 наоборот. В двух примерах Q1 видны оба направления переходов. Это не устанавливает полярность контакта.",
            "Сохранить исходные РПВ и РПО для Q1–Q3 без назначения open/close до подтверждения схемы.",
            "Применять для Q1–Q3 РПВ → close и РПО → open, как у ВВ. Биты не инвертировать.",
        ),
        (
            "O4, O7, O8, O13–O16",
            (6,),
            "Команды выключателей 1ВВ и 2ВВ",
            totals[1],
            "Восемь новых подписей с номером выхода O. Один и тот же O13 встречается с разными командами. Назначение определяет полная подпись.",
            "Для точных ключей присвоить IFB нужного ввода, command open для отключения, command close для включения. Не считать их положением выключателя.",
            "Оставить команды под исходными именами.",
        ),
        (
            "В1 и В2",
            (7,),
            "Фазные срабатывания РНМ",
            totals[2],
            "У шести новых ключей « РНМ В1 Сраб. A» и аналогичных есть начальный пробел. В словаре варианты без этого пробела уже имеют код PDR.",
            "Добавить шесть точных соответствий PDR для указанного ввода и фазы. Не затрагивать ненаправленные срабатывания.",
            "Сохранить исходные подписи без назначения PDR.",
        ),
        (
            "КЛ3 и КЛ4",
            (8,),
            "Новые тройки UA, UB, UC",
            totals[3],
            "Для каждого ключа 3КЛ есть 422 заголовка, для 4КЛ — 271. Номера прямо указаны в источнике, в отличие от исторических свободных секций.",
            "Только для соседней тройки с совпадающими фазами, единицами напряжения и свободными именами назначить CableLine-3 или CableLine-4 по подписи.",
            "Не назначать новые коды КЛ3 и КЛ4 до проверки секций объекта.",
        ),
    ]
    render(
        examples,
        questions,
        ROOT,
        write,
        5,
        "08c",
        "08в",
        "Выключатели, РНМ и новые ключи",
    )


if __name__ == "__main__":
    main()
