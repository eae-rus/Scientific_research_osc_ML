"""08б. Group existing analog keys without assigning current phases by order."""
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from osc_tools.data_management.analog_plan import analog_key, plan_analogs
from .voltage_table import OUT, templates, local_link

DEST = OUT.parent / "analog-08b"


def read(path, delimiter=";"):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write(name, rows):
    with (DEST/name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def fields(data):
    try:
        lines = data.decode("utf-8-sig").splitlines()
    except UnicodeError:
        lines = data.decode("cp1251").splitlines()
    n = int(lines[1].split(",")[1].strip()[:-1])
    block = [line.split(",") for line in lines[2:2+n]]
    assert len(block) == n
    return block


def evidence(block, pos):
    row = block[pos-1]
    return f"A{pos} №{row[0]} {row[1].strip()} [{row[2].strip()}] цепь «{row[3].strip()}» {row[4].strip()} " + (
        f"a={row[5]} b={row[6]} " + "/".join(row[10:13]) if len(row)>6 else "без шкалы")


def audit(base):
    codes = {r["Key"]:r["universal_code"] for r in base}
    ids = {r["Key"]:int(r["row"]) for r in base}
    cache, examples = {}, {}
    counts = defaultdict(set)
    groups = defaultdict(set)
    current = Counter()
    with (OUT/"sources.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            wave, path, digest, key, src = json.loads(line)
            layout = str(src)
            if layout not in cache:
                plan = plan_analogs(src, codes)
                entries = []
                for r in plan:
                    if r.key not in ids:
                        continue
                    idx = ids[r.key]
                    entries.append((idx, r.position, r.conflict, r.name))
                cache[layout] = entries
            entries = cache[layout]
            for idx, pos, issue, name in entries:
                counts[idx].add((key,pos))
                if issue:
                    groups[idx, issue, name].add((key,pos))
            for idx in (710,711,2233,2360,36,50):
                positions = tuple(pos for i,pos,_,_ in entries if i == idx)
                if not positions or (idx == 36 and len(positions)<2):
                    continue
                if idx==50 and not any(i==idx and issue=="phase_order" for i,_,issue,_ in entries):
                    continue
                if idx == 50:
                    assert len(src)==16 and [src[j-1][0].strip() for j in (4,8,16)]==["UaСШ","UbСШ","UcСШ"]
                    assert [src[j][0].strip() for j in range(3)]==["Ua1","Ub1","Uc1"]
                if idx in (710,711):
                    assert len(positions) in (2,3)
                    assert not any(i in (69,70,74,75) for i,_,_,_ in entries)
                if idx == 2233:
                    assert positions==(4,) and src[3][2:]==["4","A"]
                fingerprint = (idx,len(positions))
                if idx==36:
                    examples.setdefault(("scale",key,digest),(path,key,digest,positions))
                groups[idx,"sample",str(len(positions))].add((key,positions))
                if fingerprint not in examples or len(path)<len(examples[fingerprint][0]):
                    examples[fingerprint] = (path, key, digest, positions)
    audit_rows = []
    for r in base:
        i = int(r["row"])
        visited = counts[i]
        if not (r["Комментарий"] or r["flags"] or r["conflict"] or i in (820,2360)):
            continue
        verdict = r["basis"]
        if i in (50,51,52):
            verdict = "В3-4. Разнесённые позиции 4, 8, 16. Сохранить явные фазы, проверить место"
        elif i in (710,711):
            verdict = "В3-1. От двух до трёх входов с пустой фазой. B не подтверждена"
        elif i == 820:
            verdict = "Готовый Bus-2 сохранить. Повторная подстановка Bus-12 запрещена"
        elif i == 2233:
            verdict = "В3-2. У двух DAT вход A4 iN с единицами A и отдельной цепью 4"
        elif i == 2360:
            verdict = "В3-3. IN Sensible и IN имеют разные позиции при одинаковых коэффициентах"
        elif i in (1691,1692,1694,1695):
            verdict = "П6. Противоречие B/C, точный источник не найден. Не менять по порядку"
        elif not visited:
            verdict = "П6. Нет точного примера в индексе. " + verdict
        elif r["Комментарий"].strip().upper()=="ОК":
            verdict = "Сохранить показанный вариант v3. Не объединять повторные позиции"
        elif r["conflict"] and not r["Комментарий"]:
            verdict = "Сохранить позиции. Сверить цепь и шкалу до привязки"
        audit_rows.append(dict(row=i, Key=r["Key"], old=r["universal_code"], proposal=r["next_code"],
                               records=len({x[0] for x in visited}), channels=len(visited),
                               flags=r["flags"], conflict=r["conflict"], comment=r["Комментарий"],
                               decision=verdict, hash=r["hash"], position=r["position"], CFG=r["CFG"],
                               neighbors=r["neighbors"], result=r["result"]))
    write("name_review.csv",audit_rows)
    conflicts=[]
    for (idx,issue,name), seen in sorted(groups.items()):
        if issue=="sample":
            continue
        current[issue]+=len(seen)
        conflicts.append(dict(row=idx,issue=issue,final=name,records=len({x[0] for x in seen}),channels=len(seen)))
    write("conflicts.csv",conflicts)
    print("review",len(audit_rows),"comments",sum(bool(r["comment"]) for r in audit_rows),current)
    print("samples",[(k,len(v)) for k,v in groups.items() if k[1]=="sample"])
    scales=[]
    for k in list(examples):
        if k[0]!="scale":
            continue
        raw,key,digest,_=examples.pop(k)
        data=Path(raw).read_bytes()
        assert sha256(data).hexdigest()==digest
        block=fields(data)
        for pos,r in enumerate(block,1):
            scales.append(dict(stage="П8",hash=key,sha256=digest,position=pos,fields=evidence(block,pos)))
    write("paired-scales.csv",scales)
    print("scale branches",len({r["sha256"] for r in scales}),len(scales))
    return examples, groups


def selected(examples, groups, templates_by_id):
    from hashlib import file_digest
    evidence_rows=[]
    for (idx,n),(raw,key,digest,positions) in sorted(examples.items()):
        path = Path(raw)
        data = path.read_bytes()
        assert sha256(data).hexdigest()==digest
        with path.with_suffix(".dat").open("rb") as stream:
            assert file_digest(stream,"md5").hexdigest()==key
        block=fields(data)
        for pos in positions:
            assert analog_key(*block[pos-1][1:3])==templates_by_id[idx]["Key"]
        uri=local_link(path,key,digest)
        seen=groups[idx,"sample",str(n)]
        scope=range(1,len(block)+1) if idx in (36,710,711,50) else range(1,min(9,len(block))+1)
        evidence_rows.append(dict(row=idx,positions=" ".join(map(str,positions)),records=len({k for k,_ in seen}),
                                  channels=len(seen)*n,hash=key,sha256=digest,CFG=uri,
                                  details="\n".join(evidence(block,i) for i in scope)))
    write("examples.csv",evidence_rows)
    return evidence_rows


def deferred():
    rows=[]
    for item in read(OUT.parent/"voltage-v3/pending.csv"):
        path=Path(item["CFG"])
        assert path.stem==item["key"] and path.with_suffix(".dat").is_file()
        block=fields(path.read_bytes())
        why=item["status"]
        if why=="duplicate_CA":
            positions=[i for i,r in enumerate(block,1) if r[1].strip().endswith("phase: CA")]
            assert len(positions)==4
            scope="П6/П8"
        elif why.startswith("missing_source"):
            positions=[]
            scope="П6"
        else:
            positions=[i for i,r in enumerate(block,1) if r[1].strip().startswith("U |")]
            scope="S170 оставить" if why=="S170" else "П6"
        rows.append(dict(stage=scope,hash=item["key"],reason=why,CFG=path.as_uri(),
                         source_pos=why.split("_")[-1] if why.startswith("missing_source") else "",
                         details="\n".join(evidence(block,i) for i in positions)))
    for item in read(OUT.parent/"author08.csv",","):
        if item["group"]=="Масштаб":
            pos=int(item["position_A"])
            paths=[Path(item[k]) for k in ("work27","release13")]
            rows.append(dict(stage="П8",hash=item["key"],reason=item["ID"],CFG="\n".join(
                Path(str(p).removeprefix("\\\\?\\")).as_uri() for p in paths),source_pos=str(pos),
                details="\n".join(evidence(fields(p.read_bytes()),pos) for p in paths)))
    extra=next(r for r in read(OUT.parent/"voltage-v1/changes.csv") if r["V"]=="V0539")
    rows.append(dict(stage="П6",hash=extra["key"],reason="V0539",CFG=Path(extra["CFG"]).as_uri(),
                     source_pos="5",details="Пропуск в копии. Не восстанавливать по порядку"))
    write("followup.csv",rows)
    print("deferred",Counter(r["stage"] for r in rows))


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    base=read(OUT/"templates.csv")
    templates_by_id={int(r["row"]):r for r in base}
    for r,ref in zip(base,templates(),strict=True):
        assert all(r[k]==ref[k] for k in ref if k!="basis")
    examples,groups=audit(base)
    samples=selected(examples,groups,templates_by_id)
    deferred()

