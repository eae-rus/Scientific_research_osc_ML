# Проверка профиля comtrade-6

Для отдельного закрытого кандидата с ненулевым заполнением FLOAT32 укажите anonymous-padding в prepare_one и verify_one. Этот режим меняет DAT, очищая только неиспользуемые старшие биты последнего слова. Сравните source_dat_sha256 и dat_sha256. Число затронутых строк указано в numeric["cleared_rows"]. Обычный anonymous сохраняет DAT побайтно и отклоняет ненулевое заполнение. Обе проверки допускают точные обозначения % и ° без пересчёта значений.

По умолчанию CFG читается строго как UTF-8 с BOM или без него. Для подтверждённой Windows-1251 укажите encoding="cp1251" в prepare_one и verify_one. Автоматического перебора кодировок нет. Закрытые копии сохраняют исходные байты. В anonymous, legacy и delay-preview новый CFG записывается в UTF-8. Для float32-exact требуется UTF-8 и редакция 2013. Внутренние кодировки спутников не интерпретируются.

Пакет предназначен для закрытой работы с отдельными готовыми парами CFG/DAT. Для работы нужны Python 3.12 или 3.13 с NumPy 2.1.3 и Polars 1.36.1. Зависимости устанавливаются отдельно. Адаптер .NET и программы производителей для этого профиля не нужны. Перечень файлов и суммы SHA-256 приведены в package.json. Уведомление MIT сохранено в osc_tools/core/comtrade_custom.py.

Распакуйте в отдельный пустой каталог. В его корне выполните пример в Python. Каждый запуск использует временный каталог и не меняет образец.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from osc_tools.io import comtrade_pair as pair

assert Path(pair.__file__).resolve().is_relative_to(Path.cwd().resolve())
source = Path("sample/demo.cfg")
with TemporaryDirectory() as staging:
    result = pair.prepare_one(source, "closed", staging)
    check = pair.verify_one(source, result["output"], "closed")
    assert check["clock"]["samples"] == 2
    assert check["delay_ns"] == 1_000_000
    assert check["digital_count"] == check["analog_count"] == 1
    converted = pair.prepare_one(source, "float32-exact", staging)
    assert converted["source_dat_sha256"] == check["dat_sha256"] != converted["dat_sha256"]
    assert converted["numeric"]["edges"] == [1]
    print(check["dat_sha256"])
```

При ошибке остановитесь на примере, сохраните тип ошибки и версии зависимостей. Не присылайте закрытые данные или пути. Профиль не преобразует частоты, не переносит метки и не публикует записи.

Для закрытой копии пары используйте closed. Для закрытого комплекта используйте closed-full в обоих вызовах prepare_one и verify_one. Этот режим дополнительно сохраняет одноимённые HDR, INF и XML побайтно под именем record с соответствующим расширением. Неизвестное расширение при том же основании имени останавливает обработку. Ссылки внутри спутников не переписываются. Все отчёты и спутники остаются закрытыми.
