"""Диаграммы чувствительности по summary.csv для внутреннего анализа."""
import argparse
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from private_event_clusters import read


def chart(path, title, subtitle, labels, series, stacked, maximum=2000):
    image = Drawing(820, 380)
    def caption(x, y, value, size):
        image.add(String(x, y, value, fontName="UI", fontSize=size, fillColor=colors.HexColor("#182939")))
    caption(22, 350, title, 20)
    caption(22, 325, subtitle, 11)
    bars = VerticalBarChart()
    bars.x, bars.y, bars.width, bars.height = 55, 69, 748, 230
    bars.data = [s[2] for s in series]
    bars.categoryAxis.categoryNames = labels
    bars.categoryAxis.style = "stacked" if stacked else "parallel"
    bars.categoryAxis.labels.fontName = bars.valueAxis.labels.fontName = "UI"
    bars.categoryAxis.labels.fontSize = 10
    bars.valueAxis.valueMin = 0
    bars.valueAxis.valueMax = maximum
    bars.valueAxis.valueStep = maximum / 5
    bars.valueAxis.visibleGrid = True
    bars.valueAxis.gridStrokeColor = colors.HexColor("#d5dfe3")
    bars.bars.strokeColor = None
    for index, (_, color, _) in enumerate(series):
        bars.bars[index].fillColor = colors.HexColor(color)
    image.add(bars)
    legend = Legend()
    legend.x, legend.y, legend.dx, legend.dy = 55, 32, 12, 10
    legend.fontName, legend.fontSize, legend.columnMaximum = "UI", 10, 1
    legend.colorNamePairs = [(colors.HexColor(color), name) for name, color, _ in series]
    image.add(legend)
    with pdfium.PdfDocument(renderPDF.drawToString(image)) as document:
        document[0].render(scale=1.7).to_pil().convert("RGB").save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/segoeui.ttf"))
    args = parser.parse_args()
    pdfmetrics.registerFont(TTFont("UI", str(args.font)))
    rows = read(args.directory/"summary.csv")
    if "singletons" in rows[0]:
        labels = [f"{n} с" if n < 60 else f"{n//60} мин" for n in (int(r["window_s"]) for r in rows)]
        maximum = max(5000, ((max(int(r["clusters"]) for r in rows)+4999)//5000)*5000)
        chart(args.directory/"cluster_counts.png", "Все временные кластеры архива",
              "Высота столбца — число кластеров. На каждом уровне учтены одни и те же записи с меткой пуска.",
              labels, [("Две и более записи", "#265c8e", [int(r["multi_record_clusters"]) for r in rows]),
                       ("Одна запись", "#acbcca", [int(r["singletons"]) for r in rows])], True, maximum)
        return
    archive = [r for r in rows if r["scope"] == "archive"]
    local = [r for r in rows if r["scope"] == "object"]
    labels = [f"{n} с" if n < 60 else f"{n//60} мин" for n in (int(r["window_s"]) for r in archive)]
    def values(data, key):
        return [int(r[key]) for r in data]
    chart(args.directory/"cluster_counts.png", "Сколько многоприборных кластеров даёт окно",
          "Число кластеров с двумя и более группами устройств. По горизонтали — допустимый полный размах.",
          labels, [("Весь архив", "#265c8e", values(archive,"clusters")),
                   ("Внутри известного объекта", "#d28420", values(local,"clusters"))], False)
    chart(args.directory/"object_mix.png", "Что известно об объектах внутри временных кластеров",
          "Весь архив. Каждый кластер учтён один раз. Смешанная группа содержит минимум два известных объекта.",
          labels, [("Один объект у всех", "#147967", values(archive,"same_object_complete")),
                   ("Разные известные объекты", "#ab522c", values(archive,"multiple_known_objects")),
                   ("Объект установлен частично или неизвестен", "#acbcca", values(archive,"object_incomplete"))], True)


if __name__ == "__main__":
    main()
