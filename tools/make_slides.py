"""
Генерация презентации (10 слайдов, формат 16:9, светлый фон, цвета брендбука ВШЭ).

    python tools/make_slides.py --out docs/Презентация.pdf

Слайды: проблема и цель · данные · методология и антиутечки · baseline · CNN ·
главный результат (протоколы) · перенос на камеру · Grad-CAM и прототип ·
ограничения · выводы и рекомендации.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

BLUE = colors.HexColor("#0F2D69")
RED = colors.HexColor("#D2270B")
YELLOW = colors.HexColor("#FEEDBA")
GREY = colors.HexColor("#5A5A5A")
LIGHT = colors.HexColor("#F2F4F8")

F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("TNR", F + "Times New Roman.ttf"))
pdfmetrics.registerFont(TTFont("TNR-B", F + "Times New Roman Bold.ttf"))
pdfmetrics.registerFont(TTFont("TNR-I", F + "Times New Roman Italic.ttf"))

PW, PH = 297 * mm, 167 * mm   # формат слайда 16:9 (297×167 мм)
M = 18 * mm
TITLE = ParagraphStyle("t", fontName="TNR-B", fontSize=22, leading=26, textColor=BLUE,
                       spaceAfter=8)
SUB = ParagraphStyle("s", fontName="TNR", fontSize=13, leading=16, textColor=GREY)
BODY = ParagraphStyle("b", fontName="TNR", fontSize=13, leading=17, textColor=colors.black)
BUL = ParagraphStyle("bu", fontName="TNR", fontSize=13, leading=17, leftIndent=14,
                      bulletIndent=2, spaceAfter=5)
SMALL = ParagraphStyle("sm", fontName="TNR", fontSize=10, leading=13, textColor=GREY)
CELL = ParagraphStyle("c", fontName="TNR", fontSize=11, leading=14)
CELLB = ParagraphStyle("cb", fontName="TNR-B", fontSize=11, leading=14)


def slide_header(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(BLUE)
    canvas.rect(0, PH - 6 * mm, PW, 6 * mm, stroke=0, fill=1)
    canvas.setFillColor(RED)
    canvas.rect(0, PH - 8 * mm, 60 * mm, 2 * mm, stroke=0, fill=1)
    canvas.setFont("TNR", 9)
    canvas.setFillColor(GREY)
    canvas.drawString(M, 9 * mm, "Выявление поддельных фотографий документов · НИУ ВШЭ")
    canvas.drawRightString(PW - M, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def bullets(items):
    return [Paragraph(f"• {t}", BUL) for t in items]


def table(rows, widths=None, header=True):
    data = [[Paragraph(c, CELLB if (header and i == 0) else CELL) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8CEDA"))]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    t.setStyle(TableStyle(style))
    return t


def build(out: Path, figures: Path) -> None:
    doc = SimpleDocTemplate(str(out), pagesize=landscape((297 * mm, 167 * mm)),
                            leftMargin=M, rightMargin=M, topMargin=14 * mm,
                            bottomMargin=14 * mm, title="Презентация проекта")
    s = []
    CW = PW - 2 * M

    # --- слайд 1: титул ---
    s.append(Spacer(1, 18 * mm))
    s.append(Paragraph("Применение методов машинного обучения<br/>для выявления поддельных фотографий документов", TITLE))
    s.append(Spacer(1, 6 * mm))
    s.append(Paragraph("Майнор «Компьютерная криминалистика и финансовая безопасность» · НИУ ВШЭ · 2026", SUB))
    s.append(Spacer(1, 14 * mm))
    s.append(table([["Авторы", "______________________ и ______________________"],
                    ["Научный руководитель", "______________________"],
                    ["Датасет", "SIDTD (CVC UAB), лицензия CC BY-SA — открытые данные"],
                    ["Код", "GitHub: vic-tori-pol/doc-forgery-detection"]],
                   widths=[55 * mm, 150 * mm], header=False))
    s.append(Spacer(1, 8 * mm))
    s.append(Paragraph("Главный вопрос: можно ли доверять числу «точность 0,99», сообщаемому для этой задачи?", SMALL))

    s.append(PageBreak())
    # --- слайд 2: проблема и цель ---
    s.append(Paragraph("Проблема и цель", TITLE))
    s += bullets([
        "Эксперт получает фотографию документа и решает, подделка это или нет. ML-модели "
        "уже используются как «второе мнение» в банках и страховых компаниях.",
        "<b>Проблема 1.</b> Качество обычно измеряют на случайном разбиении — тогда в обучении "
        "и тесте встречаются одни и те же документы.",
        "<b>Проблема 2.</b> Классы могут разделяться артефактами хранения (качество JPEG, формат, "
        "кадрирование), а не следами подделки.",
        "<b>Проблема 3.</b> Accuracy не отвечает на вопрос эксперта: сколько подделок я пропущу "
        "при 1 % ложных срабатываний?",
    ])
    s.append(Spacer(1, 4 * mm))
    s.append(Paragraph("<b>Цель:</b> измерить, как протокол разбиения и устранение артефактов "
                        "меняют качество моделей обнаружения поддельных документов, и дать "
                        "практические рекомендации.", BODY))

    s.append(PageBreak())
    # --- слайд 3: данные ---
    s.append(Paragraph("Данные: SIDTD (открытые, CC BY-SA)", TITLE))
    s += bullets([
        "Синтетические документы 10 стран: <b>1 000 подлинных</b> и <b>1 222 поддельных</b> шаблонов; "
        "75 623 кадра видео с камеры (в работе — 1 308 кадров из 436 видео).",
        "Типы подделок: <b>Crop&amp;Replace</b> (вклейка фрагмента, 145 шт.) и "
        "<b>Inpaint&amp;Rewrite</b> (перерисовка поля, 1 077 шт.).",
        "Лицензия CC BY-SA 2.5 / 4.0 — персональных данных реальных людей нет.",
    ])
    s.append(Spacer(1, 3 * mm))
    s.append(table([["Признак", "Подлинные", "Подделки"],
                     ["Шаблон: качество JPEG", "≈ 92", "≈ 85"],
                     ["Шаблон: размер файла", "≈ 476 КБ", "≈ 202 КБ"],
                     ["Кадр камеры: формат", "JPEG-кадр видео", "PNG без потерь"],
                     ["Кадр камеры: разрешение", "2160×3840", "1080×1920"],
                     ["Кадр камеры: кадрирование", "сцена целиком", "область документа"]],
                    widths=[70 * mm, 60 * mm, 70 * mm]))
    s.append(Spacer(1, 2 * mm))
    s.append(Paragraph("Вывод: классы различаются не только содержанием — это нужно "
                        "нейтрализовать, иначе мы измеряем артефакт, а не подделку.", SMALL))

    s.append(PageBreak())
    # --- слайд 4: методология ---
    s.append(Paragraph("Методология: три протокола разбиения и антиутечки", TITLE))
    s.append(table([["Протокол", "Что проверяет"],
                    ["P1 — случайное", "наивная оценка, как обычно и делают"],
                    ["P2 — по документу", "подделка и все её исходники в одной части (87 % объектов связаны)"],
                    ["P3 — по странам (LOCO)", "перенос на незнакомый тип документа и другой принтер"],
                    ["P4 / P5 — шаблон → камера", "перенос домена и восстановление после дообучения на 20 % кадров"]],
                   widths=[60 * mm, 180 * mm]))
    s.append(Spacer(1, 4 * mm))
    s += bullets([
        "Метрики: ROC-AUC, PR-AUC, F1, EER и <b>FNR при FPR = 1 %</b> — сколько подделок "
        "пропускаем при «экспертизе в 1 % случаев».",
        "Порог подбирается только на валидации; тест используется однократно.",
        "<b>Контроль утечек:</b> в официальном разбиении датасета 94,3 % тестовых подделок имеют "
        "свой исходный документ в обучении; в наших протоколах — 0 %.",
    ])

    s.append(PageBreak())
    # --- слайд 5: baseline ---
    s.append(Paragraph("E2. Классический baseline: откуда берётся «идеальное» качество", TITLE))
    s.append(table([["Данные", "Протокол", "ROC-AUC", "F1", "FNR @ FPR=1 %"],
                    ["Сырые шаблоны", "P1 / P2 / P3", "1,0000", "1,000", "0 %"],
                    ["Контролируемые", "P1 случайное", "0,9999", "0,995", "0 %"],
                    ["Контролируемые", "P2 по документу", "0,9977", "0,953", "7,7 %"],
                    ["Контролируемые", "P3 по странам", "0,8068", "0,707", "64,6 %"],
                    ["Кадры камеры", "P2 по документу", "0,9848", "0,282", "54,5 %"]],
                   widths=[45 * mm, 50 * mm, 30 * mm, 25 * mm, 45 * mm]))
    s.append(Spacer(1, 3 * mm))
    s += bullets([
        "На сырых данных AUC = 1,0000 при <b>любом</b> протоколе; важность единственного признака "
        "<b>jpeg_qtable = 0,515</b>, остальные — около нуля: модель классифицирует способ хранения файла.",
        "После нормализации хранения и кадрирования качество падает с 0,9999 до 0,8068 при переносе "
        "на незнакомые страны.",
    ])

    s.append(PageBreak())
    # --- слайд 6: главный результат ---
    s.append(Paragraph("Главный результат: разрыв между протоколами", TITLE))
    if (figures / "fig_protocol_gap.png").exists():
        s.append(Image(str(figures / "fig_protocol_gap.png"), width=150 * mm, height=57 * mm))
        s.append(Spacer(1, 2 * mm))
    s += bullets([
        "Переход от случайного разбиения к честному меняет качество в разы, а рабочую точку — "
        "катастрофически: <b>пропускается до 64,6 % подделок</b>.<br/>"
        "Нейросеть с AUC 0,891 пропускает 60,3 % подделок — высокий AUC не заменяет операционную метрику.",
    ])

    s.append(PageBreak())
    # --- слайд 7: CNN и перенос ---
    s.append(Paragraph("E3, E6. Нейросеть и перенос «шаблон → камера»", TITLE))
    s.append(table([["Условия", "ROC-AUC", "F1", "FNR @ FPR=1 %"],
                    ["ResNet18, шаблоны, P2 по документу", "0,982", "0,917", "19,8 %"],
                    ["Шаблоны → кадры камеры, без дообучения", "0,431", "0,564", "98,9 %"],
                    ["После дообучения на 20 % кадров", "0,969", "0,572", "29,7 %"]],
                   widths=[95 * mm, 30 * mm, 25 * mm, 45 * mm]))
    s.append(Spacer(1, 2 * mm))
    if (figures / "fig_robustness.png").exists():
        s.append(Image(str(figures / "fig_robustness.png"), width=150 * mm, height=39 * mm))
        s.append(Spacer(1, 1 * mm))
    s += bullets([
        "Сеть, обученная на «идеальных» сканах, <b>не переносится</b> на фотографию с телефона: "
        "0,982 → 0,431; дообучение на 20 % кадров восстанавливает до 0,969.",
        "<b>Устойчивость:</b> baseline на признаках сжатия рушится с 0,998 до 0,56 при любом "
        "искажении, CNN деградирует плавно (0,976 → 0,641 при JPEG 30).",
    ])

    s.append(PageBreak())
    # --- слайд 8: Grad-CAM и прототип ---
    s.append(Paragraph("E7, E8. Объяснимость и прототип инструмента", TITLE))
    if (figures / "fig_gradcam.png").exists():
        s.append(Image(str(figures / "fig_gradcam.png"), width=125 * mm, height=61 * mm))
    s.append(Spacer(1, 2 * mm))
    s += bullets([
        "Grad-CAM: модель смотрит преимущественно <b>на фотографию документа</b> — самый часто "
        "подменяемый элемент.",
        "Прототип: <b>python src/predict.py --image файл --weights чекпоинт</b> → вердикт, "
        "вероятность и тепловая карта.",
    ])

    s.append(PageBreak())
    # --- слайд 9: ограничения ---
    s.append(Paragraph("Ограничения и практическая значимость", TITLE))
    s += bullets([
        "Данные синтетические; выводы не переносятся автоматически на реальные подделки.",
        "Только два типа подделок (вклейка и перерисовка поля) — ретушь и подмена фото не покрыты.",
        "Кадры камеры в датасете приходят обрезанными по документу: кадрирование мы выровняли, "
        "но освещение и ракурс различаются систематически.",
        "Практический вывод: модель пригодна как <b>фильтр первого этапа</b>; при 1 % ложных "
        "срабатываний она пропускает 8–65 % подделок, поэтому «зелёный» результат требует "
        "подтверждения экспертом.",
    ])

    s.append(PageBreak())
    # --- слайд 10: выводы ---
    s.append(Paragraph("Выводы и рекомендации", TITLE))
    s += bullets([
        "<b>Оценка на случайном разбиении завышена.</b> На SIDTD качество 1,0000 обеспечивается "
        "качеством JPEG, а не следами подделки.",
        "<b>Обязательны честные протоколы:</b> группировка по «семейству» подделки, проверка на "
        "незнакомой стране и на кадре камеры.",
        "<b>Смотрите на операционную метрику</b> (FNR при FPR = 1 %), а не на accuracy.",
        "<b>Рекомендация для заказчика:</b> внедрять модель как триаж с автоматической эскалацией "
        "на эксперта при оценке вероятности выше порога; порог подбирать на своих данных.",
        "<b>Что дальше:</b> устойчивость к сжатию и размытию, обучение EfficientNet, переход "
        "на второй открытый датасет, калибровка вероятностей.",
    ])

    doc.build(s, onFirstPage=slide_header, onLaterPages=slide_header)
    print(f"[ok] презентация -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/Презентация.pdf")
    ap.add_argument("--figures", default="results/figures")
    args = ap.parse_args()
    build(Path(args.out), Path(args.figures))
