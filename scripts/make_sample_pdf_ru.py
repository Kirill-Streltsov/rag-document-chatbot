"""Generate the Russian sample PDF used to test retrieval on non-English text.

A fictional company's review of its ML projects ("Вектор Аналитика"), padded
with generic notes so there are enough chunks for retrieval to get wrong.
reportlab's built-in fonts have no Cyrillic, so pass a TTF font that has it:

    python scripts/make_sample_pdf_ru.py /path/to/DejaVuSans.ttf
    python scripts/make_sample_pdf_ru.py /System/Library/Fonts/Supplemental/Arial.ttf  # macOS
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parents[1] / "sample_docs" / "ml_projects_review_ru.pdf"

SECTIONS = [
    (
        "Обзор ML-проектов «Вектор Аналитика» за 2024 год",
        "ООО «Вектор Аналитика» - вымышленная компания, созданная только для "
        "демонстрации этого приложения. В 2024 году команда завершила три "
        "ML-проекта: прогноз оттока клиентов, прогнозирование продаж и чат-бот "
        "для вопросов по внутренним документам. Все цифры выдуманы.",
    ),
    (
        "Проект 1. Прогноз оттока клиентов",
        "Данные: история 7 000 клиентов и 21 признак. Целевая переменная "
        "показывает, ушёл ли клиент в течение месяца. Лучшей моделью оказался "
        "градиентный бустинг LightGBM с ROC-AUC 0,84 на отложенной выборке. "
        "Самые важные признаки: тип контракта, срок обслуживания и ежемесячный "
        "платёж.",
    ),
    (
        "Проект 2. Прогнозирование продаж",
        "Данные: четыре года заказов розничной сети, агрегированные по неделям "
        "и категориям. Сравнивались сезонная наивная модель, Prophet и SARIMA; "
        "лучший результат дал Prophet с MAPE 11 процентов на последних 12 неделях. "
        "Руководитель проекта - Ольга Смирнова.",
    ),
    (
        "Проект 3. Чат-бот по документам",
        "Сотрудник загружает PDF, текст режется на фрагменты по 1000 символов с "
        "перекрытием 150, фрагменты превращаются в эмбеддинги и сохраняются в "
        "индексе FAISS. На каждый вопрос находятся четыре ближайших фрагмента, и "
        "языковая модель отвечает только по ним. Если ответа в документе нет, "
        "бот честно об этом говорит.",
    ),
    (
        "Внедрение",
        "Еженедельный батч-скоринг клиентов, порог по стоимости ошибок, "
        "мониторинг дрейфа признаков и качества, A/B-тест кампании удержания.",
    ),
    (
        "Калибровка вероятностей",
        "Бустинг часто выдаёт плохо откалиброванные вероятности. Для калибровки "
        "используют изотоническую регрессию или метод Платта на отдельной "
        "выборке и проверяют результат по метрике Брайера.",
    ),
    (
        "Разбиение текста на фрагменты",
        "Текст режут по самым естественным границам из возможных, чтобы не "
        "разрывать предложения: сначала абзацы, потом строки, потом предложения "
        "и только в конце отдельные слова.",
    ),
    (
        "Метрики качества прогноза",
        "Для временных рядов смотрят MAE, RMSE и MAPE. MAPE удобно объяснять "
        "бизнесу, но она плохо работает при продажах, близких к нулю. Валидацию "
        "делают по времени, скользящим окном, а не случайным разбиением.",
    ),
    (
        "Дисбаланс классов",
        "Ушедших клиентов около 27 процентов. Вместо оверсэмплинга подбирают "
        "порог классификации по стоимости ошибок и смотрят PR-AUC вместе с ROC-AUC.",
    ),
    (
        "Бюджет",
        "Общий бюджет трёх проектов составил 3,2 миллиона рублей, из них около "
        "половины ушло на разметку данных и инфраструктуру.",
    ),
]

FILLER = (
    "Дополнительные заметки: важно аккуратно описывать допущения, ограничения "
    "данных и то, как результат будет использоваться в работе команды. "
) * 6


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pdfmetrics.registerFont(TTFont("Cyrillic", sys.argv[1]))
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "Cyrillic"

    flow = []
    for heading, body in SECTIONS:
        flow += [
            Paragraph(heading, styles["Heading2"]),
            Paragraph(body, styles["BodyText"]),
            Spacer(1, 12),
            Paragraph(FILLER, styles["BodyText"]),
            PageBreak(),
        ]
    SimpleDocTemplate(str(OUT), pagesize=A4, title="Обзор ML-проектов").build(flow)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
