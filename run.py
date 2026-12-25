from __future__ import annotations  # отложенные аннотации типов

import argparse  # разбор аргументов командной строки
import json  # сериализация результата в JSON
import sys  # работа с потоками ввода/вывода (stderr)
from dataclasses import asdict  # превращает @dataclass в dict для JSON

from core import AnalysisError, analyze, level  # импортируем исключение, главную функцию и функцию уровня


def percent(value):  # форматирование процента; None → «—»
    return "—" if value is None else f"{value}%"  # например, 63 → "63%"


def main() -> int:  # точка входа CLI; возвращает код выхода (0 — успех, 1 — ошибка)
    parser = argparse.ArgumentParser(description="Подси — консольный ML-анализ ссылки или файла")  # парсер аргументов
    parser.add_argument("target", help="HTTP/HTTPS-ссылка или путь к HTML, TXT, PDF, DOCX-файлу")  # позиционный аргумент: ссылка или путь
    parser.add_argument("--json", action="store_true", help="Вывести результат в JSON")  # флаг --json
    args = parser.parse_args()  # парсим аргументы
    try:
        result = analyze(args.target)  # запускаем полный анализ
    except AnalysisError as exc:  # ожидаемая ошибка анализа
        if args.json:  # в JSON-режиме ошибка тоже в JSON
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        else:  # в консольном — в stderr
            print(f"Ошибка: {exc}", file=sys.stderr)
        return 1  # ненулевой код выхода

    if args.json:  # если запросили JSON
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))  # печатаем весь dataclass как JSON
        return 0  # успех

    print(f"Фишинг и мошенничество: \033[34m{percent(result.phishing)} ({result.phishing_level})\033[0m")  # синий цвет ANSI
    print(f"Риск интерактивных элементов: \033[34m{percent(result.element_risk)} ({level(result.element_risk)})\033[0m")  # уровень считаем на лету, если None → —
    print(f"Манипулятивная риторика: \033[34m{percent(result.rhetoric)} ({result.rhetoric_level})\033[0m")  # синий
    print(f"Качество анализа: {percent(result.quality)} ({result.quality_level})")  # без цвета
    print(f"Общий показатель: --> \033[32m{percent(result.overall)} ({result.overall_level})\033[0m <--")  # зелёный акцент
    print(f"Вердикт: {result.verdict}")  # текстовый вердикт

    if result.top_text_segments:  # есть подозрительные фрагменты
        title = "Почему (фрагменты с максимальным риском):"  # заголовок блока объяснимости
        print(title)
        for seg in result.top_text_segments[:3]:  # максимум 3 фрагмента
            clean = " ".join(seg.split())  # нормализуем пробелы
            if len(clean) > 160:  # ограничиваем длину в консоли
                clean = clean[:157].rstrip() + "..."  # обрезаем с многоточием
            print(f"  · {clean}")  # выводим пунктом
    else:
        print("Почему: —")  # фрагментов нет

    if result.screenshot_paths:
        print(f"Скриншоты ({len(result.screenshot_paths)}):")
        for shot in result.screenshot_paths:
            print(f"  · {shot}")
    else:
        print("Скриншоты: —")

    return 0  # успешное завершение


if __name__ == "__main__":  # если файл запущен как скрипт
    raise SystemExit(main())  # передаём код возврата main() в систему