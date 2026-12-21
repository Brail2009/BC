from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from core import AnalysisError, analyze, level


def percent(value):
    return "—" if value is None else f"{value}%"


def main() -> int:
    parser = argparse.ArgumentParser(description="Подси — консольный ML-анализ ссылки или файла")
    parser.add_argument("target", help="HTTP/HTTPS-ссылка или путь к HTML, TXT, PDF, DOCX-файлу")
    parser.add_argument("--json", action="store_true", help="Вывести результат в JSON")
    args = parser.parse_args()
    try:
        result = analyze(args.target)
    except AnalysisError as exc:
        if args.json:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0

    print(f"Фишинг и мошенничество: {percent(result.phishing)} ({result.phishing_level})")
    print(f"Риск интерактивных элементов: {percent(result.element_risk)} ({level(result.element_risk)})")
    print(f"Манипулятивная риторика: {percent(result.rhetoric)} ({result.rhetoric_level})")
    print(f"Качество анализа: {percent(result.quality)} ({result.quality_level})")
    print(f"Общий показатель: {percent(result.overall)} ({result.overall_level})")
    print(f"Вердикт: {result.verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())