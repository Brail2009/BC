# Подси — подсистема ML-анализа фишинга и манипулятивной риторики

Подсистема для системы фильтрации почты. Принимает ссылку (`http/https`) или локальный файл (`HTML / TXT / PDF / DOCX`), безопасно открывает страницу в headless-браузере, извлекает видимый текст, интерактивные элементы и 16 структурных признаков DOM, при необходимости переводит текст на английский и параллельно прогоняет две ML-модели. Возвращает структурированный вердикт (в консоль или JSON) с показателями фишинга, риторики, качества, общего риска и отдельным вкладом интерактивных элементов.

## Содержание

- [Быстрый старт](#быстрый-старт)
- [Требования](#требования)
- [Установка](#установка)
- [Модели](#модели)
- [Использование](#использование)
- [Демо на локальном тестовом сервере](#демо-на-локальном-тестовом-сервере)
- [Как это работает](#как-это-работает)
- [Структура проекта](#структура-проекта)
- [Устранение проблем](#устранение-проблем)
- [Ограничения](#ограничения)

## Быстрый старт

```bash
# 1. Перейти в папку проекта
cd /path/to/PROJECT

# 2. Создать и активировать виртуальное окружение (Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate

# 3. Установить зависимости
pip install -r requirements.txt

# 4. (если у вас нет локального Chrome — см. раздел «Установка»)
#    Playwright по умолчанию ищет Google Chrome / Chromium / Edge в стандартных путях
#    и не требует `playwright install chromium`.

# 5. Убедиться, что модели на месте
ls models/
#   model.joblib          — текстовая модель (обязательно)
#   element_model.joblib  — модель элементов (опционально)

# 6. Запустить анализ
python run.py https://example.com
```

Ожидаемый вывод для легитимного сайта — низкие или средние значения, вердикт «Опасных сценариев не обнаружено» или «Нужна дополнительная проверка содержимого». Для заведомо фишинговой страницы — высокие значения, вердикт «Высокий риск мошенничества или манипуляции».

## Требования

- **Python 3.10+** (проверено на 3.14)
- **macOS** (Windows/Linux тоже работают, но пути к браузерам в `_find_chrome_executable()` рассчитаны на macOS; при необходимости добавьте свои пути в `core.py`)
- **Локальный Google Chrome / Chromium / Microsoft Edge** — чтобы не скачивать браузеры Playwright (в РФ `cdn.playwright.dev` часто недоступен)
- **Модели** `models/model.joblib` и (опционально) `models/element_model.joblib`

## Установка

### 1. Виртуальное окружение и зависимости

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Если PyPI недоступен (типично для РФ), используйте зеркало:

```bash
pip install -r requirements.txt \
  --index-url https://pypi-mirror.gitverse.ru/simple \
  --timeout 120 \
  --retries 10
```

### 2. Playwright и браузер

Playwright нужен как библиотека — она уже установилась через `pip install -r requirements.txt`. Браузеры Playwright **скачивать не обязательно**: `core.py` автоматически ищет локальный Chrome / Chromium / Edge и запускает его через `executable_path`.

Стандартные пути, которые проверяются:

- `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`
- `/Applications/Chromium.app/Contents/MacOS/Chromium`
- `/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge`

Если у вас Chrome установлен в другое место — добавьте путь в `_find_chrome_executable()` в `core.py`.

Если локального Chrome нет и вы хотите использовать браузер Playwright:

```bash
playwright install chromium
```

В РФ этот шаг часто падает с `ETIMEDOUT` — тогда надёжнее установить Chrome или Chromium через браузер.

### 3. Языковой пакет `offline-translate`

Перевод с русского на английский делается локально через `offline-translate`. Пакет `ru` скачивается один раз в `~/.local/share/offline-translate` при первом запуске анализа русскоязычной страницы.

Чтобы скачать пакет заранее:

```bash
python -c "from pathlib import Path; from offline_translate import Translator; d = Path.home() / '.local' / 'share' / 'offline-translate'; d.mkdir(parents=True, exist_ok=True); t = Translator(models_dir=str(d)); print('installed:', t.installed_languages()); 'ru' in t.installed_languages() or t.download('ru'); print('OK')"
```

## Модели

Подсистема использует две независимые ML-модели:

| Модель | Файл | Что делает |
|---|---|---|
| **Текстовая** | `models/model.joblib` | TF-IDF + калиброванная логистическая регрессия. Обучалась на 60 000 страниц датасета **PhreshPhish**. Оценивает видимый текст по сегментам и даёт показатели фишинга и манипулятивной риторики. |
| **Структурная** | `models/element_model.joblib` | StandardScaler + логистическая регрессия на 16 структурных признаках DOM. Обучалась на 40 000 фишинговых снапшотов (`nyuuzyou/phishing-snapshots`) + 10 000 легитимных страниц (PhreshPhish `benign`). Оценивает структуру интерактивных элементов. |

Обе модели запускаются параллельно через `ThreadPoolExecutor`.

Если `models/element_model.joblib` отсутствует — подсистема продолжает работать, поле `element_risk` в результате будет `null` (в консоли — «—»).

Без `models/model.joblib` анализ не запустится (текстовая модель обязательна).

## Использование

### Базовый режим (человекочитаемый вывод)

```bash
python run.py https://example.com
```

Пример вывода:

```
Фишинг и мошенничество: 12% (низкий)
Риск интерактивных элементов: 5% (низкий)
Манипулятивная риторика: 8% (низкий)
Качество анализа: 85% (высокий)
Общий показатель: 12% (низкий)
Вердикт: Опасных сценариев не обнаружено
```

### JSON-режим (для родительской системы)

```bash
python run.py https://example.com --json
```

Возвращает JSON с полями:
- `phishing`, `rhetoric`, `quality`, `overall` (0..100)
- `phishing_level`, `rhetoric_level`, `quality_level`, `overall_level`
- `verdict`, `status`, `translated`
- `word_count`, `element_count`
- `element_risk` — вероятность фишинга по одной только структурной модели (0..100), либо `null`

### Локальные файлы

```bash
python run.py path/to/page.html
python run.py path/to/page.pdf --json
python run.py path/to/document.docx
python run.py path/to/notes.txt
```

Для HTML запускается полный пайплайн (Playwright **не** используется, файл уже локальный), для PDF/DOCX/TXT — извлекается текст.

## Демо на локальном тестовом сервере

В папке `examples/` лежит `fake_phish_server.py` — он умеет:

1. **Записать HTML-файлы на диск** (без запуска сервера) — простой способ демо, не требующий отключать SSRF-защиту.
2. **Запустить локальный HTTP-сервер** на `127.0.0.1:8000` — если хотите проверить полный путь с Playwright, редиректом и `redirect_count`.

### Способ A: анализ HTML-файлов (рекомендуется для демо)

```bash
# 1. Сгенерировать HTML-файлы
python examples/fake_phish_server.py --dump-only
# Появятся examples/phish_page.html и examples/legit_page.html

# 2. Проанализировать фишинговую страницу
python run.py examples/phish_page.html

# 3. Проанализировать легитимную страницу
python run.py examples/legit_page.html
```

Ожидаемый вывод для `phish_page.html` — фишинг и риторика высокие (≈ 90%), вердикт «Высокий риск».

Для `legit_page.html` — низкие/средние значения, вердикт «Опасных сценариев не обнаружено».

### Способ B: локальный HTTP-сервер

```bash
python examples/fake_phish_server.py
```

Сервер отдаёт:
- `http://127.0.0.1:8000/` — фишинговая страница
- `http://127.0.0.1:8000/go` — 302-редирект на `/`
- `http://127.0.0.1:8000/legit` — легитимная страница

Важно: `core.py` блокирует `localhost` и `127.0.0.1` (SSRF-защита). Чтобы проанализировать такой URL через Playwright, нужно **временно** разрешить localhost. В `core.py`, в `SafeFetcher._validate_url`, добавьте в начало:

```python
import os
if os.environ.get("PODSI_ALLOW_LOCAL") == "1" and parsed.hostname in {"127.0.0.1", "localhost"}:
    return
```

(и аналогично в `_is_private_host`). Затем:

```bash
PODSI_ALLOW_LOCAL=1 python run.py http://127.0.0.1:8000/go
```

Это даст полный путь: Playwright → JS → редирект → рендер → извлечение → две модели.

## Как это работает

1. **Вход.** Ссылка или путь к файлу.
2. **Безопасная загрузка.** Playwright открывает страницу в headless-браузере с локальным Chrome. Устанавливается `User-Agent`, viewport `1280×900`. После `domcontentloaded` ждём до 3 секунд `networkidle`. Берётся `page.content()` — отрендеренный DOM после выполнения JavaScript.
3. **Защита.** Только `http/https`; запрещены localhost и приватные/служебные сети (SSRF); лимит 4 МБ; максимум 3 редиректа с валидацией; таймаут 15 с; перехват всех запросов через `page.route`.
4. **Извлечение.** Из HTML берутся видимый текст, интерактивные элементы и 16 структурных признаков (формы, парольные и скрытые поля, внешние form action, IP-ссылки, фреймы, скрипты, редиректы, длины).
5. **Перевод.** Если в тексте есть кириллица, видимый текст переводится на английский через `offline-translate` (локально).
6. **Две ML-модели параллельно.** Текстовая (TF-IDF + Calibrated LogReg) и структурная (StandardScaler + LogReg на 16 признаках).
7. **Показатели.**
   - `phishing = max(text_peak, element_score)`
   - `rhetoric = 0.7 * mean(top-3) + 0.3 * mean(all)`
   - `quality = 0.55 * text_completeness + 0.15 * element_completeness + 0.30 * certainty`
   - `overall = max(phishing, rhetoric * 0.55)`
8. **Вердикт** по `overall`: `>= 70` — высокий риск, `>= 40` — нужна дополнительная проверка, иначе — опасных сценариев не обнаружено.

## Структура проекта

```
.
├── run.py                          # CLI-точка входа
├── core.py                         # Загрузка, извлечение, модели, скоринг
├── requirements.txt
├── metadata.json                   # Описание моделей, датасетов, агрегации
├── README.md
├── models/
│   ├── model.joblib                # Текстовая модель (обязательно)
│   └── element_model.joblib        # Модель элементов (опционально)
└── examples/
    └── fake_phish_server.py        # Локальный тестовый сервер и генератор HTML
```

## Устранение проблем

### `pip install` падает с DNS-ошибкой

Используйте зеркало:

```bash
pip install -r requirements.txt --index-url https://pypi-mirror.gitverse.ru/simple --timeout 120 --retries 10
```

### `playwright install chromium` падает с `ETIMEDOUT`

Не скачивайте браузеры Playwright — `core.py` использует локальный Google Chrome. Убедитесь, что Chrome установлен:

```bash
ls "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```

### `ModuleNotFoundError: No module named 'exceptions'`

Установился старый пакет `docx` вместо `python-docx`:

```bash
pip uninstall docx -y
pip install python-docx --force-reinstall
```

### `ModuleNotFoundError: No module named 'sklearn'`

```bash
pip install scikit-learn --index-url https://pypi-mirror.gitverse.ru/simple
```

### `Не удалось скачать языковой пакет offline-translate для «ru»`

Скачайте пакет заранее (см. раздел «Установка → Языковой пакет»), либо убедитесь, что есть доступ к `dl.google.com`.

### `Не удалось определить адрес сайта`

DNS не резолвит домен. Проверьте:

```bash
nslookup example.com
```

Если не резолвится — попробуйте другой DNS (например, `8.8.8.8` или `1.1.1.1`).

### `Загрузка из локальных и служебных сетей запрещена`

Это SSRF-защита. Она блокирует `localhost`, `127.0.0.1`, `10.x`, `192.168.x` и т.п. Для локального тестирования см. «Демо → Способ B».

## Ограничения

- Анализ **не заменяет** антивирус и полноценный антифишинг. Это дополнительный сигнал для родительской системы.
- Защита от SSRF блокирует локальные адреса; это правильно с точки зрения безопасности, но ограничивает локальное демо.
- Текстовая модель обучалась на англоязычных страницах; русский текст переводится на английский локально. Возможны потери смысла в переводе.
- Модель элементов обучалась на датасете, где преобладают западные сайты; на специфических российских доменах возможны пропуски.
- Значения `metrics` в `metadata.json` — заполнить из `training_report.txt` после обучения.
- В headless-режиме некоторые сайты могут отдавать CAPTCHA или антибот-заглушку; в этом случае срабатывает `insufficient_content` и анализ возвращает «Недостаточно данных для достоверного вывода».