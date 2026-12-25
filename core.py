from __future__ import annotations  # отложенная оценка аннотаций типов (позволяет писать list[str], Optional и т.п.)

import hashlib  # хэш URL для имени папки со скриншотами
import ipaddress  # работа с IP-адресами (проверка глобальности IP в SSRF-защите)
import math  # математика (используется в формуле агрегации/экспоненте)
import re  # регулярные выражения (быстрое удаление script/style и тегов)
import socket  # DNS-резолвинг домена перед загрузкой
from concurrent.futures import ThreadPoolExecutor  # пул потоков: запускаем две ML-модели параллельно
from dataclasses import dataclass, field  # декоратор @dataclass и field(default_factory=...) для классов данных
from pathlib import Path  # удобная работа с путями файловой системы
from typing import Optional  # аннотация «значение может быть None»
from urllib.parse import urljoin, urlparse  # разбор URL и склейка относительных редиректов

import joblib  # загрузка сохранённых sklearn-моделей (.joblib)
import pandas as pd  # формирование DataFrame с правильным порядком колонок для модели элементов
import pymupdf as fitz  # извлечение текста из PDF (PyMuPDF)
from bs4 import BeautifulSoup  # парсинг HTML: видимый текст и интерактивные элементы
from docx import Document  # чтение DOCX (python-docx)
from playwright.sync_api import (  # синхронный API Playwright для управления headless-браузером
    Error as PlaywrightError,  # базовое исключение Playwright
    TimeoutError as PlaywrightTimeoutError,  # таймаут навигации/ожидания
    sync_playwright,  # контекстный менеджер запуска Playwright
)

try:
    from lxml import html as lxml_html  # быстрый парсер HTML для извлечения 16 признаков
except ImportError:  # если lxml не установлен — не падаем, будет fallback на BeautifulSoup
    lxml_html = None

from offline_translate import Translator  # локальный офлайн-переводчик (TFLite-модели Google)


MAX_BYTES = 4 * 1024 * 1024  # лимит размера содержимого 4 МБ (защита от перегрузки памяти/сети)
MAX_SCREENSHOTS = 20  # максимум скриншотов при прокрутке страницы (защита от бесконечных лент)
SCROLL_STEP_PX = 800  # шаг прокрутки в пикселях (viewport 900px → перекрытие ~100px)
SCROLL_PAUSE_MS = 400  # пауза после скролла, чтобы lazy-контент успел подгрузиться
IMG_WAIT_TIMEOUT_MS = 8000  # максимум ждать загрузки <img> перед скриншотом (мс)
PRIME_SCROLL_MAX_STEPS = 30  # максимум шагов «прогрева» при прокрутке вниз до конца страницы
PRIME_SCROLL_PAUSE_MS = 250  # пауза между шагами прогрева (мс)
BASE_DIR = Path(__file__).resolve().parent  # абсолютный путь к папке проекта (отсюда ищем models/)

# Кэш переводчика на уровне модуля: Translator тяжело инициализировать, создаём один раз
_TRANSLATOR: Optional[Translator] = None  # сам объект переводчика (или None, пока не создан)
_TRANSLATOR_SOURCE_LANG: Optional[str] = None  # для какого языка уже загружен переводчик

# Кэш ML-моделей на уровне модуля: joblib.load тоже небыстрый, грузим один раз
_TEXT_MODEL = None  # текстовая модель (TF-IDF + калиброванная логистическая регрессия)
_ELEMENT_MODEL = None  # структурная модель по 16 признакам DOM

# Строгий порядок колонок, на котором обучалась модель элементов:
# sklearn не проверяет имена колонок у numpy-массива, поэтому порядок обязан совпадать
ELEMENT_FEATURE_COLUMNS = [
    "form_count",  # число тегов <form>
    "input_count",  # число тегов <input>
    "has_password_field",  # есть ли хотя бы одно поле type=password
    "has_file_upload",  # есть ли поле type=file (загрузка файлов)
    "external_form_actions",  # формы, отправляющие данные на другой хост
    "ip_form_actions",  # формы, action которых указывает на IP-адрес
    "hidden_inputs",  # количество скрытых полей type=hidden
    "password_inputs",  # количество парольных полей
    "autocomplete_off_inputs",  # поля с autocomplete="off"
    "ip_links",  # ссылки <a href>, ведущие на IP-адрес
    "long_links",  # ссылки длиннее 100 символов
    "external_iframes",  # iframe с src на другой хост
    "external_scripts",  # script[src] с другого хоста
    "redirect_count",  # число редиректов при загрузке страницы
    "html_length",  # длина HTML в байтах
    "text_length",  # приблизительная длина видимого текста
]

TAG_RE = re.compile(r"<[^>]+>")  # регулярка для удаления всех HTML-тегов (быстрый подсчёт длины текста)

# Регулярка для быстрого удаления <script>, <style>, <noscript>, <svg>, <template> вместе с содержимым:
#   <(script|style|...) — открывающий тег одного из перечисленных
#   \b[^>]*>            — граница слова + любые атрибуты до >
#   .*?                 — нежадное содержимое до парного закрывающего тега
#   </\1>               — обратная ссылка \1 на то же имя тега
# flags: IGNORECASE (без учёта регистра) | DOTALL (точка захватывает переводы строк)
SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|template)\b[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)


class AnalysisError(Exception):  # кастомное исключение для всех ожидаемых ошибок анализа
    pass  # своё тело не нужно — только тип для перехвата в run.py


@dataclass  # декоратор создаёт __init__, __repr__, __eq__ по полям класса
class FetchResult:  # результат загрузки страницы по URL или чтения локального файла
    content: bytes  # байты тела ответа / содержимого файла
    content_type: str  # MIME-тип (например, text/html; charset=utf-8)
    source: str  # итоговый URL после редиректов (или путь к файлу)
    redirect_count: int = 0  # сколько было 3xx-редиректов (идёт как признак в модель элементов)
    screenshot_paths: list[str] = field(default_factory=list)  # пути к скриншотам при прокрутке (только для HTML URL)


@dataclass
class InteractiveElement:  # описание одного интерактивного элемента страницы
    tag: str  # имя тега: a, button, input и т.д.
    text: str  # видимый текст элемента / placeholder / aria-label / value
    target: str = ""  # href / action / placeholder / value / name

    def description(self) -> str:  # склеивает непустые части в одну строку (для логов/отладки)
        return " ".join(part for part in (self.tag, self.text, self.target) if part).strip()


@dataclass
class ExtractionResult:  # результат извлечения контента из FetchResult
    text: str  # весь видимый текст страницы/документа
    elements: list[InteractiveElement] = field(default_factory=list)  # интерактивные элементы (list() создаётся на каждый экземпляр)
    format: str = "txt"  # определенный формат: html/pdf/docx/txt
    element_features: dict = field(default_factory=dict)  # 16 структурных признаков для второй модели


@dataclass
class AnalysisResult:  # итоговый результат анализа для CLI и JSON
    phishing: Optional[int]  # % риска фишинга (None, если недостаточно данных)
    rhetoric: Optional[int]  # % манипулятивной риторики
    quality: int  # % качества/полноты анализа
    overall: Optional[int]  # общий % риска
    phishing_level: str  # текстовый уровень для phishing: низкий/средний/высокий/—
    rhetoric_level: str  # текстовый уровень для rhetoric
    quality_level: str  # текстовый уровень для quality
    overall_level: str  # текстовый уровень для overall
    verdict: str  # человекочитаемый вердикт
    status: str  # "ok" или "insufficient_content"
    translated: bool  # был ли выполнен перевод на английский
    word_count: int  # число слов в исходном видимом тексте
    element_count: int  # число найденных интерактивных элементов
    element_risk: Optional[int] = None  # % риска по одной структурной модели элементов
    top_text_segments: list[str] = field(default_factory=list)  # 2–3 самых подозрительных фрагмента (для объяснимости)
    screenshot_paths: list[str] = field(default_factory=list)  # пути к скриншотам страницы при прокрутке


def _find_chrome_executable() -> Optional[str]:  # ищем локальный браузер, чтобы не качать браузеры Playwright
    """Ищем локальный браузер, чтобы не требовать скачивания браузеров Playwright."""
    candidates = [  # стандартные пути установки браузеров на macOS
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for candidate in candidates:  # перебираем кандидатов
        if Path(candidate).exists():  # если бинарник существует — возвращаем путь
            return candidate
    return None  # не нашли локальный браузер — Playwright попробует свой


class SafeFetcher:  # безопасная загрузка URL через headless-браузер Playwright
    def __init__(self) -> None:
        self.headers = {  # заголовки, имитируем обычный Chrome, чтобы реже ловить антибот
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            )
        }
        self.timeout_ms = 15_000  # таймаут навигации в миллисекундах (Playwright использует мс)

    @staticmethod  # статический метод: не зависит от self
    def _validate_url(url: str) -> None:  # SSRF-валидация URL перед загрузкой
        parsed = urlparse(url)  # разбираем URL на компоненты
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:  # разрешаем только http/https и с хостом
            raise AnalysisError("Поддерживаются только HTTP и HTTPS ссылки")
        if parsed.username or parsed.password:  # запрещаем URL с логином/паролем (http://user:pass@host)
            raise AnalysisError("Ссылки с учётными данными не поддерживаются")
        try:
            addresses = socket.getaddrinfo(  # резолвим домен в список IP-адресов
                parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM  # порт по умолчанию 443
            )
        except socket.gaierror as exc:  # DNS не смог разрешить имя
            raise AnalysisError("Не удалось определить адрес сайта") from exc
        for address in addresses:  # проверяем каждый полученный IP
            ip = ipaddress.ip_address(address[4][0])  # address[4][0] — строковый IP
            if not ip.is_global:  # is_global=False для localhost, 10.x, 192.168.x, 127.x и т.п.
                raise AnalysisError("Загрузка из локальных и служебных сетей запрещена")

    @staticmethod
    def _is_private_host(hostname: Optional[str]) -> bool:  # проверка подресурсов (iframe/script) на приватные хосты
        if not hostname:  # пустой hostname считаем приватным/небезопасным
            return True
        if hostname.lower() in {"localhost", "localhost.localdomain"}:  # localhost блокируем явно
            return True
        try:
            ip = ipaddress.ip_address(hostname)  # если hostname — это IP-адрес
            return not ip.is_global  # приватный IP → True
        except ValueError:
            return False  # это доменное имя, а не IP — проверка DNS тут не делается

    def _build_non_html_result(  # если ответ не HTML (PDF/DOCX/TXT), возвращаем байты как есть
        self, response, final_url: str, redirect_count: int  # response — ответ Playwright
    ) -> Optional[FetchResult]:
        content_type = (response.headers.get("content-type", "") or "").lower()  # MIME-тип ответа
        suffix = Path(urlparse(final_url).path).suffix.lower()  # расширение из пути URL

        is_non_html = (  # определяем, что ответ — не HTML
            "pdf" in content_type  # content-type содержит pdf
            or "wordprocessingml" in content_type  # DOCX MIME-тип
            or "text/plain" in content_type  # обычный текст
            or suffix in {".pdf", ".docx", ".txt"}  # либо расширение говорит о том же
        )
        if not is_non_html:  # если это HTML — пусть его обрабатывает основной путь
            return None

        try:
            body = response.body()  # получаем тело ответа байтами
        except PlaywrightError as exc:  # ошибка Playwright при чтении тела
            raise AnalysisError(f"Не удалось получить тело ответа: {exc}") from exc

        if len(body) > MAX_BYTES:  # соблюдаем лимит 4 МБ
            raise AnalysisError("Размер содержимого превышает 4 МБ")

        return FetchResult(  # упаковываем в общий результат загрузки
            content=body,
            content_type=content_type,
            source=final_url,
            redirect_count=redirect_count,
            # screenshot_paths остаётся пустым — для PDF/DOCX/TXT скриншотов нет
        )

    def _prime_lazy_images(self, page) -> None:  # «прогрев» отложенной загрузки изображений
        """Метод отложенной загрузки (lazy-load priming).

        Что делает:
        1) переводит loading="lazy" у всех <img> в "eager" — браузер начинает грузить
           все картинки сразу, а не только при попадании в viewport;
        2) форсирует content-visibility: visible — страницы с content-visibility:auto
           иначе не рендерят секции вне экрана, и на скриншотах они пустые;
        3) прогрессивно прокручивает страницу вниз — триггерит IntersectionObserver
           и любые скрипты, реагирующие на появление элементов в viewport;
        4) возвращает страницу наверх;
        5) ждёт, пока у всех <img> img.complete && naturalWidth > 0 (с таймаутом).

        Ошибки не роняют анализ — просто пропускаем шаг.
        """
        try:
            # 1) lazy → eager
            page.evaluate(
                "() => { document.querySelectorAll('img[loading=\"lazy\"]').forEach(img => { img.loading = 'eager'; }); }"
            )  # браузер начнёт грузить все картинки сразу

            # 2) content-visibility: auto → visible (чтобы браузер отрисовал все секции)
            page.add_style_tag(content="* { content-visibility: visible !important; }")  # форсируем отрисовку

            # 3) прогрессивная прокрутка вниз до низа (или до лимита шагов)
            for _ in range(PRIME_SCROLL_MAX_STEPS):  # ограничиваем число шагов (защита от «бесконечных» страниц)
                at_bottom = page.evaluate(  # достигли ли низа страницы
                    "() => (window.scrollY + window.innerHeight) >= Math.max("
                    "document.body ? document.body.scrollHeight : 0, "
                    "document.documentElement ? document.documentElement.scrollHeight : 0)"
                )
                if at_bottom:  # уже внизу — выходим из цикла прокрутки
                    break
                page.evaluate(f"window.scrollBy(0, {SCROLL_STEP_PX})")  # прокручиваем на шаг вниз
                page.wait_for_timeout(PRIME_SCROLL_PAUSE_MS)  # даём странице подгрузить контент

            # 4) возвращаемся наверх
            page.evaluate("window.scrollTo(0, 0)")  # исходное положение страницы
            page.wait_for_timeout(PRIME_SCROLL_PAUSE_MS)  # небольшая пауза на перерисовку

            # 5) ждём загрузки всех картинок (не дольше IMG_WAIT_TIMEOUT_MS)
            try:
                page.wait_for_function(  # все <img> должны быть complete и иметь naturalWidth > 0
                    "() => Array.from(document.images).every("
                    "img => img.complete && img.naturalWidth > 0)",
                    timeout=IMG_WAIT_TIMEOUT_MS,
                )
            except PlaywrightTimeoutError:
                pass  # часть картинок всё равно не догрузилась — не критично
        except Exception:
            pass  # прогрев — вспомогательный шаг, не должен ронять анализ

    def _capture_scrolling_screenshots(self, page, final_url: str) -> list[str]:  # серия скриншотов при прокрутке
        """Прокручивает страницу вниз и сохраняет скриншоты, как если бы её листал пользователь.

        Перед снятием первого скриншота выполняется «прогрев» отложенной загрузки
        (_prime_lazy_images): lazy-картинки переводятся в eager, страница прокручивается
        до конца и возвращается наверх, затем ждём завершения загрузки изображений.
        """
        paths: list[str] = []  # список сохранённых путей
        try:
            url_hash = hashlib.sha256(final_url.encode("utf-8")).hexdigest()[:16]  # короткий хэш URL → имя папки
            shots_dir = BASE_DIR / "reports" / "screenshots" / url_hash  # папка под скриншоты этого URL
            shots_dir.mkdir(parents=True, exist_ok=True)  # создаём папку, если её нет

            for old_file in shots_dir.glob("scroll_*.png"):  # удаляем старые скриншоты этого URL, чтобы не смешивались
                old_file.unlink()  # удаляем файл

            # Прогрев отложенной загрузки: lazy→eager + прокрутка вниз + ожидание загрузки картинок
            self._prime_lazy_images(page)  # выполняем ДО снятия скриншотов

            viewport_height = page.evaluate("window.innerHeight") or 900  # высота окна (обычно 900)
            total_height = page.evaluate(  # максимальная высота документа
                "Math.max("
                "document.body ? document.body.scrollHeight : 0, "
                "document.documentElement ? document.documentElement.scrollHeight : 0, "
                "document.body ? document.body.offsetHeight : 0, "
                "document.documentElement ? document.documentElement.offsetHeight : 0"
                ")"
            ) or viewport_height  # если 0/None — считаем равным viewport

            scroll_y = 0  # текущая позиция прокрутки
            idx = 1  # номер скриншота
            while idx <= MAX_SCREENSHOTS:  # ограничиваем число скриншотов
                page.evaluate(f"window.scrollTo(0, {scroll_y})")  # прокручиваем к позиции scroll_y
                page.wait_for_timeout(SCROLL_PAUSE_MS)  # пауза: подгружаем lazy-контент/картинки

                try:
                    page.wait_for_function(  # ждём загрузки изображений (обычно уже загружены после прогрева)
                        "() => Array.from(document.images).every("
                        "img => img.complete && img.naturalWidth > 0"
                        ")",  # все <img> загружены
                        timeout=IMG_WAIT_TIMEOUT_MS,  # максимум 8 секунд
                    )
                except PlaywrightTimeoutError:
                    pass  # часть картинок не догрузилась — не критично для анализа

                # Если страница выросла после прокрутки — обновляем высоту
                new_height = page.evaluate(  # пересчитываем высоту
                    "Math.max("
                    "document.body ? document.body.scrollHeight : 0, "
                    "document.documentElement ? document.documentElement.scrollHeight : 0"
                    ")"
                ) or total_height  # если не получилось — оставляем прежнюю
                if new_height > total_height:  # страница «подросла» из-за lazy-load
                    total_height = new_height  # обновляем

                out_path = shots_dir / f"scroll_{idx:02d}.png"  # имя файла: scroll_01.png, scroll_02.png, ...
                page.screenshot(path=str(out_path), full_page=False)  # снимаем ТОЛЬКО видимый viewport
                paths.append(str(out_path))  # запоминаем путь

                if scroll_y + viewport_height >= total_height:  # дошли до низа страницы — выходим
                    break

                scroll_y += SCROLL_STEP_PX  # следующий шаг прокрутки
                idx += 1  # следующий номер скриншота

            page.evaluate("window.scrollTo(0, 0)")  # возвращаем страницу наверх (чтобы DOM был в исходном состоянии)
            page.wait_for_timeout(100)  # короткая пауза, чтобы DOM «успокоился» перед page.content()
        except Exception:  # любая ошибка скриншота НЕ должна ронять анализ
            pass  # молча выходим; paths содержит то, что успели сделать

        return paths  # список путей к скриншотам (может быть пустым при ошибке)

    def fetch(self, url: str) -> FetchResult:  # основной метод безопасной загрузки URL
        self._validate_url(url)  # 1) валидация исходного URL (SSRF)

        launch_kwargs: dict = {  # параметры запуска Chromium
            "headless": True,  # без окна (серверный режим)
            "args": ["--disable-blink-features=AutomationControlled"],  # скрываем признак автоматизации
        }
        chrome_path = _find_chrome_executable()  # ищем локальный Chrome/Chromium/Edge
        if chrome_path:
            launch_kwargs["executable_path"] = chrome_path  # запускаем его, не скачивая браузер Playwright

        with sync_playwright() as p:  # контекстный менеджер Playwright (корректно всё закроет)
            try:
                browser = p.chromium.launch(**launch_kwargs)  # 2) запускаем браузер
            except PlaywrightError as exc:  # браузер не запустился (нет Chrome и нет браузеров Playwright)
                raise AnalysisError(
                    f"Не удалось запустить браузер для загрузки страницы: {exc}"
                ) from exc

            context = browser.new_context(  # отдельный контекст: свои cookie, кэш, User-Agent, viewport
                user_agent=self.headers["User-Agent"],
                viewport={"width": 1280, "height": 900},  # размер окна (влияет на lazy-load и рендер)
                accept_downloads=True,  # разрешаем скачивания (не падать, если страница отдаёт файл)
            )
            page = context.new_page()  # создаём вкладку

            nav_errors: list[AnalysisError] = []  # накапливаем ошибки навигации (SSRF, редиректы, HTTP>=400)
            redirect_count = 0  # счётчик редиректов (используется как признак и для лимита)
            main_response = None  # последний успешный основной ответ (нужен для PDF/DOCX/TXT)

            def handle_route(route):  # 3) перехват КАЖДОГО сетевого запроса страницы
                request = route.request  # объект запроса
                parsed = urlparse(request.url)  # разбираем URL запроса

                # data: и blob: — встроенные (не сетевые) ресурсы: разрешаем,
                # чтобы data-URI-картинки и blob-превью не блокировались на скриншотах
                if parsed.scheme in {"data", "blob"}:
                    route.continue_()  # пропускаем без SSRF-проверки (сети нет)
                    return

                if parsed.scheme not in {"http", "https"}:  # блокируем file:, javascript: и др.
                    route.abort()  # прерываем запрос
                    return

                try:
                    is_main_navigation = (  # это переход основной вкладки на новый URL?
                        request.is_navigation_request()  # вообще навигационный запрос?
                        and request.frame == page.main_frame  # именно главный фрейм, а не iframe?
                    )
                except PlaywrightError:
                    is_main_navigation = False  # при ошибке считаем, что не главная навигация

                if is_main_navigation:  # главную навигацию валидируем полностью
                    try:
                        self._validate_url(request.url)  # та же SSRF-проверка, что и для входного URL
                    except AnalysisError as exc:
                        nav_errors.append(exc)  # запоминаем причину
                        route.abort()  # прерываем переход
                        return
                elif self._is_private_host(parsed.hostname):  # подресурсы (img, script, iframe) на приватные хосты
                    route.abort()  # блокируем, чтобы страница не дёргала localhost/10.x
                    return

                route.continue_()  # иначе пропускаем запрос

            def handle_response(response):  # 4) обработка ответов главного фрейма
                nonlocal redirect_count, main_response  # изменяем переменные внешней функции
                try:
                    if not (  # реагируем только на навигационные ответы главного фрейма
                        response.request.is_navigation_request()
                        and response.frame == page.main_frame
                    ):
                        return

                    if 300 <= response.status < 400:  # редирект
                        redirect_count += 1  # увеличиваем счётчик
                        if redirect_count > 3:  # лимит редиректов
                            nav_errors.append(AnalysisError("Слишком много перенаправлений"))
                            return
                        location = response.headers.get("location")  # куда редиректит
                        if not location:  # редирект без Location
                            nav_errors.append(AnalysisError("Некорректное перенаправление"))
                            return
                        target_url = urljoin(response.url, location)  # склеиваем относительный Location
                        try:
                            self._validate_url(target_url)  # валидируем цель редиректа (SSRF)
                        except AnalysisError as exc:
                            nav_errors.append(exc)  # запоминаем ошибку
                            return
                    elif response.status >= 400:  # ошибка HTTP (404/500/403 и т.п.)
                        nav_errors.append(
                            AnalysisError(
                                f"Не удалось безопасно загрузить содержимое: статус {response.status}"
                            )
                        )
                    else:  # успешный 2xx/1xx ответ
                        main_response = response  # сохраняем для возможного извлечения не-HTML тела
                except Exception:
                    pass  # обработчик не должен ронять Playwright из-за внутренней ошибки

            page.on("response", handle_response)  # подписываемся на ответы
            page.route("**/*", handle_route)  # подписываемся на все запросы (фильтрация)

            try:
                page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)  # 5) переход на URL
            except PlaywrightTimeoutError:  # таймаут навигации
                if not page.url or page.url == "about:blank":  # страница так и не открылась
                    context.close()  # закрываем ресурсы
                    browser.close()
                    raise AnalysisError("Превышено время ожидания загрузки страницы")
            except PlaywrightError as exc:  # другая ошибка Playwright (например, скачивание файла)
                if nav_errors:  # если были накоплены ошибки навигации — отдаём первую
                    context.close()
                    browser.close()
                    raise nav_errors[0] from exc
                if main_response is not None:  # возможно, это PDF/DOCX/TXT — пробуем забрать байты
                    try:
                        result = self._build_non_html_result(
                            main_response, page.url or url, redirect_count
                        )
                        if result is not None:
                            context.close()
                            browser.close()
                            return result
                    except AnalysisError:
                        context.close()
                        browser.close()
                        raise
                context.close()
                browser.close()
                raise AnalysisError(f"Не удалось безопасно загрузить содержимое: {exc}") from exc

            try:
                page.wait_for_load_state("networkidle", timeout=3000)  # ждём затухания сети до 3с (динамический контент)
            except PlaywrightTimeoutError:
                pass  # не страшно, если сеть не успокоилась за 3с — идём дальше

            if nav_errors:  # если во время загрузки были ошибки (SSRF/редиректы/HTTP) — прерываем
                context.close()
                browser.close()
                raise nav_errors[0]

            final_url = page.url  # итоговый URL после редиректов
            if not final_url or final_url.startswith("chrome-error://"):  # страница не загрузилась
                context.close()
                browser.close()
                raise AnalysisError("Не удалось загрузить страницу")

            self._validate_url(final_url)  # валидируем итоговый URL (после всех редиректов)

            if main_response is not None:  # если основной ответ был не-HTML
                try:
                    non_html = self._build_non_html_result(
                        main_response, final_url, redirect_count
                    )
                except AnalysisError:
                    context.close()
                    browser.close()
                    raise
                if non_html is not None:  # это PDF/DOCX/TXT
                    context.close()
                    browser.close()
                    return non_html  # возвращаем байты

            # 6) Скриншоты с прокруткой: ДО page.content(), чтобы прокрутка успела подгрузить lazy-контент
            screenshot_paths = self._capture_scrolling_screenshots(page, final_url)  # серия PNG

            html = page.content()  # 7) берём уже отрендеренный DOM после JavaScript + прокрутки
            content_bytes = html.encode("utf-8", errors="replace")  # в байты (как и весь контракт FetchResult)
            if len(content_bytes) > MAX_BYTES:  # проверяем лимит 4 МБ
                context.close()
                browser.close()
                raise AnalysisError("Размер содержимого превышает 4 МБ")

            content_type = "text/html; charset=utf-8"  # дефолтный MIME для HTML
            if main_response is not None:  # если у ответа был реальный content-type
                ct = main_response.headers.get("content-type")
                if ct:
                    content_type = ct.lower()  # сохраняем его

            context.close()  # закрываем контекст (куки и т.д.)
            browser.close()  # закрываем браузер

            return FetchResult(  # возвращаем результат
                content=content_bytes,
                content_type=content_type,
                source=final_url,
                redirect_count=redirect_count,
                screenshot_paths=screenshot_paths,  # пути к скриншотам прокрутки
            )


def read_file(path: Path) -> FetchResult:  # чтение локального файла с тем же лимитом 4 МБ
    try:
        if path.stat().st_size > MAX_BYTES:  # проверка размера до чтения
            raise AnalysisError("Размер файла превышает 4 МБ")
        return FetchResult(  # упаковываем содержимое файла
            content=path.read_bytes(),  # читаем как байты
            content_type="",  # MIME неизвестен, определим по сигнатуре
            source=str(path.resolve()),  # абсолютный путь как source
            redirect_count=0,  # локальный файл — редиректов нет
            # screenshot_paths по умолчанию пуст — для локальных файлов скриншотов нет
        )
    except AnalysisError:
        raise
    except OSError as exc:  # файл не найден/нет прав и т.п.
        raise AnalysisError(f"Не удалось прочитать файл: {exc}") from exc


def detect_format(data: bytes, content_type: str, source: str) -> str:  # определение формата по сигнатуре + MIME + расширению
    suffix = Path(urlparse(source).path).suffix.lower()  # расширение из пути/URL
    if data.startswith(b"%PDF") or "pdf" in content_type or suffix == ".pdf":  # PDF
        return "pdf"
    if data.startswith(b"PK\x03\x04") and (  # ZIP-сигнатура PK.. + DOCX MIME/расширение
        suffix == ".docx" or "wordprocessingml" in content_type
    ):
        return "docx"
    beginning = data[:2048].decode("utf-8", errors="ignore").lower()  # начало текста (первые 2 КБ)
    if (  # признаки HTML
        "<html" in beginning
        or "<!doctype html" in beginning
        or "html" in content_type
        or suffix in {".html", ".htm"}
    ):
        return "html"
    return "txt"  # всё остальное — обычный текст


def decode_text(data: bytes) -> str:  # декодирование байтов с перебором кодировок
    for encoding in ("utf-8", "cp1251", "windows-1252"):  # utf-8, русский cp1251, западноевропейский cp1252
        try:
            return data.decode(encoding)  # первая успешная кодировка
        except UnicodeDecodeError:
            continue  # пробуем следующую
    return data.decode("utf-8", errors="replace")  # если ничего не подошло — utf-8 с заменой битых символов


def _is_ip(host: str) -> int:  # является ли строка IP-адресом (1/0 — удобно для признаков)
    try:
        ipaddress.ip_address(host)  # если парсится как IP
        return 1  # да
    except ValueError:
        return 0  # нет


def extract_element_features(  # извлечение 16 структурных признаков DOM для второй модели
    html_text: str, page_url: str, redirect_count: int = 0  # HTML, URL страницы, число редиректов
) -> dict:
    """Извлекает 16 структурных признаков элементов так же, как при обучении."""
    html_trunc = html_text[:150_000]  # обрезаем HTML до 150 КБ (контент почти всегда в начале)
    page_host = urlparse(page_url).hostname or ""  # хост самой страницы (для определения «внешних» ссылок)
    html_clean = SCRIPT_STYLE_RE.sub(" ", html_trunc)  # вырезаем script/style регуляркой до парсинга

    # Парсим через lxml, если доступен, иначе через BeautifulSoup
    forms = inputs = anchors = iframes = scripts = None  # заранее объявляем переменные
    if lxml_html is not None:  # lxml есть?
        try:
            tree = lxml_html.fromstring(html_clean)  # строим дерево
            forms = tree.xpath("//form")  # все формы
            inputs = tree.xpath("//input")  # все поля ввода
            anchors = tree.xpath("//a[@href]")  # ссылки с href
            iframes = tree.xpath("//iframe[@src]")  # фреймы с src
            scripts = tree.xpath("//script[@src]")  # внешние скрипты
        except Exception:
            tree = None  # при ошибке lxml откатимся на BeautifulSoup

    if forms is None:  # fallback: BeautifulSoup
        soup = BeautifulSoup(html_clean, "html.parser")  # парсер HTML
        forms = soup.find_all("form")  # формы
        inputs = soup.find_all("input")  # поля ввода
        anchors = soup.find_all("a", href=True)  # ссылки с href
        iframes = soup.find_all("iframe", src=True)  # iframe с src
        scripts = soup.find_all("script", src=True)  # script с src

        def get_attr(node, name):  # безопасное получение строкового атрибута у тега BS4
            val = node.get(name)
            return val if isinstance(val, str) else ""  # если None или список — пустая строка
    else:
        def get_attr(node, name):  # аналогично для lxml-элемента
            val = node.get(name)
            return val or ""  # None → ""

    external_forms = 0  # формы с action на другой хост
    ip_forms = 0  # формы с action на IP
    for f in forms:  # проходим по всем формам
        action = get_attr(f, "action")  # атрибут action
        if action:
            h = urlparse(action).hostname or ""  # хост назначения
            if h and h != page_host:  # если хост есть и он не совпадает с хостом страницы
                external_forms += 1
            if _is_ip(h):  # если action указывает на IP-адрес
                ip_forms += 1

    password_inputs = 0  # счётчик парольных полей
    hidden_inputs = 0  # счётчик скрытых полей
    autocomplete_off = 0  # счётчик полей с autocomplete=off
    has_file = 0  # флаг поля загрузки файла
    for inp in inputs:  # проходим по всем input
        t = (get_attr(inp, "type") or "text").lower()  # тип input (по умолчанию text)
        if t == "password":
            password_inputs += 1
        elif t == "hidden":
            hidden_inputs += 1
        elif t == "file":
            has_file = 1  # нашли input type=file
        if (get_attr(inp, "autocomplete")).lower() == "off":  # autocomplete=off
            autocomplete_off += 1

    ip_links = 0  # ссылки на IP
    long_links = 0  # ссылки длиннее 100 символов
    for a in anchors:  # проходим по всем ссылкам
        href = get_attr(a, "href")  # href
        if len(href) > 100:
            long_links += 1
        h = urlparse(href).hostname or ""  # хост ссылки
        if _is_ip(h):
            ip_links += 1

    external_iframes = 0  # iframe с внешнего хоста
    for i in iframes:
        src = get_attr(i, "src")  # src iframe
        if urlparse(src).hostname != page_host:  # если хост не совпадает с хостом страницы
            external_iframes += 1

    external_scripts = 0  # скрипты с внешнего хоста
    for s in scripts:
        src = get_attr(s, "src")  # src скрипта
        if urlparse(src).hostname != page_host:  # хост отличается
            external_scripts += 1

    text_approx = TAG_RE.sub(" ", html_clean)  # грубо убираем теги, чтобы оценить длину текста
    text_length = len(text_approx)  # приблизительная длина видимого текста

    return {  # возвращаем ровно 16 признаков в том же составе, что при обучении
        "form_count": len(forms),
        "input_count": len(inputs),
        "has_password_field": int(password_inputs > 0),  # 1, если есть хотя бы одно парольное поле
        "has_file_upload": has_file,
        "external_form_actions": external_forms,
        "ip_form_actions": ip_forms,
        "hidden_inputs": hidden_inputs,
        "password_inputs": password_inputs,
        "autocomplete_off_inputs": autocomplete_off,
        "ip_links": ip_links,
        "long_links": long_links,
        "external_iframes": external_iframes,
        "external_scripts": external_scripts,
        "redirect_count": redirect_count,
        "html_length": len(html_text.encode("utf-8", errors="ignore")),  # размер HTML в байтах
        "text_length": text_length,
    }


def extract_content(result: FetchResult) -> ExtractionResult:  # извлечение содержимого из FetchResult по формату
    fmt = detect_format(result.content, result.content_type, result.source)  # определяем формат
    try:
        if fmt == "pdf":  # PDF
            parts = []  # список текстов страниц
            with fitz.open(stream=result.content, filetype="pdf") as document:  # открываем PDF из байтов
                for page in document:  # по каждой странице
                    parts.append(page.get_text("text"))  # извлекаем текст
            return ExtractionResult("\n".join(parts), format=fmt)  # склеиваем текст
        if fmt == "docx":  # DOCX
            from io import BytesIO  # локальный импорт BytesIO (используется только здесь)

            document = Document(BytesIO(result.content))  # открываем DOCX из байтов
            parts = [paragraph.text for paragraph in document.paragraphs]  # абзацы
            for table in document.tables:  # таблицы
                for row in table.rows:  # строки
                    parts.extend(cell.text for cell in row.cells)  # текст ячеек
            return ExtractionResult("\n".join(parts), format=fmt)  # склеиваем
        if fmt == "txt":  # обычный текст
            return ExtractionResult(decode_text(result.content), format=fmt)  # декодируем байты

        decoded_html = decode_text(result.content)  # HTML: декодируем в строку
        soup = BeautifulSoup(decoded_html, "html.parser")  # парсим BeautifulSoup
        for node in soup(["script", "style", "noscript", "svg", "template"]):  # удаляем невидимые/служебные теги
            node.decompose()  # полностью удаляем узел с содержимым
        elements = []  # список интерактивных элементов
        for node in soup.find_all(  # ищем интерактивные теги
            ["a", "button", "input", "select", "textarea", "label", "summary", "option"]
        ):
            target = (  # куда ведёт/отправляет/что подставляет элемент
                node.get("href")
                or node.get("action")
                or node.get("placeholder")
                or node.get("value")
                or ""
            )
            text = node.get_text(" ", strip=True)  # видимый текст элемента
            if not text and node.name == "input":  # у input текста обычно нет
                text = (  # берём aria-label / placeholder / value
                    node.get("aria-label")
                    or node.get("placeholder")
                    or node.get("value")
                    or ""
                )
            description = " ".join((text + " " + str(target)).split())  # нормализуем пробелы
            if description:  # если хоть что-то есть — сохраняем элемент
                elements.append(
                    InteractiveElement(node.name or "element", text, str(target))
                )

        features = extract_element_features(  # извлекаем 16 структурных признаков для второй модели
            decoded_html, result.source, result.redirect_count
        )

        return ExtractionResult(  # возвращаем текст + элементы + признаки
            text=soup.get_text("\n", strip=True),  # видимый текст с переводами строк
            elements=elements,
            format=fmt,
            element_features=features,
        )
    except AnalysisError:
        raise
    except Exception as exc:  # любая ошибка парсинга → AnalysisError с человекочитаемым текстом
        raise AnalysisError(f"Не удалось извлечь содержимое: {exc}") from exc


def _get_translator(source_lang: str = "ru") -> Translator:  # ленивая инициализация и кэш переводчика
    global _TRANSLATOR, _TRANSLATOR_SOURCE_LANG  # изменяем глобальные переменные модуля

    if _TRANSLATOR is not None and _TRANSLATOR_SOURCE_LANG == source_lang:  # уже загружен для этого языка?
        return _TRANSLATOR  # возвращаем кэш

    models_dir = Path.home() / ".local" / "share" / "offline-translate"  # папка с языковыми моделями
    models_dir.mkdir(parents=True, exist_ok=True)  # создаём, если нет

    try:
        translator = Translator(models_dir=str(models_dir))  # создаём переводчик
    except Exception as exc:  # ошибка инициализации
        raise AnalysisError(f"Не удалось инициализировать offline-translate: {exc}") from exc

    try:
        installed = set(translator.installed_languages())  # какие языковые пакеты уже установлены
    except Exception:
        installed = set()  # если метод недоступен/упал — считаем, что пусто

    if source_lang not in installed:  # если русского пакета нет
        try:
            translator.download(source_lang)  # скачиваем пакет один раз
        except Exception as exc:  # не удалось скачать (нет доступа к dl.google.com)
            raise AnalysisError(
                "Не удалось скачать языковой пакет offline-translate для "
                f"«{source_lang}». Проверьте доступ к dl.google.com или установите "
                "пакет вручную в директорию ~/.local/share/offline-translate."
            ) from exc

    _TRANSLATOR = translator  # кэшируем объект
    _TRANSLATOR_SOURCE_LANG = source_lang  # кэшируем язык
    return translator


def translation_blocks(texts: list[str], limit: int = 3500) -> list[str]:  # разбиение длинных текстов на блоки ≤ limit символов
    blocks = []  # итоговые блоки
    current = ""  # текущий накапливаемый блок
    for text in texts:  # проходим по входным текстам
        remaining = text  # остаток текста для обработки
        while remaining:  # пока остаток не пуст
            available = limit - len(current) - 1  # сколько символов ещё влезет в текущий блок
            if len(remaining) <= available:  # весь остаток помещается
                current = (current + "\n" + remaining).strip()  # добавляем и завершаем текущий блок
                break
            if current:  # если текущий блок не пуст, но остаток не влезает — закрываем блок
                blocks.append(current)
                current = ""
                continue
            cut = remaining.rfind(" ", 0, limit)  # ищем пробел для аккуратного разреза
            if cut < limit // 2:  # если пробел слишком рано — режем жёстко по limit
                cut = limit
            blocks.append(remaining[:cut])  # добавляем кусок в блоки
            remaining = remaining[cut:].strip()  # остаток
    if current:  # не забыть последний блок
        blocks.append(current)
    return blocks


def translate_text_to_english(text: str) -> tuple[str, bool]:  # перевод видимого текста ru→en (если есть кириллица)
    """Переводит только видимый текст страницы (без описаний элементов)."""
    needs_translation = any("\u0400" <= char <= "\u04ff" for char in text)  # есть ли кириллица в диапазоне U+0400–U+04FF
    if not needs_translation:  # если текста на русском нет — не переводим
        return text, False  # возвращаем исходный текст и флаг False

    translator = _get_translator("ru")  # берём/инициализируем локальный переводчик

    def _translate_chunk(chunk: str) -> str:  # перевод одного блока текста
        if not chunk.strip():  # пустые блоки не переводим
            return chunk
        try:
            result = translator.translate(chunk, target="en")  # основной вызов API offline-translate
        except TypeError:  # некоторые версии требуют явный source
            result = translator.translate(chunk, source="ru", target="en")  # fallback с source="ru"
        except Exception as exc:  # ошибка перевода
            raise AnalysisError(f"Не удалось перевести фрагмент текста: {exc}") from exc
        return getattr(result, "text", str(result))  # result может быть объектом .text или строкой

    text_blocks = translation_blocks([text], limit=2000)  # делим текст на блоки по 2000 символов
    translated_text = "\n".join(_translate_chunk(block) for block in text_blocks)  # переводим и склеиваем
    return translated_text, True  # возвращаем перевод и флаг, что перевод выполнялся


def translate_segments_back_to_russian(segments: list[str]) -> list[str]:  # обратный перевод en→ru для топ-фрагментов
    """Возвращает подозрительные фрагменты обратно на русский, чтобы пользователь их понял."""
    if not segments:  # нечего переводить
        return segments
    translator = _get_translator("ru")  # тот же кэшированный переводчик (пакет ru)

    def _back(chunk: str) -> str:  # перевод одного фрагмента обратно
        if not chunk.strip():  # пустой фрагмент — как есть
            return chunk
        try:
            result = translator.translate(chunk, source="en", target="ru")  # en→ru
        except TypeError:  # fallback, если источник не принимается
            try:
                result = translator.translate(chunk, target="ru")  # автоопределение/обратное направление
            except Exception:
                return chunk  # если обратный перевод недоступен — оставляем английский вариант
        except Exception:
            return chunk  # при ошибке обратного перевода не ломаем весь анализ, оставляем как было
        return getattr(result, "text", str(result))  # .text или строка

    return [_back(seg) for seg in segments]  # переводим каждый из 2–3 фрагментов


def split_segments(text: str, size: int = 120, overlap: int = 20) -> list[str]:  # разбиение текста на перекрывающиеся сегменты
    words = text.split()  # разбиваем на слова
    if not words:  # пустой текст
        return []
    segments = []  # итоговые сегменты
    step = size - overlap  # шаг окна (120 - 20 = 100 слов)
    for start in range(0, len(words), step):  # скользящее окно
        segment = " ".join(words[start : start + size])  # сегмент из до 120 слов
        if segment:
            segments.append(segment)  # добавляем непустой
        if start + size >= len(words):  # дошли до конца — дальше не нужно
            break
    return segments


def probability(model, texts: list[str]) -> list[float]:  # вероятности класса 1 для списка текстов
    if not texts:  # пустой список
        return []
    try:
        classes = list(model.classes_)  # классы модели (могут быть [0, 1] или ['0', '1'])
        positive = classes.index(1) if 1 in classes else classes.index("1")  # индекс класса «фишинг»
        return [float(value) for value in model.predict_proba(texts)[:, positive]]  # вероятности класса 1
    except Exception as exc:  # ошибка вызова/несовпадение классов
        raise AnalysisError(f"Не удалось выполнить ML-анализ: {exc}") from exc


def _safe_num(value, default=0):  # безопасное числовое приведение: None/NaN/inf → default
    if value is None:  # None → default
        return default
    try:
        f = float(value)  # пробуем привести к float
    except (TypeError, ValueError):  # не число
        return default
    if math.isnan(f) or math.isinf(f):  # NaN или бесконечность
        return default
    return value  # возвращаем исходное значение (int/float)


def probability_single_dict(model, features: dict) -> float:  # вероятность фишинга для одного набора из 16 признаков
    try:
        row = {col: _safe_num(features.get(col), 0) for col in ELEMENT_FEATURE_COLUMNS}  # собираем словарь с защитой от None/NaN
        df = pd.DataFrame([row], columns=ELEMENT_FEATURE_COLUMNS)  # DataFrame с ТОЧНЫМ порядком колонок
        df = df.replace([float("inf"), float("-inf")], 0).fillna(0)  # подстраховка: inf/NaN → 0
        classes = list(model.classes_)  # классы модели
        positive = classes.index(1) if 1 in classes else classes.index("1")  # индекс положительного класса
        return float(model.predict_proba(df)[0, positive])  # вероятность класса 1
    except Exception as exc:  # ошибка инференса
        raise AnalysisError(
            f"Не удалось выполнить ML-анализ интерактивных элементов: {exc}"
        ) from exc


def mean(values: list[float]) -> float:  # среднее значение (0.0 для пустого списка)
    return sum(values) / len(values) if values else 0.0


def robust_peak(scores: list[float], top_k: int = 3) -> float:  # устойчивый «пик» по сегментам
    """Устойчивый пик: требует, чтобы и среднее по топ-k, и максимум были высокими."""
    if not scores:  # нет сегментов
        return 0.0
    top = sorted(scores, reverse=True)[:top_k]  # берём k наибольших вероятностей
    return (mean(top) * max(top)) ** 0.5  # геометрическое среднее(mean(top), max) — один выброс не решает


def level(value: Optional[int]) -> str:  # текстовый уровень по числовому проценту
    if value is None:  # значения нет
        return "—"
    if value < 40:  # ниже 40%
        return "низкий"
    if value < 75:  # 40–74%
        return "средний"
    return "высокий"  # >= 75%


def is_antibot(text: str) -> bool:  # детектор антибот-заглушек/CAPTCHA по маркерам в тексте
    lowered = text.lower()  # приводим к нижнему регистру
    markers = (  # типичные фразы антибота/CAPTCHA
        "запросы с вашего устройства похожи на автоматические",
        "подтвердите, что запросы отправляли вы",
        "checking your browser",
        "verify you are human",
        "captcha",
        "access denied",
        "enable javascript and cookies",
    )
    return any(marker in lowered for marker in markers)  # True, если встретился хотя бы один маркер


def _load_models():  # ленивая загрузка и кэширование двух ML-моделей
    global _TEXT_MODEL, _ELEMENT_MODEL  # кэши в глобальных переменных

    if _TEXT_MODEL is None:  # текстовая модель ещё не загружена
        text_model_path = BASE_DIR / "models" / "model.joblib"  # путь к текстовой модели
        try:
            _TEXT_MODEL = joblib.load(text_model_path)  # загружаем
        except Exception as exc:  # ошибка загрузки (нет файла, несовместимая версия sklearn и т.п.)
            raise AnalysisError(
                f"Не удалось загрузить текстовую модель: {exc}"
            ) from exc

    if _ELEMENT_MODEL is None:  # модель элементов ещё не загружена
        element_model_path = BASE_DIR / "models" / "element_model.joblib"  # путь ко второй модели
        if element_model_path.exists():  # если файл есть
            try:
                _ELEMENT_MODEL = joblib.load(element_model_path)  # загружаем
            except Exception as exc:  # ошибка загрузки
                raise AnalysisError(
                    f"Не удалось загрузить модель элементов: {exc}"
                ) from exc
        # если файла нет — _ELEMENT_MODEL останется None, и анализ всё равно пройдёт без неё

    return _TEXT_MODEL, _ELEMENT_MODEL  # возвращаем обе (вторая может быть None)


def analyze(target: str) -> AnalysisResult:  # главная функция: полный пайплайн анализа ссылки или файла
    path = Path(target).expanduser()  # превращаем строку в Path и разворачиваем ~
    fetched = read_file(path) if path.is_file() else SafeFetcher().fetch(target)  # если локальный файл — читаем; иначе грузим URL
    extracted = extract_content(fetched)  # извлекаем текст, элементы и 16 признаков
    original_word_count = len(extracted.text.split())  # число слов в исходном тексте (до перевода)

    text_model, element_model = _load_models()  # загружаем (или берём из кэша) обе модели

    def run_text_pipeline():  # поток 1: перевод + сегментация + текстовая модель + топ-фрагменты
        translated_text, translated_flag = translate_text_to_english(extracted.text)  # ru→en (если есть кириллица)
        segments = split_segments(translated_text)  # делим переведённый текст на сегменты
        if not segments:  # нет текста
            return None, None, [], translated_flag, []  # пустой результат

        scores = probability(text_model, segments)  # вероятность фишинга для каждого сегмента
        peak = robust_peak(scores, top_k=3)  # устойчивый пик по тексту
        top_scores = sorted(scores, reverse=True)[:3]  # три максимальных вероятности
        rhetoric = 0.7 * mean(top_scores) + 0.3 * mean(scores)  # формула риторики

        indexed = sorted(  # индексы топ-3 сегментов по убыванию вероятности
            enumerate(scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:3]

        top_segments: list[str] = []  # сами топ-3 фрагмента
        for idx, _score in indexed:  # берём текст соответствующего сегмента
            seg = " ".join(segments[idx].split())  # нормализуем пробелы
            if len(seg) > 200:  # ограничиваем длину
                seg = seg[:197].rstrip() + "..."  # обрезаем с многоточием
            top_segments.append(seg)

        if translated_flag and top_segments:  # если переводили на английский — возвращаем фрагменты обратно на русский
            top_segments = translate_segments_back_to_russian(top_segments)  # en→ru для читаемости в CLI
            top_segments = [  # после обратного перевода снова нормализуем и ограничиваем длину
                (" ".join(s.split())[:197].rstrip() + "...")
                if len(" ".join(s.split())) > 200
                else " ".join(s.split())
                for s in top_segments
            ]

        return peak, rhetoric, scores, translated_flag, top_segments  # возвращаем все результаты потока

    def run_element_pipeline():  # поток 2: структурная модель элементов
        if element_model is None or extracted.format != "html" or not extracted.element_features:  # модель есть и это HTML с признаками?
            return 0.0  # иначе 0
        return probability_single_dict(element_model, extracted.element_features)  # вероятность фишинга по 16 признакам

    with ThreadPoolExecutor(max_workers=2) as executor:  # запускаем оба потока параллельно
        text_future = executor.submit(run_text_pipeline)  # поток текстовой модели
        element_future = executor.submit(run_element_pipeline)  # поток модели элементов

        text_peak, rhetoric_score, text_scores, translated, top_text_segments = (  # ждём результат текстового потока
            text_future.result()
        )
        element_score = element_future.result()  # ждём результат потока элементов

    if text_scores is None or not text_scores:  # если текста для сегментов нет
        if element_score > 0 and extracted.format == "html":  # но это HTML и структурная модель что-то дала
            text_peak = 0.0  # текстового пика нет
            rhetoric_score = 0.0  # риторики нет
            text_scores = []  # пустой список скорингов
            top_text_segments = []  # фрагментов нет
        else:  # и текста, и элементов нет — анализировать нечего
            raise AnalysisError("В содержимом не найден текст для анализа")

    phishing_score = max(text_peak or 0.0, element_score or 0.0)  # итоговый фишинг = максимум из двух моделей

    word_count = len(extracted.text.split())  # число слов (после всех преобразований, но по сути то же)
    text_completeness = min(1.0, original_word_count / 200)  # полнота по тексту: 200+ слов = 1.0
    element_completeness = min(1.0, len(extracted.elements) / 5)  # полнота по элементам: 5+ элементов = 1.0
    certainty = mean([abs(score - 0.5) * 2 for score in text_scores]) if text_scores else 0.0  # уверенность модели (0..1)

    quality_score = (  # формула качества анализа (взвешенная сумма)
        0.55 * text_completeness
        + 0.15 * element_completeness
        + 0.30 * certainty
    )
    quality = round(quality_score * 100)  # в проценты

    insufficient = is_antibot(extracted.text) or (  # недостаточно данных, если антибот ИЛИ
        original_word_count < 40 and element_score < 0.5  # мало текста и структурная модель не уверена в фишинге
    )

    if insufficient:  # возвращаем результат с пометкой «недостаточно данных»
        return AnalysisResult(
            None,  # phishing
            None,  # rhetoric
            quality,  # quality
            None,  # overall
            "—",  # phishing_level
            "—",  # rhetoric_level
            level(quality),  # quality_level
            "—",  # overall_level
            "Недостаточно данных для достоверного вывода",  # verdict
            "insufficient_content",  # status
            translated,  # был ли перевод
            original_word_count,  # слов
            len(extracted.elements),  # элементов
            round(element_score * 100) if element_model else None,  # element_risk
            top_text_segments,  # фрагменты (если успели посчитать)
            fetched.screenshot_paths,  # скриншоты прокрутки (пусто для локальных файлов и не-HTML)
        )

    phishing = round(phishing_score * 100)  # % фишинга
    rhetoric = round((rhetoric_score or 0.0) * 100)  # % риторики
    overall = round(max(phishing_score, (rhetoric_score or 0.0) * 0.55) * 100)  # общий % (риторика с понижающим 0.55)

    if overall >= 75:  # порог высокого риска
        verdict = "Высокий риск мошенничества или манипуляции"
    elif overall >= 40:  # порог среднего риска
        verdict = "Нужна дополнительная проверка содержимого"
    else:  # низкий риск
        verdict = "Опасных сценариев не обнаружено"

    return AnalysisResult(  # финальный результат
        phishing,  # %
        rhetoric,  # %
        quality,  # %
        overall,  # %
        level(phishing),  # уровень фишинга
        level(rhetoric),  # уровень риторики
        level(quality),  # уровень качества
        level(overall),  # уровень общего
        verdict,  # вердикт
        "ok",  # статус
        translated,  # флаг перевода
        original_word_count,  # число слов
        len(extracted.elements),  # число элементов
        round(element_score * 100) if element_model else None,  # риск элементов
        top_text_segments,  # топ-фрагменты (уже на русском, если переводили)
        fetched.screenshot_paths,  # скриншоты прокрутки (пусто для локальных файлов и не-HTML)
    )