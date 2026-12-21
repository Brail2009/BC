from __future__ import annotations

import ipaddress
import math
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import joblib
import pandas as pd
import pymupdf as fitz
from bs4 import BeautifulSoup
from docx import Document
from playwright.sync_api import (
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)

try:
    from lxml import html as lxml_html
except ImportError:
    lxml_html = None

from offline_translate import Translator


MAX_BYTES = 4 * 1024 * 1024
BASE_DIR = Path(__file__).resolve().parent

# Кэш переводчика, чтобы не переинициализировать модель при каждом вызове
_TRANSLATOR: Optional[Translator] = None
_TRANSLATOR_SOURCE_LANG: Optional[str] = None

# Кэш ML-моделей
_TEXT_MODEL = None
_ELEMENT_MODEL = None

# Признаки, на которых обучалась вторая модель (строгий порядок колонок)
ELEMENT_FEATURE_COLUMNS = [
    "form_count",
    "input_count",
    "has_password_field",
    "has_file_upload",
    "external_form_actions",
    "ip_form_actions",
    "hidden_inputs",
    "password_inputs",
    "autocomplete_off_inputs",
    "ip_links",
    "long_links",
    "external_iframes",
    "external_scripts",
    "redirect_count",
    "html_length",
    "text_length",
]

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|template)\b[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)


class AnalysisError(Exception):
    pass


@dataclass
class FetchResult:
    content: bytes
    content_type: str
    source: str
    redirect_count: int = 0


@dataclass
class InteractiveElement:
    tag: str
    text: str
    target: str = ""

    def description(self) -> str:
        return " ".join(part for part in (self.tag, self.text, self.target) if part).strip()


@dataclass
class ExtractionResult:
    text: str
    elements: list[InteractiveElement] = field(default_factory=list)
    format: str = "txt"
    element_features: dict = field(default_factory=dict)


@dataclass
class AnalysisResult:
    phishing: Optional[int]
    rhetoric: Optional[int]
    quality: int
    overall: Optional[int]
    phishing_level: str
    rhetoric_level: str
    quality_level: str
    overall_level: str
    verdict: str
    status: str
    translated: bool
    word_count: int
    element_count: int
    element_risk: Optional[int] = None


def _find_chrome_executable() -> Optional[str]:
    """Ищем локальный браузер, чтобы не требовать скачивания браузеров Playwright."""
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return None


class SafeFetcher:
    def __init__(self) -> None:
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            )
        }
        self.timeout_ms = 15_000

    @staticmethod
    def _validate_url(url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise AnalysisError("Поддерживаются только HTTP и HTTPS ссылки")
        if parsed.username or parsed.password:
            raise AnalysisError("Ссылки с учётными данными не поддерживаются")
        try:
            addresses = socket.getaddrinfo(
                parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM
            )
        except socket.gaierror as exc:
            raise AnalysisError("Не удалось определить адрес сайта") from exc
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                raise AnalysisError("Загрузка из локальных и служебных сетей запрещена")

    @staticmethod
    def _is_private_host(hostname: Optional[str]) -> bool:
        if not hostname:
            return True
        if hostname.lower() in {"localhost", "localhost.localdomain"}:
            return True
        try:
            ip = ipaddress.ip_address(hostname)
            return not ip.is_global
        except ValueError:
            return False

    def _build_non_html_result(
        self, response, final_url: str, redirect_count: int
    ) -> Optional[FetchResult]:
        content_type = (response.headers.get("content-type", "") or "").lower()
        suffix = Path(urlparse(final_url).path).suffix.lower()

        is_non_html = (
            "pdf" in content_type
            or "wordprocessingml" in content_type
            or "text/plain" in content_type
            or suffix in {".pdf", ".docx", ".txt"}
        )
        if not is_non_html:
            return None

        try:
            body = response.body()
        except PlaywrightError as exc:
            raise AnalysisError(f"Не удалось получить тело ответа: {exc}") from exc

        if len(body) > MAX_BYTES:
            raise AnalysisError("Размер содержимого превышает 4 МБ")

        return FetchResult(
            content=body,
            content_type=content_type,
            source=final_url,
            redirect_count=redirect_count,
        )

    def fetch(self, url: str) -> FetchResult:
        self._validate_url(url)

        launch_kwargs: dict = {
            "headless": True,
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        chrome_path = _find_chrome_executable()
        if chrome_path:
            launch_kwargs["executable_path"] = chrome_path

        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(**launch_kwargs)
            except PlaywrightError as exc:
                raise AnalysisError(
                    f"Не удалось запустить браузер для загрузки страницы: {exc}"
                ) from exc

            context = browser.new_context(
                user_agent=self.headers["User-Agent"],
                viewport={"width": 1280, "height": 900},
                accept_downloads=True,
            )
            page = context.new_page()

            nav_errors: list[AnalysisError] = []
            redirect_count = 0
            main_response = None

            def handle_route(route):
                request = route.request
                parsed = urlparse(request.url)

                if parsed.scheme not in {"http", "https"}:
                    route.abort()
                    return

                try:
                    is_main_navigation = (
                        request.is_navigation_request()
                        and request.frame == page.main_frame
                    )
                except PlaywrightError:
                    is_main_navigation = False

                if is_main_navigation:
                    try:
                        self._validate_url(request.url)
                    except AnalysisError as exc:
                        nav_errors.append(exc)
                        route.abort()
                        return
                elif self._is_private_host(parsed.hostname):
                    route.abort()
                    return

                route.continue_()

            def handle_response(response):
                nonlocal redirect_count, main_response
                try:
                    if not (
                        response.request.is_navigation_request()
                        and response.frame == page.main_frame
                    ):
                        return

                    if 300 <= response.status < 400:
                        redirect_count += 1
                        if redirect_count > 3:
                            nav_errors.append(AnalysisError("Слишком много перенаправлений"))
                            return
                        location = response.headers.get("location")
                        if not location:
                            nav_errors.append(AnalysisError("Некорректное перенаправление"))
                            return
                        target_url = urljoin(response.url, location)
                        try:
                            self._validate_url(target_url)
                        except AnalysisError as exc:
                            nav_errors.append(exc)
                            return
                    elif response.status >= 400:
                        nav_errors.append(
                            AnalysisError(
                                f"Не удалось безопасно загрузить содержимое: статус {response.status}"
                            )
                        )
                    else:
                        main_response = response
                except Exception:
                    pass

            page.on("response", handle_response)
            page.route("**/*", handle_route)

            try:
                page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            except PlaywrightTimeoutError:
                if not page.url or page.url == "about:blank":
                    context.close()
                    browser.close()
                    raise AnalysisError("Превышено время ожидания загрузки страницы")
            except PlaywrightError as exc:
                if nav_errors:
                    context.close()
                    browser.close()
                    raise nav_errors[0] from exc
                if main_response is not None:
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
                page.wait_for_load_state("networkidle", timeout=3000)
            except PlaywrightTimeoutError:
                pass

            if nav_errors:
                context.close()
                browser.close()
                raise nav_errors[0]

            final_url = page.url
            if not final_url or final_url.startswith("chrome-error://"):
                context.close()
                browser.close()
                raise AnalysisError("Не удалось загрузить страницу")

            self._validate_url(final_url)

            if main_response is not None:
                try:
                    non_html = self._build_non_html_result(
                        main_response, final_url, redirect_count
                    )
                except AnalysisError:
                    context.close()
                    browser.close()
                    raise
                if non_html is not None:
                    context.close()
                    browser.close()
                    return non_html

            html = page.content()
            content_bytes = html.encode("utf-8", errors="replace")
            if len(content_bytes) > MAX_BYTES:
                context.close()
                browser.close()
                raise AnalysisError("Размер содержимого превышает 4 МБ")

            content_type = "text/html; charset=utf-8"
            if main_response is not None:
                ct = main_response.headers.get("content-type")
                if ct:
                    content_type = ct.lower()

            context.close()
            browser.close()

            return FetchResult(
                content=content_bytes,
                content_type=content_type,
                source=final_url,
                redirect_count=redirect_count,
            )


def read_file(path: Path) -> FetchResult:
    try:
        if path.stat().st_size > MAX_BYTES:
            raise AnalysisError("Размер файла превышает 4 МБ")
        return FetchResult(
            content=path.read_bytes(),
            content_type="",
            source=str(path.resolve()),
            redirect_count=0,
        )
    except AnalysisError:
        raise
    except OSError as exc:
        raise AnalysisError(f"Не удалось прочитать файл: {exc}") from exc


def detect_format(data: bytes, content_type: str, source: str) -> str:
    suffix = Path(urlparse(source).path).suffix.lower()
    if data.startswith(b"%PDF") or "pdf" in content_type or suffix == ".pdf":
        return "pdf"
    if data.startswith(b"PK\x03\x04") and (
        suffix == ".docx" or "wordprocessingml" in content_type
    ):
        return "docx"
    beginning = data[:2048].decode("utf-8", errors="ignore").lower()
    if (
        "<html" in beginning
        or "<!doctype html" in beginning
        or "html" in content_type
        or suffix in {".html", ".htm"}
    ):
        return "html"
    return "txt"


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "cp1251", "windows-1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _is_ip(host: str) -> int:
    try:
        ipaddress.ip_address(host)
        return 1
    except ValueError:
        return 0


def extract_element_features(
    html_text: str, page_url: str, redirect_count: int = 0
) -> dict:
    """Извлекает 16 структурных признаков элементов так же, как при обучении."""
    html_trunc = html_text[:150_000]
    page_host = urlparse(page_url).hostname or ""
    html_clean = SCRIPT_STYLE_RE.sub(" ", html_trunc)

    # Парсим через lxml, если доступен, иначе через BeautifulSoup
    forms = inputs = anchors = iframes = scripts = None
    if lxml_html is not None:
        try:
            tree = lxml_html.fromstring(html_clean)
            forms = tree.xpath("//form")
            inputs = tree.xpath("//input")
            anchors = tree.xpath("//a[@href]")
            iframes = tree.xpath("//iframe[@src]")
            scripts = tree.xpath("//script[@src]")
        except Exception:
            tree = None

    if forms is None:
        soup = BeautifulSoup(html_clean, "html.parser")
        forms = soup.find_all("form")
        inputs = soup.find_all("input")
        anchors = soup.find_all("a", href=True)
        iframes = soup.find_all("iframe", src=True)
        scripts = soup.find_all("script", src=True)

        def get_attr(node, name):
            val = node.get(name)
            return val if isinstance(val, str) else ""
    else:
        def get_attr(node, name):
            val = node.get(name)
            return val or ""

    external_forms = 0
    ip_forms = 0
    for f in forms:
        action = get_attr(f, "action")
        if action:
            h = urlparse(action).hostname or ""
            if h and h != page_host:
                external_forms += 1
            if _is_ip(h):
                ip_forms += 1

    password_inputs = 0
    hidden_inputs = 0
    autocomplete_off = 0
    has_file = 0
    for inp in inputs:
        t = (get_attr(inp, "type") or "text").lower()
        if t == "password":
            password_inputs += 1
        elif t == "hidden":
            hidden_inputs += 1
        elif t == "file":
            has_file = 1
        if (get_attr(inp, "autocomplete")).lower() == "off":
            autocomplete_off += 1

    ip_links = 0
    long_links = 0
    for a in anchors:
        href = get_attr(a, "href")
        if len(href) > 100:
            long_links += 1
        h = urlparse(href).hostname or ""
        if _is_ip(h):
            ip_links += 1

    external_iframes = 0
    for i in iframes:
        src = get_attr(i, "src")
        if urlparse(src).hostname != page_host:
            external_iframes += 1

    external_scripts = 0
    for s in scripts:
        src = get_attr(s, "src")
        if urlparse(src).hostname != page_host:
            external_scripts += 1

    text_approx = TAG_RE.sub(" ", html_clean)
    text_length = len(text_approx)

    return {
        "form_count": len(forms),
        "input_count": len(inputs),
        "has_password_field": int(password_inputs > 0),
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
        "html_length": len(html_text.encode("utf-8", errors="ignore")),
        "text_length": text_length,
    }


def extract_content(result: FetchResult) -> ExtractionResult:
    fmt = detect_format(result.content, result.content_type, result.source)
    try:
        if fmt == "pdf":
            parts = []
            with fitz.open(stream=result.content, filetype="pdf") as document:
                for page in document:
                    parts.append(page.get_text("text"))
            return ExtractionResult("\n".join(parts), format=fmt)
        if fmt == "docx":
            from io import BytesIO

            document = Document(BytesIO(result.content))
            parts = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.extend(cell.text for cell in row.cells)
            return ExtractionResult("\n".join(parts), format=fmt)
        if fmt == "txt":
            return ExtractionResult(decode_text(result.content), format=fmt)

        decoded_html = decode_text(result.content)
        soup = BeautifulSoup(decoded_html, "html.parser")
        for node in soup(["script", "style", "noscript", "svg", "template"]):
            node.decompose()
        elements = []
        for node in soup.find_all(
            ["a", "button", "input", "select", "textarea", "label", "summary", "option"]
        ):
            target = (
                node.get("href")
                or node.get("action")
                or node.get("placeholder")
                or node.get("value")
                or ""
            )
            text = node.get_text(" ", strip=True)
            if not text and node.name == "input":
                text = (
                    node.get("aria-label")
                    or node.get("placeholder")
                    or node.get("value")
                    or ""
                )
            description = " ".join((text + " " + str(target)).split())
            if description:
                elements.append(
                    InteractiveElement(node.name or "element", text, str(target))
                )

        features = extract_element_features(
            decoded_html, result.source, result.redirect_count
        )

        return ExtractionResult(
            text=soup.get_text("\n", strip=True),
            elements=elements,
            format=fmt,
            element_features=features,
        )
    except AnalysisError:
        raise
    except Exception as exc:
        raise AnalysisError(f"Не удалось извлечь содержимое: {exc}") from exc


def _get_translator(source_lang: str = "ru") -> Translator:
    global _TRANSLATOR, _TRANSLATOR_SOURCE_LANG

    if _TRANSLATOR is not None and _TRANSLATOR_SOURCE_LANG == source_lang:
        return _TRANSLATOR

    models_dir = Path.home() / ".local" / "share" / "offline-translate"
    models_dir.mkdir(parents=True, exist_ok=True)

    try:
        translator = Translator(models_dir=str(models_dir))
    except Exception as exc:
        raise AnalysisError(f"Не удалось инициализировать offline-translate: {exc}") from exc

    try:
        installed = set(translator.installed_languages())
    except Exception:
        installed = set()

    if source_lang not in installed:
        try:
            translator.download(source_lang)
        except Exception as exc:
            raise AnalysisError(
                "Не удалось скачать языковой пакет offline-translate для "
                f"«{source_lang}». Проверьте доступ к dl.google.com или установите "
                "пакет вручную в директорию ~/.local/share/offline-translate."
            ) from exc

    _TRANSLATOR = translator
    _TRANSLATOR_SOURCE_LANG = source_lang
    return translator


def translation_blocks(texts: list[str], limit: int = 3500) -> list[str]:
    blocks = []
    current = ""
    for text in texts:
        remaining = text
        while remaining:
            available = limit - len(current) - 1
            if len(remaining) <= available:
                current = (current + "\n" + remaining).strip()
                break
            if current:
                blocks.append(current)
                current = ""
                continue
            cut = remaining.rfind(" ", 0, limit)
            if cut < limit // 2:
                cut = limit
            blocks.append(remaining[:cut])
            remaining = remaining[cut:].strip()
    if current:
        blocks.append(current)
    return blocks


def translate_text_to_english(text: str) -> tuple[str, bool]:
    """Переводит только видимый текст страницы (без описаний элементов)."""
    needs_translation = any("\u0400" <= char <= "\u04ff" for char in text)
    if not needs_translation:
        return text, False

    translator = _get_translator("ru")

    def _translate_chunk(chunk: str) -> str:
        if not chunk.strip():
            return chunk
        try:
            result = translator.translate(chunk, target="en")
        except TypeError:
            result = translator.translate(chunk, source="ru", target="en")
        except Exception as exc:
            raise AnalysisError(f"Не удалось перевести фрагмент текста: {exc}") from exc
        return getattr(result, "text", str(result))

    text_blocks = translation_blocks([text], limit=2000)
    translated_text = "\n".join(_translate_chunk(block) for block in text_blocks)
    return translated_text, True


def split_segments(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    words = text.split()
    if not words:
        return []
    segments = []
    step = size - overlap
    for start in range(0, len(words), step):
        segment = " ".join(words[start : start + size])
        if segment:
            segments.append(segment)
        if start + size >= len(words):
            break
    return segments


def probability(model, texts: list[str]) -> list[float]:
    if not texts:
        return []
    try:
        classes = list(model.classes_)
        positive = classes.index(1) if 1 in classes else classes.index("1")
        return [float(value) for value in model.predict_proba(texts)[:, positive]]
    except Exception as exc:
        raise AnalysisError(f"Не удалось выполнить ML-анализ: {exc}") from exc


def probability_single_dict(model, features: dict) -> float:
    try:
        row = {col: features.get(col, 0) for col in ELEMENT_FEATURE_COLUMNS}
        df = pd.DataFrame([row], columns=ELEMENT_FEATURE_COLUMNS)
        classes = list(model.classes_)
        positive = classes.index(1) if 1 in classes else classes.index("1")
        return float(model.predict_proba(df)[0, positive])
    except Exception as exc:
        raise AnalysisError(
            f"Не удалось выполнить ML-анализ интерактивных элементов: {exc}"
        ) from exc


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def robust_peak(scores: list[float], top_k: int = 3) -> float:
    """Устойчивый пик: требует, чтобы и среднее по топ-k, и максимум были высокими."""
    if not scores:
        return 0.0
    top = sorted(scores, reverse=True)[:top_k]
    return (mean(top) * max(top)) ** 0.5


def level(value: Optional[int]) -> str:
    if value is None:
        return "—"
    if value < 40:
        return "низкий"
    if value < 75:
        return "средний"
    return "высокий"


def is_antibot(text: str) -> bool:
    lowered = text.lower()
    markers = (
        "запросы с вашего устройства похожи на автоматические",
        "подтвердите, что запросы отправляли вы",
        "checking your browser",
        "verify you are human",
        "captcha",
        "access denied",
        "enable javascript and cookies",
    )
    return any(marker in lowered for marker in markers)


def _load_models():
    global _TEXT_MODEL, _ELEMENT_MODEL

    if _TEXT_MODEL is None:
        text_model_path = BASE_DIR / "models" / "model.joblib"
        try:
            _TEXT_MODEL = joblib.load(text_model_path)
        except Exception as exc:
            raise AnalysisError(
                f"Не удалось загрузить текстовую модель: {exc}"
            ) from exc

    if _ELEMENT_MODEL is None:
        element_model_path = BASE_DIR / "models" / "element_model.joblib"
        if element_model_path.exists():
            try:
                _ELEMENT_MODEL = joblib.load(element_model_path)
            except Exception as exc:
                raise AnalysisError(
                    f"Не удалось загрузить модель элементов: {exc}"
                ) from exc

    return _TEXT_MODEL, _ELEMENT_MODEL


def analyze(target: str) -> AnalysisResult:
    path = Path(target).expanduser()
    fetched = read_file(path) if path.is_file() else SafeFetcher().fetch(target)
    extracted = extract_content(fetched)
    original_word_count = len(extracted.text.split())

    text_model, element_model = _load_models()

    def run_text_pipeline():
        translated_text, translated_flag = translate_text_to_english(extracted.text)
        segments = split_segments(translated_text)
        if not segments:
            return None, None, [], translated_flag
        scores = probability(text_model, segments)
        peak = robust_peak(scores, top_k=3)
        top_scores = sorted(scores, reverse=True)[:3]
        rhetoric = 0.7 * mean(top_scores) + 0.3 * mean(scores)
        return peak, rhetoric, scores, translated_flag

    def run_element_pipeline():
        if element_model is None or extracted.format != "html" or not extracted.element_features:
            return 0.0
        return probability_single_dict(element_model, extracted.element_features)

    with ThreadPoolExecutor(max_workers=2) as executor:
        text_future = executor.submit(run_text_pipeline)
        element_future = executor.submit(run_element_pipeline)

        text_peak, rhetoric_score, text_scores, translated = text_future.result()
        element_score = element_future.result()

    if text_scores is None or not text_scores:
        # Если текста нет, но есть HTML-элементы, всё равно можем оценить элементы
        if element_score > 0 and extracted.format == "html":
            text_peak = 0.0
            rhetoric_score = 0.0
            text_scores = []
        else:
            raise AnalysisError("В содержимом не найден текст для анализа")

    phishing_score = max(text_peak or 0.0, element_score or 0.0)

    word_count = len(extracted.text.split())
    text_completeness = min(1.0, original_word_count / 200)
    element_completeness = min(1.0, len(extracted.elements) / 5)
    certainty = mean([abs(score - 0.5) * 2 for score in text_scores]) if text_scores else 0.0

    quality_score = (
        0.55 * text_completeness
        + 0.15 * element_completeness
        + 0.30 * certainty
    )
    quality = round(quality_score * 100)

    insufficient = is_antibot(extracted.text) or (
        original_word_count < 40 and element_score < 0.5
    )

    if insufficient:
        return AnalysisResult(
            None,
            None,
            quality,
            None,
            "—",
            "—",
            level(quality),
            "—",
            "Недостаточно данных для достоверного вывода",
            "insufficient_content",
            translated,
            original_word_count,
            len(extracted.elements),
            round(element_score * 100) if element_model else None,
        )

    phishing = round(phishing_score * 100)
    rhetoric = round((rhetoric_score or 0.0) * 100)
    overall = round(max(phishing_score, (rhetoric_score or 0.0) * 0.55) * 100)

    if overall >= 70:
        verdict = "Высокий риск мошенничества или манипуляции"
    elif overall >= 40:
        verdict = "Нужна дополнительная проверка содержимого"
    else:
        verdict = "Опасных сценариев не обнаружено"

    return AnalysisResult(
        phishing,
        rhetoric,
        quality,
        overall,
        level(phishing),
        level(rhetoric),
        level(quality),
        level(overall),
        verdict,
        "ok",
        translated,
        original_word_count,
        len(extracted.elements),
        round(element_score * 100) if element_model else None,
    )