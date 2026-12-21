from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import pymupdf as fitz
import httpx
import joblib
from bs4 import BeautifulSoup
from docx import Document

from offline_translate import Translator


MAX_BYTES = 4 * 1024 * 1024
BASE_DIR = Path(__file__).resolve().parent

# Кэш переводчика, чтобы не переинициализировать модель при каждом вызове
_TRANSLATOR: Optional[Translator] = None
_TRANSLATOR_SOURCE_LANG: Optional[str] = None


class AnalysisError(Exception):
    pass


@dataclass
class FetchResult:
    content: bytes
    content_type: str
    source: str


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


class SafeFetcher:
    def __init__(self) -> None:
        self.headers = {
            "User-Agent": "Mozilla/5.0 (compatible; PodsiCLI/1.0; +local-content-analysis)"
        }

    @staticmethod
    def _validate_url(url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise AnalysisError("Поддерживаются только HTTP и HTTPS ссылки")
        if parsed.username or parsed.password:
            raise AnalysisError("Ссылки с учётными данными не поддерживаются")
        try:
            addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise AnalysisError("Не удалось определить адрес сайта") from exc
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                raise AnalysisError("Загрузка из локальных и служебных сетей запрещена")

    def fetch(self, url: str) -> FetchResult:
        current = url
        with httpx.Client(timeout=6.0, follow_redirects=False, headers=self.headers) as client:
            for redirects in range(4):
                self._validate_url(current)
                try:
                    with client.stream("GET", current) as response:
                        if response.status_code in {301, 302, 303, 307, 308}:
                            if redirects == 3:
                                raise AnalysisError("Слишком много перенаправлений")
                            location = response.headers.get("location")
                            if not location:
                                raise AnalysisError("Некорректное перенаправление")
                            current = urljoin(current, location)
                            continue
                        response.raise_for_status()
                        length = response.headers.get("content-length")
                        if length and int(length) > MAX_BYTES:
                            raise AnalysisError("Размер содержимого превышает 4 МБ")
                        chunks = []
                        size = 0
                        for chunk in response.iter_bytes():
                            size += len(chunk)
                            if size > MAX_BYTES:
                                raise AnalysisError("Размер содержимого превышает 4 МБ")
                            chunks.append(chunk)
                        return FetchResult(
                            content=b"".join(chunks),
                            content_type=response.headers.get("content-type", "").lower(),
                            source=current,
                        )
                except AnalysisError:
                    raise
                except (httpx.HTTPError, ValueError) as exc:
                    raise AnalysisError(f"Не удалось безопасно загрузить содержимое: {exc}") from exc
        raise AnalysisError("Не удалось загрузить содержимое")


def read_file(path: Path) -> FetchResult:
    try:
        if path.stat().st_size > MAX_BYTES:
            raise AnalysisError("Размер файла превышает 4 МБ")
        return FetchResult(path.read_bytes(), "", str(path.resolve()))
    except AnalysisError:
        raise
    except OSError as exc:
        raise AnalysisError(f"Не удалось прочитать файл: {exc}") from exc


def detect_format(data: bytes, content_type: str, source: str) -> str:
    suffix = Path(urlparse(source).path).suffix.lower()
    if data.startswith(b"%PDF") or "pdf" in content_type or suffix == ".pdf":
        return "pdf"
    if data.startswith(b"PK\x03\x04") and (suffix == ".docx" or "wordprocessingml" in content_type):
        return "docx"
    beginning = data[:2048].decode("utf-8", errors="ignore").lower()
    if "<html" in beginning or "<!doctype html" in beginning or "html" in content_type or suffix in {".html", ".htm"}:
        return "html"
    return "txt"


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "cp1251", "windows-1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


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

        soup = BeautifulSoup(decode_text(result.content), "html.parser")
        for node in soup(["script", "style", "noscript", "svg", "template"]):
            node.decompose()
        elements = []
        for node in soup.find_all(["a", "button", "input", "select", "textarea", "label", "summary", "option"]):
            target = node.get("href") or node.get("action") or node.get("placeholder") or node.get("value") or ""
            text = node.get_text(" ", strip=True)
            if not text and node.name == "input":
                text = node.get("aria-label") or node.get("placeholder") or node.get("value") or ""
            description = " ".join((text + " " + str(target)).split())
            if description:
                elements.append(InteractiveElement(node.name or "element", text, str(target)))
        return ExtractionResult(soup.get_text("\n", strip=True), elements, fmt)
    except AnalysisError:
        raise
    except Exception as exc:
        raise AnalysisError(f"Не удалось извлечь содержимое: {exc}") from exc


def _get_translator(source_lang: str = "ru") -> Translator:
    """Вернуть Translator с установленным языковым пакетом source_lang.

    Пакет скачивается один раз (в ~/.local/share/offline-translate) и далее
    используется полностью офлайн. Translator кэшируется на уровне модуля.
    """
    global _TRANSLATOR, _TRANSLATOR_SOURCE_LANG

    if _TRANSLATOR is not None and _TRANSLATOR_SOURCE_LANG == source_lang:
        return _TRANSLATOR

    models_dir = Path.home() / ".local" / "share" / "offline-translate"
    models_dir.mkdir(parents=True, exist_ok=True)

    try:
        translator = Translator(models_dir=str(models_dir))
    except Exception as exc:
        raise AnalysisError(f"Не удалось инициализировать offline-translate: {exc}") from exc

    # Устанавливаем языковой пакет только если его ещё нет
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


def translate_to_english(text: str, elements: list[InteractiveElement]) -> tuple[str, list[str], bool]:
    descriptions = [element.description() for element in elements]
    combined = "\n".join([text] + descriptions)
    needs_translation = any("\u0400" <= char <= "\u04ff" for char in combined)
    if not needs_translation:
        return text, descriptions, False

    translator = _get_translator("ru")

    def _translate_chunk(chunk: str) -> str:
        if not chunk.strip():
            return chunk
        try:
            result = translator.translate(chunk, target="en")
        except TypeError:
            # На случай, если конкретная версия библиотеки требует явный source
            result = translator.translate(chunk, source="ru", target="en")
        except Exception as exc:
            raise AnalysisError(f"Не удалось перевести фрагмент текста: {exc}") from exc
        return getattr(result, "text", str(result))

    # Переводим основной текст блоками, чтобы не перегружать модель
    text_blocks = translation_blocks([text], limit=2000)
    translated_text = "\n".join(_translate_chunk(block) for block in text_blocks)

    # Переводим описания интерактивных элементов
    translated_elements = [_translate_chunk(item) for item in descriptions]

    return translated_text, translated_elements, True


def split_segments(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    words = text.split()
    if not words:
        return []
    segments = []
    step = size - overlap
    for start in range(0, len(words), step):
        segment = " ".join(words[start:start + size])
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def level(value: Optional[int]) -> str:
    if value is None:
        return "—"
    if value < 35:
        return "низкий"
    if value < 70:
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


def analyze(target: str) -> AnalysisResult:
    path = Path(target).expanduser()
    fetched = read_file(path) if path.is_file() else SafeFetcher().fetch(target)
    extracted = extract_content(fetched)
    original_word_count = len(extracted.text.split())
    text, element_texts, translated = translate_to_english(extracted.text, extracted.elements)
    segments = split_segments(text)
    if not segments:
        raise AnalysisError("В содержимом не найден текст для анализа")

    model_path = BASE_DIR / "models" / "model.joblib"
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise AnalysisError(f"Не удалось загрузить существующую модель: {exc}") from exc

    text_scores = probability(model, segments)
    element_scores = probability(model, element_texts)
    phishing_score = max(max(text_scores), max(element_scores, default=0.0) * 0.95)
    top_scores = sorted(text_scores, reverse=True)[:3]
    rhetoric_score = 0.7 * mean(top_scores) + 0.3 * mean(text_scores)

    word_count = len(text.split())
    text_completeness = min(1.0, original_word_count / 200)
    element_completeness = min(1.0, len(extracted.elements) / 5)
    certainty = mean([abs(score - 0.5) * 2 for score in text_scores])
    quality_score = (
        0.55 * text_completeness
        + 0.15 * element_completeness
        + 0.10
        + 0.10
        + 0.10 * certainty
    )
    quality = round(quality_score * 100)
    insufficient = is_antibot(extracted.text) or original_word_count < 40

    if insufficient:
        return AnalysisResult(
            None, None, quality, None, "—", "—", level(quality), "—",
            "Недостаточно данных для достоверного вывода", "insufficient_content",
            translated, original_word_count, len(extracted.elements),
        )

    phishing = round(phishing_score * 100)
    rhetoric = round(rhetoric_score * 100)
    overall = round(max(phishing_score, rhetoric_score * 0.55) * 100)
    if overall >= 70:
        verdict = "Высокий риск мошенничества или манипуляции"
    elif overall >= 35:
        verdict = "Нужна дополнительная проверка содержимого"
    else:
        verdict = "Опасных сценариев не обнаружено"
    return AnalysisResult(
        phishing, rhetoric, quality, overall,
        level(phishing), level(rhetoric), level(quality), level(overall),
        verdict, "ok", translated, original_word_count, len(extracted.elements),
    )