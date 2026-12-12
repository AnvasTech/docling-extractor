"""Lightweight OCR sampling for classification (language + handwriting).

Renders a few pages and runs Tesseract in two passes:
  1. OSD (orientation & script detection) — identifies the script so the
     right traineddata is used without OCRing in every language.
  2. `image_to_data` with the script's language pack — yields text plus a
     mean word confidence, which the classifier uses both for language
     detection and as a handwriting signal (printed text OCRs with high
     confidence; handwriting collapses it).

Never used for full extraction — sampling only.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass

from core.config import settings
from core.languages import OSD_SCRIPTS, TESSERACT_CODES
from schemas.document_schema import Language


@dataclass
class PageSample:
    text: str
    confidence: float  # mean word confidence 0..1 (0 when nothing recognized)


def available() -> bool:
    try:
        import pytesseract  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


# OSD "Script confidence" below this is noise (handwritten Tamil deeds come
# back as Arabic/Japanese/Fraktur/Latin at 0.00-0.3).
_MIN_SCRIPT_CONF = 0.5


def parse_osd(osd: str) -> Language | None:
    """Script vote from Tesseract OSD output; None when unmapped or low-confidence.

    Unmapped scripts used to fall back to English, which turned Tamil deeds
    misread as "Arabic"/"Japanese" into English documents.
    """
    script, conf = None, 0.0
    for line in osd.splitlines():
        if line.startswith("Script:"):
            script = line.split(":", 1)[1].strip()
        elif line.startswith("Script confidence:"):
            try:
                conf = float(line.split(":", 1)[1].strip())
            except ValueError:
                conf = 0.0
    if script is None or conf < _MIN_SCRIPT_CONF:
        return None
    return OSD_SCRIPTS.get(script)


def _detect_script(image_path: str) -> Language | None:
    """OSD script of one page; None when OSD fails or is not trustworthy."""
    import pytesseract

    try:
        return parse_osd(pytesseract.image_to_osd(image_path))
    except Exception:  # noqa: BLE001 - OSD fails on sparse/noisy pages
        return None


def _fallback_language() -> Language:
    try:
        return Language(settings.fallback_language)
    except ValueError:
        return Language.ENGLISH


def choose_script(votes: list[Language | None], fallback: Language = Language.ENGLISH) -> Language:
    """Pick the document's script from per-page OSD votes (first page first).

    Indian deeds open on stamp paper printed in English/Hindi, so page one's
    script says nothing about the deed's language: inner pages decide when they
    have a vote. Among votes, the most common wins; a tie prefers a non-English
    script (an Indic deed with an English schedule is still an Indic deed).
    Falls back to page one, then `fallback` (the deployment's regional
    language — the sample is then OCR'd with `<fallback>+eng`, and the final
    language is read off the recognised characters, so English text still
    comes out English).
    """
    inner = [v for v in votes[1:] if v is not None]
    pool = inner or [v for v in votes[:1] if v is not None]
    if not pool:
        return fallback
    counts: dict[Language, int] = {}
    for v in pool:
        counts[v] = counts.get(v, 0) + 1
    return max(counts, key=lambda lang: (counts[lang], lang is not Language.ENGLISH))


def _ocr_with_confidence(image_path: str, lang: Language) -> PageSample:
    import pytesseract

    code = TESSERACT_CODES.get(lang, "eng")
    tess_lang = code if code == "eng" else f"{code}+eng"
    try:
        data = pytesseract.image_to_data(
            image_path, lang=tess_lang, output_type=pytesseract.Output.DICT
        )
    except Exception:  # noqa: BLE001 - missing traineddata → plain english pass
        data = pytesseract.image_to_data(
            image_path, lang="eng", output_type=pytesseract.Output.DICT
        )

    words: list[str] = []
    confs: list[float] = []
    for word, conf in zip(data.get("text", []), data.get("conf", [])):
        try:
            c = float(conf)
        except (TypeError, ValueError):
            continue
        if c < 0 or not str(word).strip():
            continue  # -1 = non-word boxes
        words.append(str(word))
        confs.append(c)

    mean = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return PageSample(text=" ".join(words), confidence=round(mean, 3))


def sample(path: str, indices: list[int]) -> dict[int, PageSample]:
    """OCR a few pages; best-effort, returns {} when tesseract is missing.

    OSD (script detection) runs on every sampled page in parallel and
    choose_script() picks the document's script — detecting on page one alone
    called Tamil deeds "English" because their first page is the English/Hindi
    stamp paper, and then OCR'd every Tamil page with the English model. The
    pages then OCR in parallel with the chosen script's language pack.
    """
    if not available():
        return {}
    import os
    from concurrent.futures import ThreadPoolExecutor

    import fitz

    valid: list[int] = []
    paths: list[str] = []
    doc = fitz.open(path)
    try:
        for i in indices:
            if not (0 <= i < doc.page_count):
                continue
            pix = doc.load_page(i).get_pixmap(dpi=settings.lang_sample_dpi)
            img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            img.close()
            pix.save(img.name)
            valid.append(i)
            paths.append(img.name)
    finally:
        doc.close()

    out: dict[int, PageSample] = {}
    try:
        if not valid:
            return out
        workers = max(1, min(len(valid), settings.ocr_page_workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fallback = _fallback_language()
            script_lang = choose_script(list(pool.map(_detect_script, paths)), fallback=fallback)
            # OSD often calls handwritten Tamil "Latin". An English vote is cheap
            # to double-check: OCR with `<regional>+eng`, and the language is
            # then read off the characters actually recognised (English pages
            # still come out Latin).
            if script_lang is Language.ENGLISH:
                script_lang = fallback
            results = list(pool.map(lambda p: _ocr_with_confidence(p, script_lang), paths))
        out = dict(zip(valid, results))
    finally:
        for p in paths:
            try:
                os.unlink(p)
            except OSError:
                pass
    return out
