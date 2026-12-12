from analyzers.ocr_sampler import choose_script, parse_osd
from schemas.document_schema import Language

EN, TA, HI = Language.ENGLISH, Language.TAMIL, Language.HINDI


def test_stamp_paper_first_page_does_not_decide():
    # Page 1 = English/Hindi stamp paper; deed body is Tamil.
    assert choose_script([EN, TA, TA]) is TA
    assert choose_script([HI, TA, TA]) is TA


def test_english_document_stays_english():
    assert choose_script([EN, EN, EN]) is EN


def test_tie_prefers_indic_script():
    assert choose_script([EN, TA, EN]) is TA


def test_failed_osd_votes_are_ignored():
    assert choose_script([EN, None, TA]) is TA
    assert choose_script([TA, None, None]) is TA  # only page one voted


def test_no_votes_defaults_to_english():
    assert choose_script([]) is EN
    assert choose_script([None, None]) is EN


def test_no_trustworthy_vote_uses_regional_fallback():
    assert choose_script([None, None, None], fallback=TA) is TA


def _osd(script: str, conf: float) -> str:
    return f"Page number: 0\nOrientation in degrees: 0\nScript: {script}\nScript confidence: {conf}\n"


def test_parse_osd_rejects_unmapped_and_low_confidence():
    assert parse_osd(_osd("Tamil", 1.11)) is TA
    assert parse_osd(_osd("Latin", 2.5)) is EN
    assert parse_osd(_osd("Arabic", 2.38)) is None  # unmapped: not English
    assert parse_osd(_osd("Japanese", 0.24)) is None
    assert parse_osd(_osd("Latin", 0.0)) is None  # noise
