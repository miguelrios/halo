"""IFEval's verifiable instructions, strict mode, in the standard library.

Ported from the rules of google-research's ``instruction_following_eval/instructions.py`` (Apache-2.0). Two
instruction types are not implemented because their reference needs nltk's sentence splitter or langdetect:
``length_constraints:number_sentences`` and ``language:response_language``; :func:`supported` says whether an item
uses only implemented ones. Word counts use ``\\w+`` tokens, as the reference's RegexpTokenizer does; capital-word
counts use a regex tokenizer in place of nltk's word_tokenize, and the two all-caps/all-lowercase checks skip the
reference's langdetect English test. Against the reference on GPT-4's published IFEval responses, 746 of 751
verdicts agree; the 5 that differ are short all-caps or lowercase answers langdetect calls non-English.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any


def _relation(value: int, target: int, relation: str) -> bool:
    if relation == "less than":
        return value < target
    if relation == "at least":
        return value >= target
    raise ValueError(f"unknown relation {relation!r}")


def keywords_existence(text: str, keywords: Sequence[str], **_: Any) -> bool:
    return all(re.search(re.escape(k), text, flags=re.IGNORECASE) for k in keywords)


def keywords_frequency(text: str, keyword: str, frequency: int, relation: str, **_: Any) -> bool:
    return _relation(len(re.findall(re.escape(keyword), text, flags=re.IGNORECASE)), frequency, relation)


def keywords_forbidden_words(text: str, forbidden_words: Sequence[str], **_: Any) -> bool:
    return not any(re.search(r"\b" + re.escape(w) + r"\b", text, flags=re.IGNORECASE) for w in forbidden_words)


def keywords_letter_frequency(text: str, letter: str, let_frequency: int, let_relation: str, **_: Any) -> bool:
    return _relation(text.lower().count(letter.lower()), let_frequency, let_relation)


def number_paragraphs(text: str, num_paragraphs: int, **_: Any) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", text)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == num_paragraphs


def number_words(text: str, num_words: int, relation: str, **_: Any) -> bool:
    return _relation(len(re.findall(r"\w+", text)), num_words, relation)


def nth_paragraph_first_word(text: str, num_paragraphs: int, nth_paragraph: int, first_word: str, **_: Any) -> bool:
    paragraphs = re.split(r"\n\n", text)
    count = sum(1 for p in paragraphs if p.strip())
    if nth_paragraph > count:
        return False
    paragraph = paragraphs[nth_paragraph - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        first += letter.lower()
    return count == num_paragraphs and first == first_word.lower()


def number_placeholders(text: str, num_placeholders: int, **_: Any) -> bool:
    return len(re.findall(r"\[.*?\]", text)) >= num_placeholders


def postscript(text: str, postscript_marker: str, **_: Any) -> bool:
    lowered = text.lower()
    if postscript_marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif postscript_marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + postscript_marker.lower() + r".*$"
    return bool(re.findall(pattern, lowered, flags=re.MULTILINE))


def number_bullet_lists(text: str, num_bullets: int, **_: Any) -> bool:
    bullets = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE) + re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
    return len(bullets) == num_bullets


def constrained_response(text: str, **_: Any) -> bool:
    stripped = text.strip()
    return any(option in stripped for option in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def number_highlighted_sections(text: str, num_highlights: int, **_: Any) -> bool:
    count = sum(1 for h in re.findall(r"\*[^\n\*]*\*", text) if h.strip("*").strip())
    count += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", text) if h.removeprefix("**").removesuffix("**").strip())
    return count >= num_highlights


def multiple_sections(text: str, section_spliter: str, num_sections: int, **_: Any) -> bool:
    sections = re.split(r"\s?" + section_spliter + r"\s?\d+\s?", text)
    return len(sections) - 1 >= num_sections


def json_format(text: str, **_: Any) -> bool:
    value = text.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(prefix)
    value = value.removesuffix("```").strip()
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def title(text: str, **_: Any) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", text))


def two_responses(text: str, **_: Any) -> bool:
    responses = text.split("******")
    valid = []
    for index, response in enumerate(responses):
        if not response.strip():
            if index not in (0, len(responses) - 1):
                return False
        else:
            valid.append(response)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def repeat_prompt(text: str, prompt_to_repeat: str, **_: Any) -> bool:
    return text.strip().lower().startswith(prompt_to_repeat.strip().lower())


def end_checker(text: str, end_phrase: str, **_: Any) -> bool:
    return text.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def capital_word_frequency(text: str, capital_frequency: int, capital_relation: str, **_: Any) -> bool:
    words = re.findall(r"\w+|[^\w\s]", text)
    return _relation(sum(1 for w in words if w.isupper()), capital_frequency, capital_relation)


def english_capital(text: str, **_: Any) -> bool:
    return text.isupper()


def english_lowercase(text: str, **_: Any) -> bool:
    return text.islower()


def no_comma(text: str, **_: Any) -> bool:
    return "," not in text


def quotation(text: str, **_: Any) -> bool:
    value = text.strip()
    return len(value) > 1 and value[0] == '"' and value[-1] == '"'


CHECKS: dict[str, Callable[..., bool]] = {
    "keywords:existence": keywords_existence,
    "keywords:frequency": keywords_frequency,
    "keywords:forbidden_words": keywords_forbidden_words,
    "keywords:letter_frequency": keywords_letter_frequency,
    "length_constraints:number_paragraphs": number_paragraphs,
    "length_constraints:number_words": number_words,
    "length_constraints:nth_paragraph_first_word": nth_paragraph_first_word,
    "detectable_content:number_placeholders": number_placeholders,
    "detectable_content:postscript": postscript,
    "detectable_format:number_bullet_lists": number_bullet_lists,
    "detectable_format:constrained_response": constrained_response,
    "detectable_format:number_highlighted_sections": number_highlighted_sections,
    "detectable_format:multiple_sections": multiple_sections,
    "detectable_format:json_format": json_format,
    "detectable_format:title": title,
    "combination:two_responses": two_responses,
    "combination:repeat_prompt": repeat_prompt,
    "startend:end_checker": end_checker,
    "change_case:capital_word_frequency": capital_word_frequency,
    "change_case:english_capital": english_capital,
    "change_case:english_lowercase": english_lowercase,
    "punctuation:no_comma": no_comma,
    "startend:quotation": quotation,
}


def supported(instruction_ids: Sequence[str]) -> bool:
    return all(i in CHECKS for i in instruction_ids)


def follow(text: str, instruction_ids: Sequence[str], kwargs: Sequence[Mapping[str, Any]]) -> list[bool]:
    """One verdict per instruction (strict: the response as written; an empty response follows nothing)."""
    if not text.strip():
        return [False] * len(instruction_ids)
    verdicts = []
    for instruction_id, kw in zip(instruction_ids, kwargs, strict=True):
        args = {k: v for k, v in (kw or {}).items() if v is not None}
        verdicts.append(bool(CHECKS[instruction_id](text, **args)))
    return verdicts
