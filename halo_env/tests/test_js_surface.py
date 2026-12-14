"""Golden test of the workflow-mode surface (js_surface). js-v3 (lead C5, 12-01) is js-v2 plus one block: the
models.classify declaration saying `questions` maps question ids to questions. Any change to the system prompt must
bump JS_SURFACE_VERSION and the pinned sha256 below."""

from __future__ import annotations

import hashlib

from halo_env import js_surface

JS_V2_SHA256 = "6dc9dbef3744bcf837847a9c956d12f08ea4ca4cfaca081e6ed77d752e02fd4a"
JS_V3_SHA256 = "4af6e8e47384d20c44f698f0431ebd88e8b98a82fa5473b5cb23375c59ab3138"

DECLARATION = """\
declare const models: {
  /** `questions` maps each question id to a question: an object, not an array. `answers` uses the same ids. */
  classify(model: typeof JUDGE, context: { state: object; questions: { [id: string]: { type: "choice" | "score" | "bool"; \
instructions: string; criteria: object | string[] } } }): Promise<{ answers: { [id: string]: { type: "choice" | "score" | \
"bool"; choice?: string; probabilities?: { [label: string]: number }; confidence?: number; score?: number; \
probability?: number } }; stopReason: string; errorMessage?: string }>;
};"""
BLOCK = f" Its declaration:\n```ts\n{DECLARATION}\n```"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_js_v3_prompt_is_pinned():
    assert js_surface.JS_SURFACE_VERSION == "js-v3"
    assert js_surface.CLASSIFY_DECLARATION == DECLARATION
    assert _sha(js_surface.JS_SYSTEM_PROMPT) == JS_V3_SHA256


def test_js_v3_is_js_v2_plus_only_the_classify_declaration():
    prompt = js_surface.JS_SYSTEM_PROMPT
    assert prompt.count(BLOCK) == 1
    assert prompt.index(BLOCK) < prompt.index("- `return` the run's result")  # it closes the classify bullet
    assert _sha(prompt.replace(BLOCK, "")) == JS_V2_SHA256


def test_the_declaration_keys_questions_and_answers_by_id():
    assert "questions: { [id: string]: {" in DECLARATION and "answers: { [id: string]: {" in DECLARATION
    assert "not an array" in DECLARATION and "typesafe" not in DECLARATION
