"""Shared parsing for search actions, memory updates, and final answers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

PARSER_VERSION = "memcredit-strict-boxed-v1"
ASSISTANT_START = "<|im_start|>assistant\n"
ASSISTANT_END = "<|im_end|>"


@dataclass(frozen=True)
class ParseResult:
    valid: bool
    answer: str
    reason: str
    final_assistant: str
    parser_version: str = PARSER_VERSION


def _extract_tags(text, tag):
    starts = [m.start() for m in re.finditer(f"<{tag}>", text)]
    ends = [m.start() for m in re.finditer(f"</{tag}>", text)]
    if len(starts) != len(ends) or any(a >= b for a, b in zip(starts, ends)):
        return []
    return [value.strip() for value in re.findall(f"<{tag}>(.*?)</{tag}>", text, re.DOTALL)]


def extract_tool_calls(text: str) -> list[str]:
    return _extract_tags(text, "tool_call")


def extract_memory(text: str) -> str:
    memories = _extract_tags(text, "memory")
    return memories[0] if memories else ""


def _assistant_responses(text: str) -> tuple[list[str], str | None]:
    responses: list[str] = []
    cursor = 0
    while True:
        start = text.find(ASSISTANT_START, cursor)
        if start < 0:
            break
        content_start = start + len(ASSISTANT_START)
        end = text.find(ASSISTANT_END, content_start)
        if end < 0:
            return responses, "unterminated assistant response"
        responses.append(text[content_start:end].strip())
        cursor = end + len(ASSISTANT_END)
    return responses, None


def _last_boxed(response: str) -> tuple[str | None, int]:
    starts = [response.rfind("\\boxed{"), response.rfind("\\fbox{")]
    start = max(starts)
    if start < 0:
        return None, -1
    open_brace = response.find("{", start)
    depth = 0
    for index in range(open_brace, len(response)):
        if response[index] == "{":
            depth += 1
        elif response[index] == "}":
            depth -= 1
            if depth == 0:
                return response[open_brace + 1 : index].strip(), start
    return None, start


def parse_strict_answer(text: str, *, eos_token: str | None = ASSISTANT_END) -> ParseResult:
    """Parse a non-empty final boxed answer from the final assistant response."""

    if eos_token and not text.rstrip().endswith(eos_token):
        return ParseResult(False, "", "not end with eos token", "")
    responses, error = _assistant_responses(text)
    if error:
        return ParseResult(False, "", error, responses[-1] if responses else "")
    if not responses:
        return ParseResult(False, "", "no assistant response found", "")

    for response_index, response in enumerate(responses):
        if response.count("<think>") != response.count("</think>"):
            return ParseResult(False, "", "unpaired think tags", responses[-1])
        if response_index == 0 and "<think>" not in response:
            return ParseResult(False, "", "first assistant response is missing think tags", responses[-1])
        if response.count("<tool_call>") != response.count("</tool_call>"):
            return ParseResult(False, "", "unpaired tool_call tags", responses[-1])
        if response_index == 0:
            for payload in re.findall(r"<tool_call>(.*?)</tool_call>", response, re.DOTALL):
                try:
                    parsed = json.loads(payload.strip())
                except json.JSONDecodeError:
                    return ParseResult(False, "", "tool_call is not valid JSON", responses[-1])
                if not isinstance(parsed, dict) or "name" not in parsed or "arguments" not in parsed:
                    return ParseResult(False, "", "tool_call is missing name or arguments", responses[-1])

    final = responses[-1]
    answer, box_position = _last_boxed(final)
    if answer is None:
        return ParseResult(False, "", "final assistant response is missing a balanced box", final)
    think_end = final.rfind("</think>")
    if think_end < 0 or box_position < think_end + len("</think>"):
        return ParseResult(False, "", "boxed answer must occur after </think>", final)
    if not answer:
        return ParseResult(False, "", "boxed answer is empty", final)
    return ParseResult(True, answer, "ok", final)
