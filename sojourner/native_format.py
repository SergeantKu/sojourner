"""DeepSeek-R1 native tool-call transcript format.

Shared by SFT rendering (train/train_lora.py), local inference
(sojourner/local_hf.py) and unit tests. One consistent protocol:

  prompt   : <|begin_of_sentence|>{system}<|User|>{task}<|Assistant|>
  call     : <|tool_calls_begin|><|tool_call_begin|>function<|tool_sep|>{name}\\n```json\\n{args}\\n```<|tool_call_end|><|tool_calls_end|><|end_of_sentence|>
  results  : <|tool_outputs_begin|><|tool_output_begin|>{result}<|tool_output_end|>...<|tool_outputs_end|><|end_of_sentence|>
  answer   : <|Assistant|>{text}<|end_of_sentence|>
"""

from __future__ import annotations

import json
import re

from .llm import ToolCall

BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>"
USER = "<\uff5cUser\uff5c>"
ASSISTANT = "<\uff5cAssistant\uff5c>"
TOOL_CALLS_BEGIN = "<\uff5ctool\u2581calls\u2581begin\uff5c>"
TOOL_CALLS_END = "<\uff5ctool\u2581calls\u2581end\uff5c>"
TOOL_CALL_BEGIN = "<\uff5ctool\u2581call\u2581begin\uff5c>"
TOOL_CALL_END = "<\uff5ctool\u2581call\u2581end\uff5c>"
TOOL_SEP = "<\uff5ctool\u2581sep\uff5c>"
TOOL_OUTPUTS_BEGIN = "<\uff5ctool\u2581outputs\u2581begin\uff5c>"
TOOL_OUTPUTS_END = "<\uff5ctool\u2581outputs\u2581end\uff5c>"
TOOL_OUTPUT_BEGIN = "<\uff5ctool\u2581output\u2581begin\uff5c>"
TOOL_OUTPUT_END = "<\uff5ctool\u2581output\u2581end\uff5c>"

_CALL_RE = re.compile(
    re.escape(TOOL_CALL_BEGIN) + r"function" + re.escape(TOOL_SEP)
    + r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\n?```json\s*\n?(.*?)\n?```\s*"
    + re.escape(TOOL_CALL_END),
    re.S,
)

# Imitated chat-template role markers (fullwidth-bar angle tokens) that leak
# into generated text. The token body is restricted to the characters that
# actually appear in template markers (letters, digits, underscore, the bar
# and the ▁ word-boundary char). The old `[^<>]` body wrongly matched real
# prose like "a <｜ b 且 c > d" (a fullwidth-bar less-than followed by a real
# greater-than) and silently deleted it, corrupting the answer.
_ROLE_ARTIFACT_RE = re.compile(r"<\uff5c[A-Za-z0-9_\u2581\uff5c]{0,48}?>")


def render_segments(messages: list[dict]) -> list[tuple[str, bool]]:
    """Render as ``(text, trainable)`` segments; only assistant turns are trainable.

    Concatenating the segment texts (plus ``ASSISTANT`` when a generation
    prompt is wanted) equals :func:`render_transcript`. SFT can tokenize each
    segment separately and set labels to -100 for non-trainable ones.
    """
    segments: list[tuple[str, bool]] = [(BOS, False)]
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "system":
            segments.append((message.get("content") or "", False))
        elif role == "user":
            segments.append((USER + (message.get("content") or ""), False))
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            text = message.get("content") or ""
            if calls:
                parts = [ASSISTANT + text + TOOL_CALLS_BEGIN]
                for call in calls:
                    fn = call.get("function", call)
                    arguments = fn.get("arguments", "{}")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    parts.append(TOOL_CALL_BEGIN + "function" + TOOL_SEP + f"{fn.get('name', '')}\n"
                                 "```json\n" + arguments + "\n```" + TOOL_CALL_END)
                parts.append(TOOL_CALLS_END + EOS)
                segments.append(("".join(parts), True))
            else:
                segments.append((ASSISTANT + text + EOS, True))
        elif role == "tool":
            outputs: list[str] = []
            while i < len(messages) and messages[i].get("role") == "tool":
                outputs.append(messages[i].get("content") or "")
                i += 1
            joined = "\n".join(TOOL_OUTPUT_BEGIN + output + TOOL_OUTPUT_END for output in outputs)
            segments.append((TOOL_OUTPUTS_BEGIN + joined + TOOL_OUTPUTS_END + EOS, False))
            continue
        i += 1
    return segments


def render_transcript(messages: list[dict], add_generation_prompt: bool = False) -> str:
    text = "".join(segment for segment, _ in render_segments(messages))
    if add_generation_prompt:
        text += ASSISTANT
    return text


def split_reasoning(text: str) -> tuple[str, str]:
    """Split a DeepSeek-R1 style ``<think>…</think>`` chain from the answer.

    The R1 distill checkpoint emits the reasoning block *first*, before the
    answer, so only a ``<think>`` at the very start of the text (after any
    leading whitespace) is a real chain. A ``<think>`` that appears after
    content is the model *mentioning* the tag in prose (e.g. discussing the
    think marker itself); treating it as a chain would swallow the whole
    answer, so it is left in place as ordinary text.
    """
    stripped = text.lstrip()
    lead = len(text) - len(stripped)
    if not stripped.startswith("<think>"):
        return "", text
    start = lead
    end = text.find("</think>", start + len("<think>"))
    if end == -1:  # truncated generation: everything after is still thinking
        return text[start + len("<think>"):].strip(), ""
    reasoning = text[start + len("<think>"):end].strip()
    # A later <think> block in the answer body is prose, not a second chain;
    # strip only the leading chain and leave the rest intact.
    return reasoning, text[end + len("</think>"):].strip()


def parse_assistant_output(text: str) -> tuple[str, str, list[ToolCall]]:
    """Return (reasoning, content, tool_calls)."""
    reasoning, rest = split_reasoning(text)
    content, calls = parse_assistant_text(rest)
    return reasoning, content, calls


def parse_assistant_text(text: str) -> tuple[str, list[ToolCall]]:
    """Split generated text into plain content and parsed tool calls."""
    text = text.split(EOS)[0]
    marker = text.find(TOOL_CALLS_BEGIN)
    head = text[:marker] if marker != -1 else text
    # <think> chains are handled by split_reasoning / parse_assistant_output
    head = head.replace("<think>", "").replace("</think>", "")
    # strip chat-template role artifacts the model sometimes imitates
    # (e.g. "<｜Assistant｜>", "<｜en｜Sojourner｜<｜ja｜>")
    head = _ROLE_ARTIFACT_RE.sub("", head).strip()
    calls: list[ToolCall] = []
    for match in _CALL_RE.finditer(text):
        name, raw = match.group(1), match.group(2).strip()
        try:
            arguments = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            arguments = {"_raw_arguments": raw}
        if not isinstance(arguments, dict):
            arguments = {"value": arguments}
        calls.append(ToolCall(id=f"call_{len(calls) + 1}", name=name, arguments=arguments))
    if not calls and TOOL_CALLS_BEGIN in text:
        # Lenient fallback: small models sometimes emit an unterminated or
        # otherwise malformed tool-call block. Recover what we can instead of
        # silently returning an empty step.
        calls = _lenient_tool_calls(text)
    return head, calls


def _lenient_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for chunk in text.split(TOOL_CALL_BEGIN)[1:]:
        chunk = chunk.split(TOOL_CALL_END)[0].split(TOOL_CALLS_BEGIN)[0]
        if TOOL_SEP not in chunk:
            continue
        _, _, rest = chunk.partition(TOOL_SEP)
        first_line, _, body = rest.partition("\n")
        name = first_line.replace("function", " ", 1).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            continue
        raw = body.strip()
        if raw.startswith("```"):
            raw = raw.removeprefix("```json").removeprefix("```").strip()
        arguments = _longest_json_object(raw)
        if arguments is None:
            arguments = {"_raw_arguments": raw}
        calls.append(ToolCall(id=f"call_{len(calls) + 1}", name=name, arguments=arguments))
    return calls


def _longest_json_object(raw: str) -> dict | None:
    """Best-effort: parse the longest valid JSON object prefix of *raw*."""
    for end in range(len(raw), 0, -1):
        snippet = raw[:end]
        if snippet[-1] not in "}]":
            continue
        try:
            value = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
        return {"value": value}
    return None
