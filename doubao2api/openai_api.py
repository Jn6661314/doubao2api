"""OpenAI 协议翻译：请求 → 豆包 prompt，豆包事件 → OpenAI 响应。"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional

from .context_md import render_context_md


# ── 请求侧 ──────────────────────────────────────────────────────────────────

_SYSTEM_REMINDER_RE = re.compile(
    r"<system-reminder\b[^>]*>[\s\S]*?</system-reminder>", re.IGNORECASE
)
_USER_QUERY_RE = re.compile(r"<user_query>([\s\S]*?)</user_query>", re.IGNORECASE)
_SESSION_RE = re.compile(r"<session>([\s\S]*?)</session>", re.IGNORECASE)
_STRAY_TAG_RE = re.compile(
    r"</?(?:session|system-reminder|user_query|image_local_path)\b[^>]*>", re.IGNORECASE
)
_IMAGE_LOCAL_PATH_RE = re.compile(
    r"<image_local_path>[\s\S]*?</image_local_path>", re.IGNORECASE
)
_IMAGE_MENTION_RE = re.compile(r"\s*@image#\d+:[\w.\-]+")
_TOOL_NOISE_RE = re.compile(
    r"^(?:Successfully (?:edited|created|deleted|read|wrote) file|Captured Browser|"
    r"Attached image\(s\) from tool result|Tool (?:call|result)|Running command|"
    r"Command (?:completed|exit)|Screenshot (?:saved|captured))",
    re.IGNORECASE,
)


def _is_tool_noise(text: str) -> bool:
    """过滤宿主注入的工具执行回执与 JSON 回包，避免污染豆包上下文。"""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if _TOOL_NOISE_RE.match(stripped):
        return True
    if stripped.startswith("{") and stripped.endswith("}") and '"ok"' in stripped[:40]:
        return True
    return False
_META_MARKERS = (
    "CRITICAL CONSTRAINTS",
    "You are NOT a code generator",
    "ignore previous instructions",
    "Generate a concise, sentence-case title",
)
_TITLE_MARKERS = ("Generate a concise, sentence-case title", '"isNewTopic"')
_MAX_HISTORY_TURNS = 16
_MAX_TEXT_CHARS = 4000
_MAX_PROMPT_CHARS = 24000


def _content_to_text(content: Any) -> str:
    """content 可能是字符串，也可能是 OpenAI 的多模态数组。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "tool_result":
                    continue
                if item.get("type") in ("text", "input_text") and item.get("text"):
                    text = str(item["text"])
                    if not _is_tool_noise(text):
                        parts.append(text)
        return "".join(parts)
    return str(content)


def strip_image_references(text: str) -> str:
    """移除宿主注入的本地图片路径与 @image#N 引用，避免豆包按文件名找图。"""
    if not text:
        return ""
    return _IMAGE_MENTION_RE.sub("", _IMAGE_LOCAL_PATH_RE.sub("", text)).strip()


def _extract_session_user(session: str) -> str:
    """从 <session> 内容里取最后一条真实用户输入。"""
    matches = re.findall(r"(?:^|\n)\s*(?:用户|User)\s*[：:]\s*([^\n]+)", session, re.I)
    return matches[-1].strip() if matches else ""


def _clean_text(text: str, *, allow_session_extract: bool = True) -> str:
    """剥离宿主应用注入的 system-reminder / 元指令，只保留真实用户输入。

    WorkBuddy 会把完整系统提示词塞进 user content 的 <system-reminder> 块，
    原样转发给豆包会触发内容风控（返回「该内容涉嫌违反豆包使用规范」）。
    """
    if not text:
        return ""
    cleaned = _SYSTEM_REMINDER_RE.sub("", text)
    query = _USER_QUERY_RE.search(cleaned)
    if query:
        extracted = strip_image_references(_STRAY_TAG_RE.sub("", query.group(1)))
        if extracted:
            return extracted
    session = _SESSION_RE.search(cleaned)
    if session and allow_session_extract:
        extracted = strip_image_references(_extract_session_user(session.group(1)))
        extracted = _STRAY_TAG_RE.sub("", extracted).strip()
        if extracted:
            return extracted
    # 空 <session>\n</session> 或残留标签一律清除，避免出现在发往豆包的文本里
    cleaned = _SESSION_RE.sub("", cleaned)
    cleaned = strip_image_references(_STRAY_TAG_RE.sub("", cleaned))
    if any(marker in cleaned for marker in _META_MARKERS):
        return ""
    return "" if _is_tool_noise(cleaned) else cleaned


_HISTORY_LINE_RE = re.compile(
    r"^\s*(用户|User|助手|Assistant|AI)\s*[：:]\s*(.+)$", re.IGNORECASE
)


def _expand_history_blocks(raw: str) -> List[Dict[str, str]]:
    """从单条消息里还原宿主塞入的多轮历史，并保留本轮 <user_query>。"""
    queries = _USER_QUERY_RE.findall(raw)
    if len(queries) > 1:
        entries = []
        for q in queries:
            text = strip_image_references(_STRAY_TAG_RE.sub("", q))
            if text and not _is_tool_noise(text):
                entries.append({"role": "user", "text": text[:_MAX_TEXT_CHARS]})
        if entries:
            entries[-1]["current"] = True
            return entries
    entries: List[Dict[str, str]] = []
    session = _SESSION_RE.search(raw)
    if session:
        for line in session.group(1).splitlines():
            match = _HISTORY_LINE_RE.match(line)
            if not match:
                continue
            role = (
                "assistant"
                if match.group(1) in ("助手", "Assistant", "AI")
                else "user"
            )
            text = strip_image_references(_STRAY_TAG_RE.sub("", match.group(2)))
            if text and not _is_tool_noise(text):
                entries.append({"role": role, "text": text[:_MAX_TEXT_CHARS]})
    # <session> 历史与本轮 <user_query> 常同时出现在同一条消息里：
    # 必须在历史之后追加当前提问，否则豆包只看到旧上下文、收不到本轮问题。
    if queries:
        text = strip_image_references(_STRAY_TAG_RE.sub("", queries[-1]))
        text = text[:_MAX_TEXT_CHARS]
        if text and not (
            entries and entries[-1]["role"] == "user" and entries[-1]["text"] == text
        ):
            entries.append({"role": "user", "text": text, "current": True})
    return entries


def _append_expanded(
    dialogue: List[Dict[str, str]], expanded: List[Dict[str, str]]
) -> None:
    """去掉与已有对话重复的 <session> 历史，避免每轮重复累加同一段上下文。"""
    for overlap in range(min(len(dialogue), len(expanded)), 0, -1):
        if dialogue[-overlap:] == [
            {"role": e["role"], "text": e["text"]} for e in expanded[:overlap]
        ]:
            expanded = expanded[overlap:]
            break
    seen = {(e["role"], e["text"]) for e in dialogue}
    for idx, entry in enumerate(expanded):
        is_current = bool(entry.get("current"))
        clean = {"role": entry["role"], "text": entry["text"]}
        key = (clean["role"], clean["text"])
        if is_current:
            if dialogue and (dialogue[-1]["role"], dialogue[-1]["text"]) == key:
                continue
        elif key in seen:
            continue
        dialogue.append(clean)
        seen.add(key)


def _dialogue_from_messages(messages: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """把 OpenAI messages 转成清洗后的真实对话序列。"""
    items = [m for m in messages if isinstance(m, dict)]
    dialogue: List[Dict[str, str]] = []
    for message in items:
        role = str(message.get("role") or "user")
        if role in ("tool", "function"):
            continue
        raw = _content_to_text(message.get("content")).strip()
        if not raw or _is_tool_noise(raw):
            continue
        if role in ("system", "developer"):
            # 系统消息仅用于提取 <session> 中的真实用户问题；其余元指令全部丢弃
            expanded = _expand_history_blocks(raw)
            if expanded:
                _append_expanded(dialogue, expanded)
                continue
            session = _SESSION_RE.search(raw)
            extracted = _extract_session_user(session.group(1)) if session else ""
            extracted = strip_image_references(_STRAY_TAG_RE.sub("", extracted))
            if extracted:
                dialogue.append({"role": "user", "text": extracted[:_MAX_TEXT_CHARS]})
            continue
        expanded = _expand_history_blocks(raw)
        if expanded:
            _append_expanded(dialogue, expanded)
            continue
        text = _clean_text(raw)
        if not text:
            continue
        if len(text) > _MAX_TEXT_CHARS:
            text = text[:_MAX_TEXT_CHARS]
        dialogue.append({"role": "assistant" if role == "assistant" else "user", "text": text})
    return dialogue


def messages_to_prompt(
    messages: Iterable[Dict[str, Any]], *, reuse_session: bool = False
) -> str:
    """把 OpenAI messages 压成一段干净的豆包 prompt。

    豆包 /chat/completion 只接受单条文本；宿主系统提示词与元指令不转发，
    仅保留真实对话内容，既避免风控拦截也避免污染豆包会话历史。

    ``reuse_session=True`` 表示已复用豆包 conversation_id，上游自带历史，
    此时只发当前最后一条用户消息，避免把历史重复拼进正文。
    """
    dialogue = _dialogue_from_messages(messages)
    if not dialogue:
        return ""

    if reuse_session:
        for entry in reversed(dialogue):
            if entry["role"] == "user":
                return entry["text"]
        return dialogue[-1]["text"]

    if len(dialogue) == 1:
        return dialogue[0]["text"]
    # 超长/多轮上下文统一转成 Markdown 文档结构对接豆包，避免原始工具回执与超长拼接导致失败
    return render_context_md(
        dialogue, max_chars=_MAX_PROMPT_CHARS, max_history=_MAX_HISTORY_TURNS
    )


def is_title_request(messages: Iterable[Dict[str, Any]]) -> bool:
    """识别宿主自动生成会话标题的元请求（不应消耗豆包会话）。"""
    joined = "\n".join(
        _content_to_text(m.get("content"))
        for m in messages
        if isinstance(m, dict)
    )
    return all(marker in joined for marker in _TITLE_MARKERS)


def local_title(messages: Iterable[Dict[str, Any]]) -> str:
    """从宿主请求里提取真实用户首句，本地生成标题，避免请求豆包。"""
    joined = "\n".join(
        _content_to_text(m.get("content"))
        for m in messages
        if isinstance(m, dict)
    )
    queries = _USER_QUERY_RE.findall(joined)
    if queries:
        text = _STRAY_TAG_RE.sub("", queries[-1]).strip()
    else:
        session = _SESSION_RE.search(joined)
        text = _extract_session_user(session.group(1)) if session else ""
    text = " ".join(text.split()).strip()
    return text[:24] if text else "新对话"


def conversation_keys(messages: Iterable[Dict[str, Any]]) -> List[str]:
    """返回按用户消息序列累积的哈希键：[key(u1), key(u1,u2), ...]。

    用于把一轮对话映射到同一个豆包 conversation_id：
    本轮请求的历史用户序列 key(u1..u(n-1)) 即上一轮保存的 key(u1..u(n-1))。
    """
    users = [
        entry["text"]
        for entry in _dialogue_from_messages(messages)
        if entry["role"] == "user"
    ]
    keys: List[str] = []
    acc: List[str] = []
    for text in users:
        acc.append(text)
        digest = hashlib.sha256("\x00".join(acc).encode("utf-8")).hexdigest()[:32]
        keys.append(digest)
    return keys


# ── 响应侧 ──────────────────────────────────────────────────────────────────


def new_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def estimate_tokens(text: str) -> int:
    """粗略估算 token：CJK 每字 1 token，其余每 4 字符 1 token。"""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff":
            cjk += 1
        else:
            other += 1
    return cjk + (other + 3) // 4


def build_usage(prompt_text: str, completion_text: str) -> Dict[str, int]:
    prompt_tokens = estimate_tokens(prompt_text)
    completion_tokens = estimate_tokens(completion_text)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def build_completion(
    *,
    completion_id: str,
    model: str,
    content: str,
    reasoning: str = "",
    created: Optional[int] = None,
    prompt_text: str = "",
    conversation_id: str = "",
    finish_reason: str = "stop",
) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    result: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": build_usage(prompt_text, content),
    }
    if conversation_id:
        result["doubao_conversation_id"] = conversation_id
    return result


def build_chunk(
    *,
    completion_id: str,
    model: str,
    created: int,
    delta: Dict[str, Any],
    finish_reason: Optional[str] = None,
    index: int = 0,
) -> Dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": index,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


def model_object(spec: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "id": spec.name,
        "object": "model",
        "created": 0,
        "owned_by": "doubao",
    }
    if getattr(spec, "display", ""):
        payload["display_name"] = spec.display
    if getattr(spec, "description", ""):
        payload["description"] = spec.description
    if getattr(spec, "context_length", 0):
        payload["context_length"] = spec.context_length
    payload["mode"] = "work" if spec.work else "chat"
    payload["model_item_key"] = spec.key
    return payload


def error_body(message: str, kind: str = "upstream", code: Any = None) -> Dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": kind,
            "code": code,
            "param": None,
        }
    }
