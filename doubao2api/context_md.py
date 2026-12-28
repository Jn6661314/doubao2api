"""将清洗后的对话上下文渲染为 Markdown 文档并落盘，控制体积后对接豆包。"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

MAX_MD_CHARS = 24000
MAX_SAVED_FILES = 40
CONTEXT_DIR = Path(__file__).resolve().parent.parent / ".doubao2api-contexts"
_lock = threading.Lock()


def _role_label(role: str) -> str:
    return "助手" if role == "assistant" else "用户"


def _save_md(text: str) -> Optional[Path]:
    """把 Markdown 上下文写到本地供核对，超出上限时淘汰最旧文件。"""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    path = CONTEXT_DIR / f"{digest}.md"
    try:
        with _lock:
            CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".md.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            files = sorted(
                CONTEXT_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            for old in files[MAX_SAVED_FILES:]:
                try:
                    old.unlink()
                except OSError:
                    pass
        return path
    except OSError:
        return None


def render_context_md(
    dialogue: List[Dict[str, str]],
    *,
    max_chars: int = MAX_MD_CHARS,
    max_history: int = 16,
    save: bool = True,
) -> str:
    """把多轮对话渲染为结构化 Markdown：历史 + 当前问题。

    超长时从旧到新丢弃历史，并插入省略提示，保证当前提问始终完整保留。
    """
    if not dialogue:
        return ""
    current = ""
    history = list(dialogue)
    if history[-1]["role"] == "user":
        current = history.pop()["text"]
    history = history[-max_history:]

    sections: List[str] = []
    total = 0
    omitted = 0
    for entry in reversed(history):
        block = f"## {_role_label(entry['role'])}\n\n{entry['text']}"
        if sections and total + len(block) + 4 > max_chars:
            omitted += 1
            continue
        sections.append(block)
        total += len(block) + 4
    sections.reverse()

    lines = ["# 历史对话上下文", ""]
    if omitted:
        lines.append(f"> （已省略更早的 {omitted} 条历史消息）")
        lines.append("")
    if sections:
        lines.append("\n\n".join(sections))
        lines.append("")
        lines.append("---")
        lines.append("")
    if current:
        lines.append("## 当前问题")
        lines.append("")
        lines.append(current[:max_chars])
    md = "\n".join(lines).strip()
    if save and len(dialogue) > 1:
        _save_md(md)
    return md
