"""从 OpenAI 多模态消息中提取图片，并解析为可上传的字节数据。"""

from __future__ import annotations

import base64
import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>image/[\w.+-]+)?;base64,(?P<data>[A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE | re.DOTALL,
)
_IMAGE_LOCAL_PATH_RE = re.compile(
    r"<image_local_path>\s*(?P<path>[^<]+?)\s*</image_local_path>", re.IGNORECASE
)
_IMAGE_MENTION_RE = re.compile(r"@image#\d+:(?P<name>[\w.\-]+)")
_IMAGE_EXT_RE = re.compile(r"\.(png|jpe?g|webp|gif|bmp|heic)$", re.IGNORECASE)


@dataclass
class ImageRef:
    """一条待上传的图片来源。"""

    source: str  # "data" | "url" | "path"
    value: str
    filename: str = "image.png"
    format: str = "png"

    @property
    def cache_key(self) -> str:
        return f"{self.source}:{self.value[:200]}"


def _detect_format(name_or_mime: str, default: str = "png") -> str:
    mime = (name_or_mime or "").lower()
    if "jpeg" in mime or "jpg" in mime:
        return "jpg"
    for fmt in ("png", "webp", "gif", "bmp", "heic"):
        if fmt in mime:
            return fmt
    return default


def _add_ref(
    refs: List[ImageRef], seen: set[str], source: str, value: str, filename: str = ""
) -> None:
    value = (value or "").strip()
    if not value:
        return
    if source == "data":
        key = value[:120] + str(len(value))
    else:
        key = f"{source}:{value}"
    if key in seen:
        return
    seen.add(key)
    if source == "data":
        match = _DATA_URL_RE.match(value)
        mime = match.group("mime") if match else ""
        fmt = _detect_format(mime or filename, "png")
        name = filename or f"image.{fmt}"
        refs.append(ImageRef("data", value, name, fmt))
        return
    if source == "url":
        fmt = _detect_format(value.split("?")[0] or filename, "png")
        name = filename or f"image.{fmt}"
        refs.append(ImageRef("url", value, name, fmt))
        return
    path = Path(value)
    fmt = _detect_format(path.suffix or filename, "png")
    name = filename or path.name or f"image.{fmt}"
    refs.append(ImageRef("path", str(path), name, fmt))


def _walk_image_values(node: Any, refs: List[ImageRef], seen: set[str]) -> None:
    if isinstance(node, dict):
        t = str(node.get("type") or "").lower()
        if t in ("image_url", "input_image", "image"):
            image_url = node.get("image_url") or node.get("url") or node.get("data")
            if isinstance(image_url, dict):
                image_url = image_url.get("url") or image_url.get("data")
            if isinstance(image_url, str):
                src = "data" if image_url.startswith("data:") else (
                    "url" if image_url.startswith(("http://", "https://")) else "path"
                )
                _add_ref(refs, seen, src, image_url, str(node.get("name") or ""))
        for key, value in node.items():
            if key in ("image_url", "url", "data", "blob_path") and isinstance(value, str):
                if value.startswith("data:"):
                    _add_ref(refs, seen, "data", value)
                elif value.startswith(("http://", "https://")) and key != "url":
                    _add_ref(refs, seen, "url", value)
                elif key == "blob_path":
                    _add_ref(refs, seen, "path", value)
            else:
                _walk_image_values(value, refs, seen)
    elif isinstance(node, list):
        for item in node:
            _walk_image_values(item, refs, seen)


def _resolve_workbuddy_blob(name: str) -> Optional[str]:
    """按 WorkBuddy 的 @image#N:filename 引用在本地 blob 目录中定位图片。"""
    if not _IMAGE_EXT_RE.search(name):
        return None
    roots = [
        Path.home() / ".workbuddy" / "blobs",
        Path.home() / ".workbuddy" / "clipboard-images",
    ]
    for root in roots:
        if not root.exists():
            continue
        for candidate in root.rglob(name):
            if candidate.is_file():
                return str(candidate)
    return None


def extract_image_refs(messages: Iterable[Dict[str, Any]]) -> List[ImageRef]:
    """从 OpenAI messages 中收集所有图片来源（仅取最后一条用户消息）。"""
    items = [m for m in messages if isinstance(m, dict)]
    last_user: Optional[Dict[str, Any]] = None
    for message in items:
        if str(message.get("role") or "user") == "user":
            last_user = message
    if last_user is None:
        return []

    refs: List[ImageRef] = []
    seen: set[str] = set()
    _walk_image_values(last_user.get("content"), refs, seen)

    text = ""
    content = last_user.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type") in ("text", "input_text")
        )
    for match in _IMAGE_LOCAL_PATH_RE.finditer(text):
        _add_ref(refs, seen, "path", match.group("path"))
    for match in _IMAGE_MENTION_RE.finditer(text):
        resolved = _resolve_workbuddy_blob(match.group("name"))
        if resolved:
            _add_ref(refs, seen, "path", resolved, match.group("name"))
    return refs


def decode_image(ref: ImageRef, http_client: Any, timeout: float = 20.0) -> Optional[bytes]:
    """把 ImageRef 解析为原始字节；失败返回 None。"""
    try:
        if ref.source == "data":
            match = _DATA_URL_RE.match(ref.value)
            payload = match.group("data") if match else ref.value.split(",", 1)[-1]
            return base64.b64decode(re.sub(r"\s+", "", payload))
        if ref.source == "url":
            resp = http_client.get(ref.value, timeout=timeout)
            if resp.status_code == 200:
                return resp.content
            return None
        if ref.source == "path":
            path = Path(ref.value)
            return path.read_bytes() if path.is_file() else None
    except Exception:
        return None
    return None


def detect_image_size(data: bytes) -> tuple[int, int]:
    """用标准库从 PNG/JPEG/GIF 头读取宽高，失败回退 64x64。"""
    try:
        if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if data.startswith((b"GIF87a", b"GIF89a")) and len(data) >= 10:
            return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
        if data.startswith(b"\xff\xd8"):
            pos = 2
            while pos + 9 < len(data):
                if data[pos] != 0xFF:
                    pos += 1
                    continue
                marker = data[pos + 1]
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                    pos += 2
                    continue
                length = int.from_bytes(data[pos + 2:pos + 4], "big")
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                              0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    return (
                        int.from_bytes(data[pos + 7:pos + 9], "big"),
                        int.from_bytes(data[pos + 5:pos + 7], "big"),
                    )
                pos += 2 + length
    except Exception:
        pass
    return 64, 64


def guess_format(data: bytes, fallback: str = "png") -> str:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP":
        return "webp"
    return fallback
