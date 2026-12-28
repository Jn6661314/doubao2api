"""历史指纹 → 豆包 conversation_id 的持久化映射，用于复用会话。"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

MAX_ENTRIES = 300


class ConversationStore:
    """把一段用户消息序列的哈希映射到豆包会话 ID。

    WorkBuddy 发来的 OpenAI 请求不带豆包 conversation_id，若不记录映射，
    每轮都会让上游 ``need_create_conversation=true`` 新建会话。
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._map: Dict[str, str] = {}
        self._updated: Dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        mapping = data.get("map")
        updated = data.get("updated")
        if isinstance(mapping, dict):
            self._map = {str(k): str(v) for k, v in mapping.items() if v}
        if isinstance(updated, dict):
            self._updated = {str(k): float(v) for k, v in updated.items()}
        for key in self._map:
            self._updated.setdefault(key, 0.0)

    def _save(self) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = {"map": self._map, "updated": self._updated}
        try:
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, self.path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def lookup(self, key: str) -> Optional[str]:
        if not key:
            return None
        with self._lock:
            return self._map.get(key)

    def remember(self, keys: Iterable[str], conversation_id: str) -> None:
        conversation_id = str(conversation_id or "").strip()
        if not conversation_id:
            return
        now = time.time()
        with self._lock:
            for key in keys:
                if not key:
                    continue
                self._map[key] = conversation_id
                self._updated[key] = now
            if len(self._map) > MAX_ENTRIES:
                oldest = sorted(self._updated, key=lambda k: self._updated[k])[
                    : len(self._map) - MAX_ENTRIES
                ]
                for key in oldest:
                    self._map.pop(key, None)
                    self._updated.pop(key, None)
            self._save()
