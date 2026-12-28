"""关闭豆包客户端后运行本脚本，把本机登录态导入网关账号池。

用法：
    .venv\\Scripts\\python refresh_login.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".doubao2api-state.json"


def main() -> int:
    key = ""
    if STATE.exists():
        key = str(json.loads(STATE.read_text(encoding="utf-8")).get("api_key") or "")
    if not key:
        print("未找到 API Key，请先启动服务：.venv\\Scripts\\python run.py")
        return 1

    base = "http://127.0.0.1:9876"
    try:
        with httpx.Client(timeout=30.0, trust_env=False) as client:
            r = client.post(
                base + "/api/accounts/import-client",
                headers={"Authorization": f"Bearer {key}"},
                json={},
            )
            print("HTTP", r.status_code)
            print(r.text[:1000])
            if r.status_code >= 400:
                print("\n若提示无法打开 Cookies 文件，请先完全退出豆包客户端后重试。")
                return 1
            h = client.get(base + "/healthz", timeout=15.0)
            print("\n/healthz", h.status_code, h.text[:500])
    except Exception as exc:
        print(f"请求失败（网关是否在运行？）: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
