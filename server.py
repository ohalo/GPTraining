"""训练实验台的本地后端：静态界面 + 训练进程控制 + 状态 API。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
DATA = ROOT / "data" / "tinyshakespeare.txt"
MAIN = ROOT / "runs" / "main"
PROGRESS = MAIN / "progress.json"

PROC: subprocess.Popen | None = None
LOCK = threading.Lock()
TOTAL_STEPS = 1400


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def default_status() -> dict:
    return {
        "state": "idle", "step": 0, "total_steps": TOTAL_STEPS,
        "elapsed": 0.0, "tokens_seen": 0,
        "total_tokens": TOTAL_STEPS * 128 * 32, "params": 1816896,
        "device": "mps", "history": [{"step": 0, "loss": 4.1744}],
        "val_history": [], "train_loss": None, "val_loss": None,
        "vocab_size": 65, "train_chars": 1003854, "val_chars": 111540,
    }


def current_status() -> dict:
    global PROC
    base = default_status()
    prog = read_json(PROGRESS)
    if prog:
        base.update(prog)
    with LOCK:
        if PROC is not None and PROC.poll() is not None:
            # 进程已结束但可能还没来得及写最终状态；若异常退出则补上错误
            if PROC.returncode != 0 and base.get("state") in ("training", "preparing"):
                base["state"] = "error"
                base["error"] = f"训练进程退出码 {PROC.returncode}"
            PROC = None
        if PROC is not None and base.get("state") in ("training", "preparing"):
            base["server_sees_running"] = True
    return base


def course_payload() -> dict:
    raw = DATA.read_text(encoding="utf-8")
    vocab = "".join(sorted(set(raw)))
    split = int(len(raw) * 0.9)
    needles = ["Citizen:\nBefo", "ROMEO:\nIs the", "Hear me speak"]
    contexts = []
    for needle in needles:
        i = raw.find(needle)
        if i < 0:
            i = len(raw) // 3
        contexts.append(raw[i:i + 13])
    cfg = {"block_size": 128, "batch_size": 32, "n_layer": 4, "n_head": 4, "n_embd": 192, "dropout": 0.05, "seed": 1337}
    return {"vocab": vocab, "vocab_size": len(vocab), "total_chars": len(raw), "lines": raw.count("\n"),
            "train_chars": split, "val_chars": len(raw) - split, "contexts": contexts,
            "params": 1816896, "config": cfg, "total_steps": TOTAL_STEPS,
            "total_tokens": TOTAL_STEPS * cfg["block_size"] * cfg["batch_size"],
            "device": "mps", "model_name": "MiniGPT-Char-1.8M"}


def start_training() -> tuple[int, dict]:
    global PROC
    with LOCK:
        if PROC is not None and PROC.poll() is None:
            return 409, {"ok": False, "error": "训练已经在进行中", "status": current_status()}
        old = read_json(PROGRESS)
        if old and old.get("state") == "done":
            return 409, {"ok": False, "error": "已完成一次训练；刷新页面查看结果", "status": current_status()}
        MAIN.mkdir(parents=True, exist_ok=True)
        for name in ("progress.json", "samples_initial.json", "samples_final.json", "checkpoint.pt"):
            p = MAIN / name
            if p.exists():
                p.unlink()
        log_path = MAIN / "train.log"
        log_file = open(log_path, "ab")
        cmd = [sys.executable, str(ROOT / "train.py"), "--out-dir", str(MAIN), "--steps", str(TOTAL_STEPS)]
        env = dict(os.environ)
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        PROC = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT, env=env)
        log_file.close()
    return 200, {"ok": True, "status": current_status()}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(APP), **kwargs)

    def log_message(self, fmt, *args):
        # 不把每个轮询请求都打到终端，只保留错误
        if args and str(args[1]).startswith(("4", "5")):
            print("[http]", fmt % args, flush=True)

    def send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/course":
            return self.send_json(200, course_payload())
        if path == "/api/status":
            return self.send_json(200, current_status())
        if path == "/api/samples":
            return self.send_json(200, {"initial": read_json(MAIN / "samples_initial.json"),
                                         "final": read_json(MAIN / "samples_final.json")})
        if path.startswith("/api/"):
            return self.send_json(404, {"error": "unknown API"})
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if path == "/api/train/start":
            code, payload = start_training()
            return self.send_json(code, payload)
        return self.send_json(404, {"error": "unknown API"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"LLM Training Lab running at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
