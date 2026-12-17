"""从零训练一个字符级 GPT —— LLM 训练实验台的真实训练引擎。

说明：这不是模拟数据。它读取 data/tinyshakespeare.txt，在本机 MPS 上
前向、计算交叉熵、反向传播并用 AdamW 更新参数。为了把注意力放在
训练机制上，模型只有几百万参数、词表只有 65 个字符。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "tinyshakespeare.txt"


@dataclass
class Config:
    block_size: int = 128       # 一次预测时最多回看的字符数（上下文长度）
    batch_size: int = 32        # 每一步同时并行处理多少段文本
    n_layer: int = 4            # Transformer 块层数
    n_head: int = 4             # 多头注意力的头数
    n_embd: int = 192           # 每个 token 的向量维度
    dropout: float = 0.05
    lr: float = 8e-4
    warmup: int = 100
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    seed: int = 1337


class CausalSelfAttention(nn.Module):
    """每个位置只能看自己和左边的 token，不能偷看答案。"""

    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1, 1, cfg.block_size, cfg.block_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # 注意力分数：每个查询与每个键的相似度，再除以 sqrt(d)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc(x))
        x = self.proj(x)
        return F.dropout(x, p=self.dropout, training=self.training)


class Block(nn.Module):
    """Pre-LN Transformer 块：注意力先汇总前文，MLP 再加工每个位置。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # 输入查表和输出打分共用同一张表
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)，每个位置对 65 个字符打分
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 40):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        self.train()
        return idx


def device_name() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def build_data():
    raw = DATA_PATH.read_text(encoding="utf-8")
    vocab = sorted(set(raw))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}
    encoded = torch.tensor([stoi[c] for c in raw], dtype=torch.long)
    split = int(len(encoded) * 0.9)
    return raw, vocab, stoi, itos, encoded[:split], encoded[split:]


def sample_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: MiniGPT, data: torch.Tensor, cfg: Config, device: str, batches: int) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        xb, yb = sample_batch(data, cfg.block_size, cfg.batch_size, device)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def decode(ids, itos) -> str:
    return "".join(itos[int(i)] for i in ids)


def encode_prompt(prompt: str, stoi, device: str) -> torch.Tensor:
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        raise ValueError("prompt contains no characters from the vocabulary")
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


@torch.no_grad()
def make_samples(model: MiniGPT, stoi, itos, device: str, tokens: int, tag: str, prompts: list[str]):
    out = []
    for i, prompt in enumerate(prompts):
        torch.manual_seed(900 + i)
        idx = model.generate(encode_prompt(prompt, stoi, device), tokens, temperature=0.8, top_k=40)
        full = decode(idx[0].tolist(), itos)
        out.append({"prompt": prompt, "tag": tag, "text": full, "tokens": len(full) - len(prompt)})
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "main"))
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--sample-tokens", type=int, default=320)
    ap.add_argument("--no-samples", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config(
        block_size=args.block_size, batch_size=args.batch_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
        lr=args.lr, seed=args.seed,
    )
    if args.device == "auto":
        device = device_name()
    else:
        device = args.device
    torch.manual_seed(args.seed)
    raw, vocab, stoi, itos, train_data, val_data = build_data()
    vocab_size = len(vocab)
    model = MiniGPT(cfg, vocab_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    n_train, n_val = len(train_data), len(val_data)
    baseline_loss = math.log(vocab_size)

    progress = {
        "state": "preparing", "tag": "init", "step": 0, "total_steps": args.steps,
        "elapsed": 0.0, "tokens_seen": 0, "total_tokens": args.steps * cfg.block_size * cfg.batch_size,
        "params": param_count, "device": device, "elapsed_started_at": time.time(),
        "history": [{"step": 0, "loss": round(baseline_loss, 4)}], "val_history": [],
        "train_loss": None, "val_loss": None, "config": asdict(cfg),
        "vocab_size": vocab_size, "train_chars": n_train, "val_chars": n_val,
        "last_update": time.time(), "log_file": str((out_dir / "train.log").resolve()),
    }
    write_json(out_dir / "progress.json", progress)
    print(f"device={device}  params={param_count:,}  vocab={vocab_size}  steps={args.steps}", flush=True)

    prompts = ["ROMEO:\n", "First Citizen:\nBefore we proceed", "Now is the winter of our discontent\n"]
    if not args.no_samples:
        init_samples = make_samples(model, stoi, itos, device, args.sample_tokens, "initial", prompts)
        write_json(out_dir / "samples_initial.json", {"samples": init_samples})
        print("initial samples saved", flush=True)
    progress["state"] = "training"
    write_json(out_dir / "progress.json", progress)

    # 先量一下还没训练时的验证损失（这时约等于 ln(65) = 4.17）
    v0 = estimate_loss(model, val_data, cfg, device, args.eval_batches)
    progress["val_loss"] = v0
    progress["val_history"].append({"step": 0, "loss": round(v0, 4)})
    write_json(out_dir / "progress.json", progress)
    print(f"val@0={v0:.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    t0 = time.time()
    smooth = baseline_loss

    def lr_at(step: int) -> float:
        if step <= cfg.warmup:
            return cfg.lr * step / max(1, cfg.warmup)
        ratio = (step - cfg.warmup) / max(1, args.steps - cfg.warmup)
        return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * ratio)))

    for step in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        xb, yb = sample_batch(train_data, cfg.block_size, cfg.batch_size, device)
        logits, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        v = loss.item()
        smooth = 0.9 * smooth + 0.1 * v
        if step % args.log_every == 0 or step == 1:
            now = time.time()
            progress["step"] = step
            progress["elapsed"] = round(now - t0 + (time.time() - progress["elapsed_started_at"]) * 0, 2)
            progress["tokens_seen"] = step * cfg.block_size * cfg.batch_size
            progress["train_loss"] = round(smooth, 4)
            progress["last_loss"] = round(v, 4)
            progress["last_update"] = now
            # 把 step 1 当作“训练开始”的锚点；时间用第一次训练后开始计
            progress["history"].append({"step": step, "loss": round(smooth, 4)})
            if step % args.eval_every == 0:
                vl = estimate_loss(model, val_data, cfg, device, args.eval_batches)
                progress["val_loss"] = round(vl, 4)
                progress["val_history"].append({"step": step, "loss": round(vl, 4)})
            write_json(out_dir / "progress.json", progress)
            print(f"step {step:4d}/{args.steps}  train={smooth:.4f}  val={progress.get("val_loss")}  tok/s={progress["tokens_seen"]/max(now-t0,1e-4):,.0f}  lr={opt.param_groups[0]["lr"]:.2e}", flush=True)

    train_time = time.time() - t0
    final_val = estimate_loss(model, val_data, cfg, device, args.eval_batches * 2)
    progress["val_loss"] = round(final_val, 4)
    if progress["val_history"] and progress["val_history"][-1]["step"] == args.steps:
        progress["val_history"][-1]["loss"] = round(final_val, 4)
    else:
        progress["val_history"].append({"step": args.steps, "loss": round(final_val, 4)})
    progress["elapsed"] = round(train_time, 2)
    progress["last_update"] = time.time()
    progress["final_train_loss"] = round(smooth, 4)
    progress["tokens_seen"] = args.steps * cfg.block_size * cfg.batch_size
    progress["state"] = "finishing"
    write_json(out_dir / "progress.json", progress)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "vocab": "".join(vocab), "steps": args.steps}, out_dir / "checkpoint.pt")
    print(f"FINAL val_loss={final_val:.4f}  elapsed={train_time:.1f}s", flush=True)
    if not args.no_samples:
        final_samples = make_samples(model, stoi, itos, device, args.sample_tokens, "final", prompts)
        write_json(out_dir / "samples_final.json", {"samples": final_samples})
        print("final samples saved", flush=True)
    progress["state"] = "done"
    progress["finished_at"] = time.time()
    write_json(out_dir / "progress.json", progress)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
