"""数学题实验：模型要训练多少步才能答对 1+1=2？

实验 A：只教它一句话「1+1=2」，看第几步开始答对（= 死记硬背）。
实验 B：教会全部一位数加法，唯独扣下 10 道 a+a 题（含 1+1、5+5），
       看它能不能靠"理解加法"答出没教过的题（= 真会不会算）。
实验 C：拿昨天训练好的莎士比亚模型问 1+1，看它怎么答。
"""
import json, time
from pathlib import Path
import torch
from train import MiniGPT, Config

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def make(text):
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    itos = {i: c for i, c in enumerate(vocab)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return vocab, stoi, itos, data


def sample(data, block, bs, device):
    ix = torch.randint(0, len(data) - block - 1, (bs,))
    x = torch.stack([data[i:i+block] for i in ix])
    y = torch.stack([data[i+1:i+block+1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def greedy(model, stoi, itos, text, n):
    ids = [stoi[c] for c in text if c in stoi]
    idx = torch.tensor([ids], device=next(model.parameters()).device)
    out = []
    for _ in range(n):
        logits, _ = model(idx)
        nxt = int(logits[0, -1].argmax())
        out.append(itos[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]], device=idx.device)], dim=1)
    return "".join(out)


def small_cfg(seed):
    c = Config()
    c.block_size = 16
    c.n_layer = 2
    c.n_head = 2
    c.n_embd = 64
    c.dropout = 0.0
    torch.manual_seed(seed)
    return c


def run(text, steps, probes, tag, bs=64, lr=3e-3, every=25, seed=0):
    vocab, stoi, itos, data = make(text)
    cfg = small_cfg(seed)
    model = MiniGPT(cfg, len(vocab)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    t0 = time.time()
    first_ok = {}
    for step in range(1, steps + 1):
        x, y = sample(data, cfg.block_size, bs, DEVICE)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % every == 0 or step == 1:
            parts = []
            for name, prompt, expected in probes:
                got = greedy(model, stoi, itos, prompt, len(expected))
                if got == expected:
                    if name not in first_ok:
                        first_ok[name] = step
                        print("    -> " + tag + " step " + str(step) + " 第 1 次答对 " + repr(name))
                    parts.append(name + "=√")
                else:
                    parts.append(name + "=" + repr(got))
            if step == 1 or step % (every * 4) == 0:
                print("[" + tag + "] step " + str(step).rjust(4) + "/" + str(steps) + "  loss=" + format(loss.item(), ".4f") + "  " + "  ".join(parts))
    print("[" + tag + "] 用时 " + format(time.time() - t0, ".1f") + "s   词表=" + "".join(vocab) + "   最终 loss=" + format(loss.item(), ".4f"))
    print("[" + tag + "] 最终作答：")
    for name, prompt, expected in probes:
        raw = greedy(model, stoi, itos, prompt, len(expected) + 3)
        got = raw.split(chr(10))[0]
        flag = "√ 对" if raw.startswith(expected) else "× 错"
        print("    " + repr(name).ljust(8) + " 期望 " + repr(expected).ljust(7) + " 模型答 " + repr(got).ljust(8) + " " + flag)
    msg = json.dumps(first_ok, ensure_ascii=False) if first_ok else "始终没答对"
    print("[" + tag + "] 首次答对步数: " + msg)
    return first_ok


print("=" * 60)
print("实验 A：只教一句话 1+1=2（乱猜第一个字符的准确率约 20%）")
run(("1+1=2" + chr(10)) * 16, steps=150, probes=[("1+1=", "1+1=", "2" + chr(10))], tag="A", every=5)

print("=" * 60)
print("实验 B：教全部一位数加法，唯独扣下 10 道 a+a 题（含 1+1、5+5）")
data_b = "".join(str(a) + "+" + str(b) + "=" + str(a + b) + chr(10) for a in range(10) for b in range(10) if a != b)
probes_b = [
    ("1+1=", "1+1=", "2" + chr(10)),
    ("5+5=", "5+5=", "10" + chr(10)),
    ("3+9=", "3+9=", "12" + chr(10)),
    ("2+7=", "2+7=", "9" + chr(10)),
]
run(data_b, steps=1500, probes=probes_b, tag="B", every=50)

print("=" * 60)
print("实验 C：拿昨天训练的莎士比亚模型（runs/main/checkpoint.pt）问 1+1")
ck_path = Path("runs/main/checkpoint.pt")
if not ck_path.exists():
    print("    实验 C 跳过：先运行 python train.py 生成 runs/main/checkpoint.pt 再重跑。")
    raise SystemExit(0)
ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
sh_cfg = Config(**ck["config"])
sh_vocab = ck["vocab"]
sh_stoi = {c: i for i, c in enumerate(sh_vocab)}
sh_itos = {i: c for i, c in enumerate(sh_vocab)}
sh_model = MiniGPT(sh_cfg, len(sh_vocab)).to(DEVICE)
sh_model.load_state_dict(ck["model"])
sh_model.eval()
print("    词表里有没有加号 + ？ " + str("+" in sh_stoi))
print("    词表里有没有等号 = ？ " + str("=" in sh_stoi))
print("    词表里有没有数字 1 ？ " + str("1" in sh_stoi))
best = "".join(c for c in "1+1=" if c in sh_stoi)
print("    把「1+1=」翻译成它认识的字符，只剩： " + repr(best) + "（一个字都读不出来）")
print("    完整词表： " + repr(sh_vocab))
out = greedy(sh_model, sh_stoi, sh_itos, "the ", 24)
print("    退一步，喂它认识的「the 」，它接： " + repr(out))