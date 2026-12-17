"""全一进制实验：所有数字都展开成 1+1+1+…，减法一步减一个 1。

唯一的"知识"是一张数数表：n 个 1 = n（教到 12）。
加法 = 把两串 1 接起来再查数数表：  4+3 = 1+1+1+1+1+1+1 = 7
减法 = 从被减数开始一个个约减 1： 9-4 = 8-1-1-1 = 7-1-1 = 6-1 = 5
扣下不教：6+3、2+2、9-4；另考 5+5（超出教材题范围）、7-7（更长链+减到 0）。
"""
import random, re, time
import torch
from train import MiniGPT, Config

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
rng = random.Random(11)

def ones(n):
    return "1" + "+1" * (n - 1)

def addline(a, b):
    if b == 0:
        return str(a) + "+0 = " + str(a)
    n = a + b
    return str(a) + "+" + str(b) + " = " + ones(n) + " = " + str(n)

def subline(m, s):
    terms = [str(m) + "-" + str(s)]
    mm = m
    for i in range(s):
        mm -= 1
        rem = s - i - 1
        terms.append(str(mm) + "-1" * rem if rem > 0 else str(mm))
    return " = ".join(terms)

HOLD_ADD = [(6, 3), (2, 2)]
HOLD_SUB = [(9, 4)]
count_table = [ones(n) + " = " + str(n) for n in range(1, 13)]
add_lines = [addline(a, b) for a in range(1, 9) for b in range(1, 5) if (a, b) not in HOLD_ADD]
add_lines += [addline(a, 0) for a in range(1, 9)]
sub_lines = [subline(m, s) for m in range(2, 10) for s in range(1, min(m, 4) + 1) if (m, s) not in HOLD_SUB]
lines = add_lines + sub_lines + count_table * 3
rng.shuffle(lines)
text = chr(10).join(lines) + chr(10)
open("math_unary_data.txt", "w").write(text)

print("数数表 " + str(len(count_table)) + " 条x3；加法链 " + str(len(add_lines)) + " 条；减法链 " + str(len(sub_lines)) + " 条")
print("数数表示例： " + ones(7) + " = 7")
print("加法教材示例： " + add_lines[0])
print("减法教材示例： " + sub_lines[0])
print("扣下没教：6+3、2+2、9-4；考题另有 5+5（题范围外）和 7-7（长链）")

probes = [
    ("5+5", "5+5 =", "10"),
    ("6+3没教", "6+3 =", "9"),
    ("9-4没教", "9-4 =", "5"),
    ("7-7长链", "7-7 =", "0"),
    ("6+2教过", "6+2 =", "8"),
]

vocab = sorted(set(text))
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print("语料 " + str(len(text)) + " 字符，词表 " + str(len(vocab)) + " 个符号：" + "".join(vocab))

def sample(block, bs):
    ix = torch.randint(0, len(data) - block - 1, (bs,))
    x = torch.stack([data[i:i+block] for i in ix])
    y = torch.stack([data[i+1:i+block+1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

@torch.no_grad()
def greedy(model, prompt, n):
    ids = [stoi[c] for c in prompt if c in stoi]
    idx = torch.tensor([ids], device=DEVICE)
    out = []
    for _ in range(n):
        logits, _ = model(idx)
        nxt = int(logits[0, -1].argmax())
        if itos[nxt] == chr(10):
            break
        out.append(itos[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]], device=DEVICE)], dim=1)
    return "".join(out)

def tail_number(s):
    m = re.findall("[0-9]+", s)
    return m[-1] if m else None

cfg = Config()
cfg.block_size = 80
cfg.n_layer = 3
cfg.n_head = 4
cfg.n_embd = 128
cfg.dropout = 0.0
torch.manual_seed(0)
model = MiniGPT(cfg, len(vocab)).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
import math

def lr_at(step):
    if step <= 100:
        return 2e-3 * step / 100
    t = (step - 100) / (STEPS - 100)
    return 2e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

STEPS = 2500
streak = {name: 0 for name, _, _ in probes}
first = {}
t0 = time.time()
for step in range(1, STEPS + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = sample(80, 64)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 50 == 0:
        parts = []
        for name, prompt, expected in probes:
            gen = greedy(model, prompt, 70)
            got = tail_number(gen)
            ok = got == expected and gen.rstrip().endswith(" " + expected)
            if ok:
                streak[name] += 1
                if streak[name] == 2 and name not in first:
                    first[name] = step - 50
                    print("    -> " + name + " 从第 " + str(step - 50) + " 步起稳定答对")
            else:
                streak[name] = 0
            parts.append(name + "=" + str(got) + ("√" if ok else "×"))
        if step % 250 == 0 or step <= 250:
            print("[全一进制] step " + str(step).rjust(4) + "/" + str(STEPS) + "  loss=" + format(loss.item(), ".3f") + "  " + "  ".join(parts))

print("[全一进制] 训练完成，用时 " + format(time.time() - t0, ".0f") + "s")
print("========= 最终考卷 =========")
for name, prompt, expected in probes:
    gen = greedy(model, prompt, 70)
    got = tail_number(gen)
    ok = got == expected and gen.rstrip().endswith(" " + expected)
    print(name + "  问 " + prompt + "  模型答 " + str(got) + "  " + ("√ 对" if ok else "× 错（正确应为 " + expected + "）"))
    print("    它写的推导： " + prompt + gen)
print("首次稳定答对步数: " + str(first))