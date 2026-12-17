"""后继链实验：用"每次拆一个 1"的方式教加法（皮亚诺式）。

唯一的原子事实：k+1 = 后继（11 条），k+0 = k（7 条）。
推导链示例：5+4 = 5+3+1 = 5+2+1+1 = 5+1+1+1+1 = 6+1+1+1 = 7+1+1 = 8+1 = 9
扣下三道题的整条链不教（5+5、6+4、2+3），最终考试看模型能否现场推出。
另外考一道教材里从没出现过的长度：3+6（教材最长链是 5 个 1）。
"""
import random, re, time
import torch
from train import MiniGPT, Config

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
rng = random.Random(7)

def chain(a, b):
    terms = [str(a) + "+" + str(b)]
    if b == 0:
        terms.append(str(a))
    else:
        for r in range(b - 1, 0, -1):
            terms.append(str(a) + "+" + str(r) + "+1" * (b - r))
        ones = b - 1
        v = a + 1
        terms.append(str(v) + "+1" * ones)
        while ones > 0:
            ones -= 1
            v += 1
            terms.append(str(v) + "+1" * ones)
    return " = ".join(terms)

HOLD = [(5, 5), (6, 4), (2, 3)]
facts = [str(k) + "+1 = " + str(k + 1) for k in range(0, 11)] + [str(k) + "+0 = " + str(k) for k in range(0, 7)]
deriv = [chain(a, b) for a in range(0, 7) for b in range(0, 6) if (a, b) not in HOLD]
lines = deriv + facts * 3
rng.shuffle(lines)
text = chr(10).join(lines) + chr(10)
open("math_succ_data.txt", "w").write(text)

print("原子事实 " + str(len(facts)) + " 条x3，推导链 " + str(len(deriv)) + " 条（扣下不教 " + str(len(HOLD)) + " 条）")
print("最长的一条教材链： " + chain(6, 5))
print("扣下没教的考题： 5+5、6+4、2+3；另加超长度的 3+6")

probes = [
    ("5+5", "5+5 =", "10"),
    ("6+4", "6+4 =", "10"),
    ("2+3", "2+3 =", "5"),
    ("4+2教过", "4+2 =", "6"),
    ("3+6超长度", "3+6 =", "9"),
]

vocab = sorted(set(text))
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print("语料只有 " + str(len(text)) + " 字符，词表 " + str(len(vocab)) + " 个符号：" + "".join(vocab))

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
cfg.block_size = 160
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

STEPS = 4000
streak = {name: 0 for name, _, _ in probes}
first = {}
t0 = time.time()
for step in range(1, STEPS + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = sample(160, 64)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 50 == 0:
        parts = []
        for name, prompt, expected in probes:
            gen = greedy(model, prompt, 160)
            got = tail_number(gen)
            ok = got == expected and gen.rstrip().endswith(expected)
            if ok:
                streak[name] += 1
                if streak[name] == 2 and name not in first:
                    first[name] = step - 50
                    print("    -> " + name + " 从第 " + str(step - 50) + " 步起稳定答对")
            else:
                streak[name] = 0
            parts.append(name + "=" + str(got) + ("√" if ok else "×"))
        if step % 200 == 0 or step <= 200:
            print("[后继链] step " + str(step).rjust(4) + "/" + str(STEPS) + "  loss=" + format(loss.item(), ".3f") + "  " + "  ".join(parts))

print("[后继链] 训练完成，用时 " + format(time.time() - t0, ".0f") + "s")
print("========= 最终考卷 =========")
for name, prompt, expected in probes:
    gen = greedy(model, prompt, 160)
    got = tail_number(gen)
    flag = "√ 对" if (got == expected and gen.rstrip().endswith(expected)) else "× 错（正确应为 " + expected + "）"
    print(name + "  问 " + prompt + "  模型答 " + str(got) + "  " + flag)
    print("    它写的推导： " + prompt + gen)
print("首次稳定答对步数: " + str(first))