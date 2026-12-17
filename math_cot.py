"""竖式过程实验：只教"算法步骤"，不教最终答案表，看模型能否自己算出没教过的题。

教材分两部分：
1) 原始事实表（允许背）：一位数加法 x+y=z，但扣掉所有 x==y（所以 5+5、6+6 没教）；
2) 竖式过程（主体教材）：两位数+两位数，每一步都展开：个位、写、进位、十位、加进位、答案。
   其中每个数位步骤用到的原始事实都在事实表里（教过），但"整题答案"从不单独教。
   随机扣下 10% 的竖式题不教，作为最终考试。

考试：A 没教过的普通竖式题 / B 没教过的进位竖式题 / C 教过的题(对照) / D 5+5(没过程可拆) / E 66+66(竖式里有没教的一步)。
"""
import random, re, time
import torch
from train import MiniGPT, Config

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
rng = random.Random(42)

def dg(n):
    return (n // 10, n % 10)

facts = []
for a in range(7):
    for b in range(7):
        if a != b:
            facts.append(str(a) + "+" + str(b) + ": " + str(a + b))

def cot(n1, n2):
    t1, u1 = dg(n1)
    t2, u2 = dg(n2)
    s = u1 + u2
    carry = 1 if s >= 10 else 0
    ud = s % 10
    ts = t1 + t2 + carry
    return (str(n1) + "+" + str(n2) + ": 个位 " + str(u1) + "+" + str(u2) + "=" + str(s) + " 写 " + str(ud) + " 进位 " + str(carry) + " 十位 " + str(t1) + "+" + str(t2) + "=" + str(t1 + t2) + " 加进位 " + str(carry) + "=" + str(ts) + " 写 " + str(ts) + " 答案 " + str(n1 + n2))

pairs = []
for n1 in range(49):
    for n2 in range(49):
        t1, u1 = dg(n1)
        t2, u2 = dg(n2)
        if min(u1, u2) <= 5 and min(t1, t2) <= 5 and u1 != u2 and t1 != t2:
            pairs.append((n1, n2))
rng.shuffle(pairs)
n_test = max(120, len(pairs) // 10)
test_pairs = pairs[:n_test]
train_pairs = pairs[n_test:]

def has_carry(p):
    return dg(p[0])[1] + dg(p[1])[1] >= 10

test_carry = next(p for p in test_pairs if has_carry(p))
test_plain = next(p for p in test_pairs if not has_carry(p) and p != test_carry)
train_example = train_pairs[0]

lines = [cot(a, b) for a, b in train_pairs] + facts * 3
rng.shuffle(lines)
text = chr(10).join(lines) + chr(10)
open("math_cot_data.txt", "w").write(text)

print("教材规模：竖式题 " + str(len(train_pairs)) + " 道（扣下没教 " + str(len(test_pairs)) + " 道）+ 原始事实 " + str(len(facts)) + " 条x3")
print("教材示例（竖式）： " + cot(*train_pairs[0]))
print("教材示例（进位）： " + cot(*next(p for p in train_pairs if has_carry(p))))
print("教材示例（事实）： " + facts[3])
print("没教过的考题： " + str(test_plain[0]) + "+" + str(test_plain[1]) + " / " + str(test_carry[0]) + "+" + str(test_carry[1]) + "（带进位）")

probes = [
    ("A没教过", str(test_plain[0]) + "+" + str(test_plain[1]) + ": ", str(test_plain[0] + test_plain[1])),
    ("B没教过进位", str(test_carry[0]) + "+" + str(test_carry[1]) + ": ", str(test_carry[0] + test_carry[1])),
    ("C教过对照", str(train_example[0]) + "+" + str(train_example[1]) + ": ", str(train_example[0] + train_example[1])),
    ("D 5+5", "5+5: ", "10"),
    ("E 66+66", "66+66: ", "132"),
]

vocab = sorted(set(text))
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print("语料 " + str(len(text)) + " 字符，词表 " + str(len(vocab)) + " 个符号")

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
cfg.block_size = 64
cfg.n_layer = 3
cfg.n_head = 4
cfg.n_embd = 128
cfg.dropout = 0.0
torch.manual_seed(0)
model = MiniGPT(cfg, len(vocab)).to(DEVICE)
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

STEPS = 2000
EVERY = 50
streak = {name: 0 for name, _, _ in probes}
first = {}
t0 = time.time()
for step in range(1, STEPS + 1):
    x, y = sample(64, 64)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % EVERY == 0:
        parts = []
        for name, prompt, expected in probes:
            gen = greedy(model, prompt, 46)
            ok = tail_number(gen) == expected
            if ok:
                streak[name] += 1
                if streak[name] == 2 and name not in first:
                    first[name] = step - EVERY
                    print("    -> " + name + " 从第 " + str(step - EVERY) + " 步起稳定答对")
            else:
                streak[name] = 0
            parts.append(name + "=" + str(tail_number(gen)) + ("√" if ok else "×"))
        if step % 200 == 0 or step <= 200:
            print("[竖式] step " + str(step).rjust(4) + "/" + str(STEPS) + "  loss=" + format(loss.item(), ".3f") + "  " + "  ".join(parts))

print("[竖式] 训练完成：参数 " + format(nparam, ",") + "，用时 " + format(time.time() - t0, ".0f") + "s")
print("========= 最终考卷 =========")
for name, prompt, expected in probes:
    gen = greedy(model, prompt, 46)
    got = tail_number(gen)
    flag = "√ 对" if got == expected else "× 错（正确应为 " + expected + "）"
    print(name + "  问 " + prompt.strip() + "  模型答数 " + str(got) + "  " + flag)
    print("    它写的过程： " + prompt.strip() + gen)
print("首次稳定答对步数: " + str(first))