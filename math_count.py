"""计数先行实验（课程学习）：第一阶段只教数数，第二阶段才教拆数与合并。

阶段一教材（前 700 步）：数数歌 0 1 2 … 15（含倒着数），后继句「5 后是 6」。
阶段二新增（后 1800 步）：拆数链 1+1 = 2、1+1+1 = 3 … 12个1 = 12；
                          合并题 2+3 = 1+1+1+1+1 = 5。扣下 5+5、6+3、4+4 不教。
考试：5+5 / 6+3 / 4+4 / 6+2教过 / 12后是(数数检验) / 8后是。
"""
import random, re, time
import torch
from train import MiniGPT, Config

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
rng = random.Random(21)

def ones(n):
    return "1" + "+1" * (n - 1)

fwd = " ".join(str(i) for i in range(0, 16))
bwd = " ".join(str(i) for i in range(15, -1, -1))
succ = [str(a) + " 后是 " + str(a + 1) for a in range(0, 15)]
stage1 = [fwd, fwd, fwd, bwd] + succ * 2

HOLD = [(5, 5), (6, 3), (4, 4)]
chains = [ones(n) + " = " + str(n) for n in range(2, 13)]
nplus1 = [str(a) + "+1 = " + ones(a + 1) + " = " + str(a + 1) for a in range(1, 9)]
comb = [str(a) + "+" + str(b) + " = " + ones(a + b) + " = " + str(a + b)
        for a in range(1, 9) for b in range(1, 5) if (a, b) not in HOLD]
stage2 = stage1 + chains * 2 + nplus1 * 2 + comb
rng.shuffle(stage1)
rng.shuffle(stage2)

text1 = chr(10).join(stage1) + chr(10)
text2 = chr(10).join(stage2) + chr(10)
open("math_count_data.txt", "w").write("=== 阶段一（数数） ===" + chr(10) + text1 + chr(10) + "=== 阶段二（拆数+合并） ===" + chr(10) + text2)
print("阶段一教材行数 " + str(len(stage1)) + "；阶段二共 " + str(len(stage2)) + " 行")
print("数数歌： " + fwd)
print("拆数链示例： " + chains[5])
print("合并题示例： " + comb[0])
print("扣下不教：5+5、6+3、4+4；考题另有 12后是、8后是")

probes = [
    ("5+5", "5+5 =", "10"),
    ("6+3没教", "6+3 =", "9"),
    ("4+4没教", "4+4 =", "8"),
    ("6+2教过", "6+2 =", "8"),
    ("12后是", "12 后是 ", "13"),
    ("8后是", "8 后是 ", "9"),
]

vocab = sorted(set(text2))
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for i, c in enumerate(vocab)}
t1 = torch.tensor([stoi[c] for c in text1], dtype=torch.long)
t2 = torch.tensor([stoi[c] for c in text2], dtype=torch.long)
print("语料(阶段二) " + str(len(text2)) + " 字符，词表 " + str(len(vocab)))

def sample(data, block, bs):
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

PHASE1, STEPS, EVERY = 700, 2500, 50
streak = {name: 0 for name, _, _ in probes}
first = {}
t0 = time.time()
for step in range(1, STEPS + 1):
    data = t1 if step <= PHASE1 else t2
    x, y = sample(data, 80, 64)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % EVERY == 0:
        parts = []
        for name, prompt, expected in probes:
            gen = greedy(model, prompt, 70)
            got = tail_number(gen)
            ok = got == expected and gen.rstrip().endswith(expected)
            if ok:
                streak[name] += 1
                if streak[name] == 2 and name not in first:
                    first[name] = step - EVERY
                    print("    -> " + name + " 从第 " + str(step - EVERY) + " 步起稳定答对")
            else:
                streak[name] = 0
            parts.append(name + "=" + str(got) + ("√" if ok else "×"))
        if step % 250 == 0 or step <= 250 or step == 750:
            ph = "一" if step <= PHASE1 else "二"
            print("[计数先行] step " + str(step).rjust(4) + "/" + str(STEPS) + " 阶段" + ph + " loss=" + format(loss.item(), ".3f") + "  " + "  ".join(parts))

print("[计数先行] 训练完成，用时 " + format(time.time() - t0, ".0f") + "s")
print("========= 最终考卷 =========")
for name, prompt, expected in probes:
    gen = greedy(model, prompt, 70)
    got = tail_number(gen)
    ok = got == expected and gen.rstrip().endswith(expected)
    print(name + "  问「" + prompt.strip() + "」模型答 " + str(got) + "  " + ("√ 对" if ok else "× 错（正确应为 " + expected + "）"))
    print("    它写的： " + prompt + gen)
print("首次稳定答对步数: " + str(first))