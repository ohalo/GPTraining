#!/usr/bin/env python3
"""Regenerate the report figures from archived logs. Run from repository root."""
from pathlib import Path
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Prefer a CJK font when available; fall back silently for Linux/CI.
cjk = [f.name for f in font_manager.fontManager.ttflist if any(k in f.name for k in ("PingFang", "Hiragino", "Heiti", "Songti", "Noto Sans CJK", "WenQuanYi"))]
if cjk:
    plt.rcParams["font.sans-serif"] = [cjk[0], "DejaVu Sans"]
plt.rcParams.update({
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.edgecolor": "#c8cdc3",
    "axes.labelcolor": "#293a31",
    "text.color": "#1f2f26",
    "xtick.color": "#5d7065",
    "ytick.color": "#374b3e",
    "figure.facecolor": "#f7f5ed",
    "axes.facecolor": "#f7f5ed",
})


def training_curve():
    p = json.loads((ROOT / "runs" / "main" / "progress.json").read_text())
    hist = p["history"]
    val = p["val_history"]
    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=180)
    ax.plot([x["step"] for x in hist], [x["loss"] for x in hist], color="#78a623", lw=2.2, label="Training loss (smoothed)")
    ax.plot([x["step"] for x in val], [x["loss"] for x in val], color="#d38320", lw=1.8, marker="o", ms=4.2, label="Validation loss")
    ax.axhline(4.1744, color="#78877d", lw=1, ls="--", alpha=.8)
    ax.text(705, 4.23, "random guess: ln 65 ≈ 4.174", color="#5c6d62", fontsize=9.4)
    ax.annotate(f"val {val[0]["loss"]:.3f}", (0, val[0]["loss"]), xytext=(120, 4.25), textcoords="data", color="#9b5a10", fontsize=10)
    ax.annotate(f"val {val[-1]["loss"]:.3f}", (val[-1]["step"], val[-1]["loss"]), xytext=(1110, 1.45), color="#9b5a10", fontsize=10, fontweight="bold")
    ax.set_xlim(0, p["total_steps"])
    ax.set_ylim(1.25, 4.55)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy loss (nats / token)")
    ax.set_title("MiniGPT-Char-1.8M · Tiny Shakespeare · 1,400 steps · MPS", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", color="#d9ddd1", lw=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    box = dict(boxstyle="round,pad=.45", facecolor="#eef1e1", edgecolor="#c8cfb5", lw=.8)
    ax.text(.992, .76, f"{p["steps_seen"] if "steps_seen" in p else p["step"]:,} steps\n{p["tokens_seen"]/1e6:.2f} M tokens\n{p["elapsed"]:.1f} s", transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=box)
    fig.tight_layout()
    fig.savefig(OUT / "01_training_curve.png")
    plt.close(fig)


PANELS = [
    ("math_02_column.log", "竖式算法 · 2,000 步", "竖式算法"),
    ("math_03_unary.log", "全一进制 · 2,500 步 (余弦学习率)", "全一进制"),
    ("math_04_counting_first.log", "计数先行 → 拆数 · 2,500 步", "计数先行"),
    ("math_05_successor_chain.log", "后继链（外化状态）· 4,000 步", "后继链"),
]


def parse_score_log(path):
    rows = []
    lines = path.read_text().splitlines()
    pat = re.compile(r"^\[(.+?)\] step\s+(\d+)/\d+\s+(?:阶段.\s+)?loss=([0-9.]+)\s+(.*)$")
    for line in lines:
        m = pat.match(line)
        if not m:
            continue
        rest = m.group(4)
        pairs = re.findall(r"([^\s=]+)=([^\s√×]+)([√×])", rest)
        if pairs:
            rows.append((int(m.group(2)), [(name, mark == "√", val) for name, val, mark in pairs]))
    names = list(dict.fromkeys(name for _, ps in rows for name, _, _ in ps))
    return names, rows


def math_timelines():
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.9), dpi=150)
    for ax, (fname, title, _) in zip(axes.flat, PANELS):
        names, rows = parse_score_log(ROOT / "results" / fname)
        ypos = {name: i for i, name in enumerate(reversed(names))}
        for i, name in enumerate(reversed(names)):
            if i % 2 == 0:
                ax.axhspan(i - .42, i + .42, color="#e9ecdf", zorder=0)
        for step, ps in rows:
            for name, ok, _val in ps:
                y = ypos[name]
                if ok:
                    ax.scatter(step, y, s=46, marker="o", color="#4b7d24", zorder=3, linewidths=0)
                else:
                    ax.scatter(step, y, s=30, marker="x", color="#b8afa0", linewidths=1.2, zorder=2)
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels(list(ypos.keys()), fontsize=10.5)
        ax.set_ylim(-.6, len(names) - .4)
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#d7dbd0", lw=.7)
        all_steps = [s for s, _ in rows]
        ax.set_xlim(max(0, min(all_steps) - 60), max(all_steps) + 120)
    leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#4b7d24", ms=7, label="末位数字答对"),
           Line2D([0], [0], marker="x", color="#a39a8d", ms=8, lw=0, label="错误")]
    fig.legend(handles=leg, loc="lower center", ncol=2, frameon=False, fontsize=10.5)
    fig.suptitle("Math curricula: exact-match outcomes at archived checkpoints", x=.04, ha="left", fontsize=15, fontweight="bold")
    fig.text(.04, .015, "只判生成句末的数字；圆点/叉为日志中打印的评测点，不等于完整过程正确。", fontsize=9.5, color="#52645a")
    fig.tight_layout(rect=(0, .085, 1, .95))
    fig.savefig(OUT / "02_math_timelines.png")
    plt.close(fig)


if __name__ == "__main__":
    training_curve()
    math_timelines()
    print("wrote figures to", OUT)