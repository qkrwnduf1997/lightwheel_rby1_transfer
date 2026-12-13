"""Figures and tables for the Week 12 SmolVLA report (Notion page / slides).

  python vla_lab/analysis/report_figures.py --runs ~/vla_lab_runs   # writes vla_lab/analysis/report

Reads the eval folders (results.json, failure_analysis.json, per-episode npz) and the merged oracle
dataset (front-camera frames for the crop illustration). Writes PNGs plus stats.json (paired
McNemar tests on the shared seeds 100000-100049).
"""
import argparse
import glob
import json
from math import comb
from pathlib import Path

import av
import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path.home() / "datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
TASKS = [f"T{i}" for i in range(1, 11)]
CONFIGS = {   # eval folder -> (label, execution steps per inference)
    "eval_baseline_n10": ("청크 50 · 10스텝 실행", 10),
    "eval_baseline_n25": ("청크 50 · 25스텝 실행", 25),
    "eval_baseline": ("베이스라인 (청크 50)", 50),
    "eval_crop": ("크롭", 50),
    "eval_chunk100": ("청크 100", 100),
    "eval_chunk300": ("청크 300", 300),
    "eval_crop_chunk100": ("크롭 + 청크 100", 100),
}
# reference palette (dataviz skill): baseline in neutral gray, experiments in categorical order
GRAY, BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#8c8b86", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FAIL_COLS = [("approach", "접근"), ("grasp", "파지"), ("transport", "운반"), ("place", "배치·조작"), ("timeout", "시간 초과")]


def setup_style():
    for f in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": "Noto Sans CJK JP", "font.size": 11, "axes.edgecolor": GRID, "axes.linewidth": 1,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 1, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    })


def load_success(run_dir):
    """{task: {seed: bool}} from the per-episode npz files (only the 'success' member is read)."""
    out = {}
    for t in TASKS:
        out[t] = {}
        for f in sorted((run_dir / t).glob("episode_seed*.npz")):
            with np.load(f, allow_pickle=True) as d:
                out[t][int(f.stem.removeprefix("episode_seed"))] = bool(d["success"])
    return out


def mcnemar(a, b):
    """Exact two-sided McNemar test of b vs a on shared (task, seed) keys: (gained, lost, p)."""
    keys = [(t, s) for t in a for s in a[t] if s in b.get(t, {})]
    gained = sum(1 for t, s in keys if b[t][s] and not a[t][s])
    lost = sum(1 for t, s in keys if a[t][s] and not b[t][s])
    n, k = gained + lost, min(gained, lost)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return gained, lost, p, len(keys)


def bar_round(ax, x, h, w, color, horizontal=False, **kw):
    """Bars with a 4 px-ish rounded data end are not native to matplotlib; plain bars + white gap edges."""
    if horizontal:
        return ax.barh(x, h, height=w, color=color, edgecolor=SURFACE, linewidth=2, **kw)
    return ax.bar(x, h, width=w, color=color, edgecolor=SURFACE, linewidth=2, **kw)


def complete(succ, k):
    return k in succ and all(len(succ[k][t]) == 50 for t in TASKS)


def fig_per_task(succ, out):
    series = [("eval_baseline", GRAY), ("eval_crop", BLUE), ("eval_chunk100", ORANGE), ("eval_chunk300", AQUA),
              ("eval_crop_chunk100", YELLOW)]
    series = [(k, c) for k, c in series if complete(succ, k)]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(series)
    x = np.arange(len(TASKS))
    for i, (k, c) in enumerate(series):
        rates = [100 * np.mean(list(succ[k][t].values())) for t in TASKS]
        bar_round(ax, x + (i - (len(series) - 1) / 2) * w, rates, w, c, label=CONFIGS[k][0])
    ax.set_xticks(x, TASKS)
    ax.set_ylim(0, 105)
    ax.set_ylabel("성공률 (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("태스크별 성공률 (태스크당 seed 50개)")
    ax.legend(ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out / "fig_per_task.png", dpi=160)
    plt.close(fig)


def fig_replan(succ, out):
    """Macro success vs execution steps per inference (chunk-size axis)."""
    pts = [("eval_baseline_n10", 10), ("eval_baseline_n25", 25), ("eval_baseline", 50), ("eval_chunk100", 100), ("eval_chunk300", 300)]
    macro = [100 * np.mean([np.mean(list(succ[k][t].values())) for t in TASKS]) for k, _ in pts]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = [s for _, s in pts]
    ax.plot(xs, macro, color=ORANGE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, solid_capstyle="round")
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(s) for s in xs])
    ax.minorticks_off()
    for (k, s), m in zip(pts, macro):
        ax.annotate(f"{m:.1f}%", (s, m), textcoords="offset points", xytext=(0, 10), ha="center", color=INK, fontsize=10)
    ax.text(10, macro[0] - 6, "청크 50, 일부만 실행", color=INK2, fontsize=9, ha="left")
    ax.text(300, macro[-1] - 6, "청크 = 실행 스텝", color=INK2, fontsize=9, ha="right")
    ax.set_ylim(35, 82)
    ax.set_xlabel("재추론 간격 (한 번 추론 후 실행하는 스텝 수, 15 Hz)")
    ax.set_ylabel("평균 성공률 (%)")
    ax.set_title("재추론 간격과 성공률")
    fig.tight_layout()
    fig.savefig(out / "fig_replan.png", dpi=160)
    plt.close(fig)


def fig_paired(stats, out):
    rows = [k for k in ["eval_crop", "eval_baseline_n25", "eval_baseline_n10", "eval_chunk100", "eval_chunk300", "eval_crop_chunk100"]
            if k in stats and stats[k]["n"] == 500]
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.45 * len(rows)))
    y = np.arange(len(rows))[::-1]
    g = [stats[k]["gained"] for k in rows]
    lo = [stats[k]["lost"] for k in rows]
    bar_round(ax, y, g, 0.55, BLUE, horizontal=True, label="베이스라인 실패 → 성공")
    bar_round(ax, y, [-v for v in lo], 0.55, ORANGE, horizontal=True, label="베이스라인 성공 → 실패")
    for yy, k, gg, ll in zip(y, rows, g, lo):
        p = stats[k]["p"]
        ax.text(gg + 3, yy, f"+{gg}", va="center", color=INK, fontsize=10)
        ax.text(-ll - 3, yy, f"−{ll}", va="center", ha="right", color=INK, fontsize=10)
        ax.text(150, yy, f"p = {p:.2g}" if p >= 1e-3 else f"p = {p:.0e}", va="center", ha="left", color=INK2, fontsize=10)
    ax.set_yticks(y, [CONFIGS[k][0] for k in rows])
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-150, 185)
    ax.set_xticks([-120, -80, -40, 0, 40, 80, 120], ["120", "80", "40", "0", "40", "80", "120"])
    ax.set_xlabel("에피소드 수 (같은 seed 500개 기준)")
    ax.grid(axis="y", visible=False)
    ax.set_title("베이스라인 대비 짝비교 (McNemar)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.22))
    fig.tight_layout()
    fig.savefig(out / "fig_paired.png", dpi=160)
    plt.close(fig)


def fig_failures(runs, out):
    keys = [k for k in ["eval_baseline", "eval_crop", "eval_chunk100", "eval_chunk300", "eval_crop_chunk100"]
            if (runs / k / "failure_analysis.json").exists()]
    tables = {k: {r["task"]: r for r in json.loads((runs / k / "failure_analysis.json").read_text())["table"]} for k in keys}
    colors = [GRAY, BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.5 * len(keys)))
    y = np.arange(len(keys))[::-1]
    left = np.zeros(len(keys))
    for (col, name), c in zip(FAIL_COLS, colors):
        v = np.array([sum(tables[k][t][col] for t in TASKS) for k in keys])
        ax.barh(y, v, left=left, height=0.55, color=c, edgecolor=SURFACE, linewidth=2, label=name)
        for yy, ll, vv in zip(y, left, v):
            if vv >= 14:
                ax.text(ll + vv / 2, yy, str(vv), ha="center", va="center", color="white" if c != YELLOW else INK, fontsize=10)
        left += v
    for yy, tot in zip(y, left):
        ax.text(tot + 3, yy, f"{int(tot)}", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, [CONFIGS[k][0] for k in keys])
    ax.set_xlabel("실패 에피소드 수 (전체 500개 중)")
    ax.grid(axis="y", visible=False)
    ax.set_title("실패 단계별 분류")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.25))
    fig.tight_layout()
    fig.savefig(out / "fig_failures.png", dpi=160)
    plt.close(fig)


def t4_curves(run_dir):
    curves, release = [], []
    for f in sorted((run_dir / "T4").glob("episode_seed*.npz")):
        with np.load(f, allow_pickle=True) as d:
            tr = [json.loads(x) for x in d["trace"]]
            g = d["actions"][:, 15]   # left gripper command (T4 pulls with the left hand): 1 open, 0 closed
        j = np.array([t["StorageFurniture136_Drawer001_joint"] for t in tr])
        closed = np.nonzero(g < 0.5)[0]
        if len(closed):   # first re-opening of the gripper after the handle grasp
            after = np.nonzero(g[closed[0]:] >= 0.5)[0]
            if len(after):
                release.append(j[closed[0] + after[0]])
        curves.append(j)
    n = max(300, max(map(len, curves)))
    arr = np.full((len(curves), n), np.nan)
    for i, c in enumerate(curves):
        arr[i, :len(c)] = c
        arr[i, len(c):] = c[-1]   # episodes stop at success; hold the final opening
    return arr, np.array(release)


def fig_t4(runs, out):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    res = {}
    for k, c, chunk in [("eval_baseline", GRAY, 50), ("eval_chunk100", ORANGE, 100)]:
        arr, rel = t4_curves(runs / k)
        res[k] = rel
        t = np.arange(arr.shape[1])[:300]
        med = np.nanmedian(arr, 0)[:300]
        q1, q3 = np.nanpercentile(arr, 25, 0)[:300], np.nanpercentile(arr, 75, 0)[:300]
        ax.fill_between(t, q1, q3, color=c, alpha=0.15, lw=0)
        ax.plot(t, med, color=c, lw=2, label=f"{CONFIGS[k][0]} (중앙값, 사분위 범위)")
        for r in range(chunk, 300, chunk):
            ax.axvline(r, color=c, lw=1, ls=(0, (1, 0)), alpha=0.6, ymin=0, ymax=0.06 if k == "eval_baseline" else 0.12)
    ax.axhline(0.115, color=INK2, lw=1)
    ax.text(297, 0.108, "성공 기준 ≈ 0.115 m", color=INK2, fontsize=9, ha="right")
    ax.set_xlim(0, 300)
    ax.set_xlabel("스텝 (15 Hz)   ·   아래 눈금 = 재추론 시점")
    ax.set_ylabel("서랍 열림 (m)")
    ax.set_title("T4 서랍 열림: 재추론 시점과 당기는 거리")
    ax.legend(loc="center right")
    bins = np.linspace(0.06, 0.2, 15)
    for k, c in [("eval_baseline", GRAY), ("eval_chunk100", ORANGE)]:
        ax2.hist(res[k], bins=bins, color=c, alpha=0.75, edgecolor=SURFACE, linewidth=2, label=CONFIGS[k][0])
    ax2.axvline(0.115, color=INK2, lw=1)
    ax2.set_xlabel("손잡이를 놓는 순간의 서랍 열림 (m)")
    ax2.set_ylabel("에피소드 수")
    ax2.set_title("손잡이를 놓을 때")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_t4.png", dpi=160)
    plt.close(fig)
    return {k: {"median_release": float(np.median(v)), "n": int(len(v)), "ge_0115": int((v >= 0.115).sum())} for k, v in res.items()}


def front_frame(task_instruction, t_s=5.0):
    eps = pd.concat(pd.read_parquet(f) for f in sorted((DATASET / "meta/episodes").glob("*/*.parquet")))
    row = eps[eps["tasks"].map(lambda x: x[0].strip() == task_instruction)].iloc[0]
    pre = "videos/observation.images.front/"
    path = DATASET / pre.rstrip("/") / f"chunk-{int(row[pre + 'chunk_index']):03d}" / f"file-{int(row[pre + 'file_index']):03d}.mp4"
    target = row[pre + "from_timestamp"] + t_s
    with av.open(str(path)) as c:   # AV1: OpenCV's FFmpeg build has no software decoder, PyAV has libdav1d
        for frame in c.decode(video=0):
            if frame.time >= target:
                return frame.to_ndarray(format="rgb24")
    raise RuntimeError(f"{path}: no frame at {target:.2f} s")


def fig_crop(out):
    boxes = json.loads((ROOT / "task_crop_boxes.json").read_text())["boxes_xyxy"]
    rows = list(pd.read_csv(ROOT.parent / "selected_tasks.csv", encoding="utf-8-sig").itertuples())
    instr = {r.Task: r._3.strip() for r in rows}
    show = [("T1", 4.0), ("T4", 5.0), ("T7", 12.0)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), gridspec_kw={"height_ratios": [3, 3.4]})
    for i, (t, ts) in enumerate(show):
        img = front_frame(instr[t], ts)
        x0, y0, x1, y1 = boxes[t]
        a = axes[0, i]
        a.imshow(img)
        a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ORANGE, lw=2.5))
        a.set_title(f"{t} 원본 640×480", fontsize=11)
        a.axis("off")
        b = axes[1, i]
        b.imshow(cv2.resize(img[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_LINEAR))
        b.set_title(f"크롭 {x1 - x0}×{y1 - y0} → 512×512 (×{512 / (x1 - x0) / 0.8:.1f})", fontsize=11)
        b.axis("off")
    fig.suptitle("Exp A: 태스크별 정면 카메라 크롭 (손목 카메라 2대는 그대로)", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "fig_crop.png", dpi=140)
    plt.close(fig)


def fig_pipeline(out):
    """Schematic: SmolVLA inputs -> crop (Exp A) -> VLM -> action expert -> chunk -> execute (Exp C / chunk)."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f1f0ec", ec=GRID, color=INK, lw=1.5, size=10.5):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))

    box(1, 27, 17, 6, "정면 카메라\n640×480")
    box(1, 19, 17, 6, "손목 카메라 ×2")
    box(1, 11, 17, 6, "언어 지시문")
    box(1, 3, 17, 6, "관절 상태 (16)")
    box(23, 27, 15, 6, "태스크별 크롭\n→ 512×512", fc="#d8e7fa", ec=BLUE)
    ax.text(30.5, 34.6, "Exp A", ha="center", color=BLUE, fontsize=10, fontweight="bold")
    arrow(18.6, 30, 22.4, 30)
    arrow(18.6, 14, 22.6, 27.5)   # the instruction selects the box
    box(43, 11, 18, 18, "SmolVLM2\n(비전·언어, 고정)")
    box(66, 11, 16, 18, "Action Expert\n(flow matching,\n학습)")
    for y in (30, 22, 14, 6):
        arrow(38.6 if y == 30 else 18.6, y, 42.4, min(max(y, 12), 28))
    arrow(61.6, 20, 65.4, 20)
    box(87, 19, 21, 10, "행동 청크\nH × 16 (H = chunk_size)", fc="#fbe3d8", ec=ORANGE)
    box(87, 4, 21, 9, "앞 n 스텝 실행 후 재추론\n(n = n_action_steps, 15 Hz)", fc="#fbe3d8", ec=ORANGE)
    ax.text(97.5, 33.6, "Exp C · 청크 실험", ha="center", color=ORANGE, fontsize=10, fontweight="bold")
    arrow(82.6, 22, 86.4, 24)
    arrow(97.5, 18.4, 97.5, 13.6)
    ax.annotate("", (52, 10.4), (86.4, 8), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, ls="--", connectionstyle="arc3,rad=-0.25"))
    ax.text(68, 2.2, "새 관측으로 다음 청크", ha="center", color=INK2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "fig_pipeline.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path.home() / "vla_lab_runs")
    p.add_argument("--out", type=Path, default=ROOT / "analysis/report")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    setup_style()
    succ = {k: load_success(a.runs / k) for k in CONFIGS if (a.runs / k).exists()}
    stats = {}
    for k in succ:
        if k == "eval_baseline":
            continue
        g, lo, pv, n = mcnemar(succ["eval_baseline"], succ[k])
        stats[k] = {"gained": g, "lost": lo, "p": pv, "n": n}
    g, lo, pv, n = mcnemar(succ["eval_chunk100"], succ["eval_chunk300"])
    stats["chunk300_vs_chunk100"] = {"gained": g, "lost": lo, "p": pv, "n": n}
    if "eval_crop_chunk100" in succ:
        g, lo, pv, n = mcnemar(succ["eval_chunk100"], succ["eval_crop_chunk100"])
        stats["crop_chunk100_vs_chunk100"] = {"gained": g, "lost": lo, "p": pv, "n": n}
    stats["per_task"] = {k: {t: [int(sum(v[t].values())), len(v[t])] for t in TASKS} for k, v in succ.items()}
    fig_per_task(succ, a.out)
    fig_replan(succ, a.out)
    fig_paired(stats, a.out)
    fig_failures(a.runs, a.out)
    stats["t4_release"] = fig_t4(a.runs, a.out)
    fig_crop(a.out)
    fig_pipeline(a.out)
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items() if k != "per_task"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
