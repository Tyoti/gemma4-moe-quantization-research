"""Render the four publication figures from the staged aggregate CSVs."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
M1, HYBRID = "#20598c", "#24724f"
NAMES = {
    "C_Official": "Official C",
    "M1": "M1",
    "D36_Hybrid": "D36-Hybrid",
    "N704_3L_B": "N704_3L_B",
    "Native704_Q2K": "Native704-Q2K",
    "MP34_Local": "MP34-Local",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "axes.axisbelow": True,
})


def load_csv(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)


def fig1_bpw_vram_tradeoff():
    rows = {row["model_id"]: row for row in load_csv("model_comparison_summary.csv")}
    order = ["C_Official", "M1", "D36_Hybrid", "N704_3L_B", "Native704_Q2K", "MP34_Local"]
    selected = [rows[key] for key in order]
    names = [NAMES[key] for key in order]
    colors = ["#777777", M1, HYBRID, "#8a568d", "#a45a1e", "#436d75"]
    fig, (size, buffer) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")

    sizes = [int(row["file_bytes"]) / 1e9 for row in selected]
    bits = [float(row["orig_bpw"]) for row in selected]
    offsets = {
        "Official C": (-8, -15), "M1": (7, -12), "D36-Hybrid": (8, 10),
        "N704_3L_B": (14, 7), "Native704-Q2K": (31, -8), "MP34-Local": (2, -22),
    }
    for label, x, y, color in zip(names, bits, sizes, colors):
        size.scatter(x, y, color=color, s=46)
        dx, dy = offsets[label]
        size.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                      ha="right" if dx < 0 else "left", fontsize=8.5,
                      arrowprops={"arrowstyle": "-", "color": color, "lw": 0.55})
    size.margins(x=0.19, y=0.15)
    size.grid()
    size.set(title="Text GGUF size", xlabel="Original-element bits per weight",
             ylabel="File size (decimal GB)")

    mib = [float(row["cuda_weight_buffer_mib"]) for row in selected]
    bars = buffer.barh(names, mib, color=colors, height=0.62)
    buffer.bar_label(bars, [f"{value:,.0f}" for value in mib], padding=5, fontsize=9)
    buffer.invert_yaxis()
    buffer.set_xlim(0, max(mib) * 1.18)
    buffer.grid(axis="x")
    buffer.set(title="Measured CUDA weight buffer", xlabel="Weight buffer (MiB)")

    save(fig, "fig1_bpw_vram_tradeoff")


def fig2_context_vram_and_tps():
    rows = [row for row in load_csv("context_vram_throughput_8k_to_64k.csv")
            if row["benchmark_suite"] == "Phase 8B Context Bench"]
    fig, (memory, short, long) = plt.subplots(1, 3, figsize=(13.2, 4.4), layout="constrained")
    for model, color in (("M1", M1), ("D36_Hybrid", HYBRID)):
        selected = sorted((row for row in rows if row["system"] == model),
                          key=lambda row: int(row["n_ctx"]))
        settings = [f'{int(row["n_ctx"]) // 1024}K' for row in selected]
        for column, style, workload in (
            ("device_peak_vram_mib", "-", "short"),
            ("long_input_device_peak_vram_mib", "--", "long"),
        ):
            memory.plot(settings, [float(row[column]) for row in selected], style,
                        color=color, label=f"{NAMES[model]}, {workload}")
        for axis, column in ((short, "tg128_tps"), (long, "tg_long_tps")):
            axis.plot(settings, [float(row[column]) for row in selected], "o-",
                      color=color, label=NAMES[model])

    prompts = [int(row["long_prompt_tokens"]) for row in sorted(
        (row for row in rows if row["system"] == "M1"), key=lambda row: int(row["n_ctx"])
    )]
    memory.set(title="Peak device VRAM", ylabel="Device peak (MiB)")
    short.set(title="Short decode (tg128)", ylabel="Decode (tokens/s)")
    long.set(title="Decode after long input", ylabel="Decode (tokens/s)")
    long.set_xticks(range(len(prompts)), [
        f"{setting}\n{tokens:,} input" for setting, tokens in zip(settings, prompts)
    ], fontsize=8.5)
    for axis in (memory, short, long):
        axis.set_xlabel("Configured F16 KV context")
        axis.grid(axis="y")
        axis.legend(fontsize=8)
    short.set_ylim(120, 175)
    long.set_ylim(short.get_ylim())
    save(fig, "fig2_context_vram_and_tps")


def accuracy(raw):
    correct, total = raw.split()[0].split("/")
    return 100 * int(correct) / int(total)


def paired_bars(axis, labels, first, second, legends, colors, limit, fmt):
    x = range(len(labels))
    width = 0.34
    for shift, values, label, color in zip((-width / 2, width / 2),
                                          (first, second), legends, colors):
        bars = axis.bar([i + shift for i in x], values, width=width, color=color, label=label)
        axis.bar_label(bars, [format(value, fmt) for value in values], padding=3, fontsize=8.5)
    axis.set_xticks(x, labels, fontsize=9)
    axis.set_ylim(0, limit)
    axis.grid(axis="y")


def fig3_final_holdout_and_dev_quality():
    holdout = {(row["benchmark"], row["metric"]): row
               for row in load_csv("final_holdout_m1_vs_d36hybrid.csv")}
    benchmarks = [
        ("ARC_Challenge_221", "Correct / Total"),
        ("GSM8K_300", "Correct / Total"),
        ("NTREX_EN2KO_112", "Corpus chrF"),
        ("NTREX_EN2JA_112", "Corpus chrF"),
        ("NTREX_EN2KO_30_Consensus", "Fidelity Preference (M1:Hybrid:Tie)"),
        ("NTREX_EN2JA_30_Consensus", "Fidelity Preference (M1:Hybrid:Tie)"),
    ]
    fig, ((reasoning, chrf), (review, dev)) = plt.subplots(
        2, 2, figsize=(11.4, 6.9), layout="constrained"
    )
    panels = (
        (reasoning, benchmarks[:2], ["ARC-221", "GSM-300"], accuracy, 110, ".1f",
         "Phase 8 final reasoning", "Accuracy (%)"),
        (chrf, benchmarks[2:4], ["EN→KO", "EN→JA"], float, 100, ".2f",
         "Phase 8 final translation", "Corpus chrF (0–100)"),
        (review, benchmarks[4:], ["EN→KO", "EN→JA"], lambda raw: int(raw.split()[0]), 30, "d",
         "Phase 8 final blinded model preference", "Wins (30 passages per language)"),
    )
    for axis, keys, labels, parse, upper, fmt, title, unit in panels:
        matched = [holdout[key] for key in keys]
        first = [parse(row["m1_value"]) for row in matched]
        second = [parse(row["d36_hybrid_value"]) for row in matched]
        if axis is review:
            labels = [f"{label}\n{30 - a - b} ties" for label, a, b in zip(labels, first, second)]
        paired_bars(axis, labels, first, second, ("M1", "D36-Hybrid"), (M1, HYBRID), upper, fmt)
        axis.set(title=title, ylabel=unit)
    review.set_xlabel("Model reviewers (not human); ties excluded from wins", fontsize=8.5)
    reasoning.legend(loc="lower right", fontsize=8.5)

    dev_order = ["M1", "D36_Hybrid", "MP34_Local", "Native704_Q2K", "N704_3L_B"]
    summary = {row["model_id"]: row for row in load_csv("model_comparison_summary.csv")}
    paired_bars(dev, [NAMES[key].replace("Native704-", "Native704-\n") for key in dev_order],
                [accuracy(summary[key]["dev_arc78"]) for key in dev_order],
                [accuracy(summary[key]["dev_gsm200"]) for key in dev_order],
                ("ARC Dev (78)", "GSM8K Dev (200)"), ("#537fa6", "#b36226"), 110, ".1f")
    dev.set(title="Development reasoning", ylabel="Accuracy (%)")
    dev.legend(loc="lower right", fontsize=8.5)
    save(fig, "fig3_final_holdout_and_dev_quality")


def fig4_vjp_footprint_and_kl_semantic_gap():
    vjp = load_csv("blockwise_vjp_memory_profile.csv")
    fp32, bf16 = [row for row in vjp if row["experiment"] == "Phase9F_Stage1a_2Block"]
    streamed = next(row for row in vjp if row["experiment"] == "Phase9F_Stage1b_23Block"
                    and row["activation_mode"] == "Continuous BF16"
                    and row["scope"].endswith("120 tokens"))
    memory = [float(row["gpu_alloc_peak_mib"]) for row in (fp32, bf16, streamed)]
    memory.append(float(streamed["device_vram_peak_mib"]))

    fig, (footprint, kl, semantic) = plt.subplots(
        1, 3, figsize=(13.4, 4.2), width_ratios=(1.35, 1, 1), layout="constrained"
    )
    bars = footprint.barh(
        ["2-block FP32\nPyTorch allocated", "2-block BF16\nPyTorch allocated",
         "23-block BF16\nPyTorch allocated", "23-block BF16\nDevice peak"],
        memory, color=["#6a788a", "#6a788a", HYBRID, "#8a568d"],
    )
    footprint.bar_label(bars, [f"{n:,.1f}" for n in memory], padding=4, fontsize=8.5)
    footprint.invert_yaxis()
    footprint.set_xlim(0, max(memory) * 1.2)
    footprint.set(title="Phase 9F memory profile", xlabel="Peak memory (MiB)")
    footprint.grid(axis="x")

    chosen = ["Native704_Q2K", "N704_3L_B (L24/28/29)", "N704_6L_C (L24-29)"]
    rows = {row["system"]: row for row in load_csv("phase10b_selective_recovery_summary.csv")
            if row["round_or_source"] == "Neon_Stage2_6L"}
    labels = ["Native704-\nQ2K", "N704_3L_B", "N704_6L_C"]
    values = [float(rows[key]["unseen_kl_vs_c"]) for key in chosen]
    counts = [int(rows[key]["ntrex30_major_plus"]) for key in chosen]
    kl.plot(labels, values, "o-", color=M1)
    for label, value in zip(labels, values):
        kl.annotate(f"{value:.3f}", (label, value), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8.5)
    kl.margins(x=0.13)
    kl.set_ylim(min(values) - 0.02, max(values) + 0.024)
    kl.set(title="Phase 10B unseen dev KL", ylabel="KL(C || candidate)")

    bars = semantic.bar(labels, counts, color="#a34e48", width=0.6)
    semantic.bar_label(bars, padding=3, fontsize=8.5)
    semantic.set_ylim(0, 30)
    semantic.set(title="Phase 10B blinded dev review",
                 ylabel="NTREX major+ passages (of 30)",
                 xlabel="6-layer dev round, one model reviewer")
    for axis in (kl, semantic):
        axis.tick_params(axis="x", labelsize=8.5)
        axis.grid(axis="y")
    save(fig, "fig4_vjp_footprint_and_kl_semantic_gap")


def main():
    FIGURES.mkdir(exist_ok=True)
    fig1_bpw_vram_tradeoff()
    fig2_context_vram_and_tps()
    fig3_final_holdout_and_dev_quality()
    fig4_vjp_footprint_and_kl_semantic_gap()


if __name__ == "__main__":
    main()
