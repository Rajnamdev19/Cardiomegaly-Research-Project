from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent / "figures" / "latex"


def box(ax, xy, wh, title, lines, face):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor=face,
        edgecolor="#4b5563",
        linewidth=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.018,
        y + h - 0.035,
        title,
        fontsize=10,
        fontweight="bold",
        color="#1f2937",
        transform=ax.transAxes,
        va="top",
    )
    ax.text(
        x + 0.018,
        y + h - 0.085,
        "\n".join(lines),
        fontsize=7.4,
        color="#374151",
        transform=ax.transAxes,
        va="top",
        linespacing=1.35,
    )
    return patch


def arrow(ax, start, end, color="#4b5563", style="-|>", rad=0.0):
    patch = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle=style,
        mutation_scale=10,
        linewidth=1.2,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(patch)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16.0, 7.5), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.965,
        "Study Workflow: Cardiomegaly Classification and Audited Evaluation",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="top",
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.928,
        "Controlled development/validation precedes frozen test evaluation",
        fontsize=9,
        ha="center",
        va="top",
        color="#4b5563",
        transform=ax.transAxes,
    )

    top_y = 0.58
    top_h = 0.31
    widths = [0.18, 0.18, 0.18, 0.18, 0.18]
    xs = [0.018, 0.212, 0.406, 0.600, 0.794]
    box(
        ax,
        (xs[0], top_y),
        (widths[0], top_h),
        "1. Dataset and Splits",
        [
            "5,552 grayscale PNG images",
            "128 x 128; image-level split",
            "Train 3,994",
            "Validation 444",
            "Held-out test 1,114",
            "Patient IDs unavailable",
            "Independence unknown",
        ],
        "#e8f1fa",
    )
    box(
        ax,
        (xs[1], top_y),
        (widths[1], top_h),
        "2. Six Training Conditions",
        [
            "ResNet18: no flip / flip",
            "EfficientNet-B0: no flip / flip",
            "MobileNetV2: no flip / flip",
            "Shared preprocessing",
            "Seed 42; batch size 32",
        ],
        "#e8f1fa",
    )
    box(
        ax,
        (xs[2], top_y),
        (widths[2], top_h),
        "3. Two-Phase Training",
        [
            "15 epochs total",
            "Phase 1: epochs 1-3",
            "Head-only; Adam LR 0.001",
            "Phase 2: epochs 4-15",
            "Final block(s) unfrozen",
            "Adam LR 0.0001",
        ],
        "#eaf4ea",
    )
    box(
        ax,
        (xs[3], top_y),
        (widths[3], top_h),
        "4. Validation Selection",
        [
            "Highest validation ROC-AUC",
            "Validation loss breaks ties",
            "Six selected checkpoints",
            "Validation estimates are",
            "selection-affected",
            "No test-set tuning",
        ],
        "#fff2d8",
    )
    box(
        ax,
        (xs[4], top_y),
        (widths[4], top_h),
        "5. Frozen Stage 13 Lock",
        [
            "Six checkpoints frozen",
            "Threshold fixed at 0.5",
            "Test partition held out",
            "Formal authorization",
            "Validation-only Grad-CAM/CAR",
            "not test explainability",
        ],
        "#fde7e7",
    )

    for i in range(4):
        arrow(
            ax,
            (xs[i] + widths[i] + 0.008, top_y + top_h / 2),
            (xs[i + 1] - 0.008, top_y + top_h / 2),
        )

    bottom_y = 0.10
    bottom_h = 0.34
    box(
        ax,
        (0.018, bottom_y),
        (0.20, bottom_h),
        "6A. Attempt 01",
        [
            "Initial one-time inference",
            "Six frozen checkpoints",
            "1,114 rows generated",
            "Filename-stem IDs collided",
            "Only 557 unique IDs",
            "Attempt preserved",
        ],
        "#fde7e7",
    )
    box(
        ax,
        (0.238, bottom_y),
        (0.20, bottom_h),
        "6B. Offline ID Correction",
        [
            "Attempt 02 export lineage",
            "Manifest canonical IDs restored",
            "Identifier column changed only",
            "Prediction values preserved",
            "non_id_cells_changed = 0",
            "No second inference",
        ],
        "#e8f5f1",
    )
    box(
        ax,
        (0.458, bottom_y),
        (0.21, bottom_h),
        "6C. Corrected-Test Analysis",
        [
            "Metrics from Attempt 02 exports",
            "ROC-AUC and AP",
            "Accuracy, F1, calibration",
            "Paired DeLong/McNemar",
            "2,000 image-level resamples",
            "No patient clustering model",
        ],
        "#f0edfa",
    )
    box(
        ax,
        (0.688, bottom_y),
        (0.294, bottom_h),
        "Interpretive Boundaries",
        [
            "Test sample: 557 true / 557 false",
            "Operational labels are not independently adjudicated",
            "Balanced sample; no natural-prevalence estimate",
            "Patient independence and cross-partition overlap unknown",
            "No external, prospective, or clinical validation",
            "Augmentation differences are descriptive",
            "CAR is an activation-distribution proxy, not segmentation or localization",
        ],
        "#f7f7f7",
    )

    arrow(ax, (xs[4] + 0.09, top_y), (0.835, 0.14), color="#a33", rad=-0.12)
    arrow(
        ax, (0.218, bottom_y + bottom_h / 2), (0.238 - 0.008, bottom_y + bottom_h / 2)
    )
    arrow(
        ax, (0.438, bottom_y + bottom_h / 2), (0.458 - 0.008, bottom_y + bottom_h / 2)
    )
    arrow(
        ax, (0.668, bottom_y + bottom_h / 2), (0.688 - 0.008, bottom_y + bottom_h / 2)
    )

    ax.text(
        0.5,
        0.055,
        "Attempt 01 = original inference; Attempt 02 = offline canonical-ID "
        "correction derived from the preserved predictions.",
        ha="center",
        fontsize=7.7,
        color="#374151",
        transform=ax.transAxes,
    )

    output_pdf = OUT_DIR / "study_workflow.pdf"
    output_svg = OUT_DIR / "study_workflow.svg"
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_svg, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(output_pdf)


if __name__ == "__main__":
    main()
