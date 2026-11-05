from pathlib import Path
import zipfile
import json
import csv
import hashlib
import statistics
from collections import defaultdict

try:
    import matplotlib.pyplot as plt
    PLOTS_AVAILABLE = True
except ImportError:
    PLOTS_AVAILABLE = False

BASE = Path(r"D:\DSN_Project\cloud\kaggle\experiment_exports")
OUT = BASE / "analysis_outputs"
OUT.mkdir(exist_ok=True)

EXPECTED = [
    "resnet18_no_flip_84379f5ec71e",
    "resnet18_horizontal_flip_06a436565256",
    "efficientnet_b0_no_flip_172a343a928e",
    "efficientnet_b0_horizontal_flip_6a975bd7d674",
    "mobilenet_v2_no_flip_42c7dd238088",
    "mobilenet_v2_horizontal_flip_98e1f9823674",
]

summaries = []
histories = []
provenance = []
integrity = []

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

print("=" * 75)
print("CARDIOMEGALY EXPERIMENT ANALYSIS")
print("=" * 75)

for exp_id in EXPECTED:
    archive = BASE / f"{exp_id}.zip"

    if not archive.exists():
        raise FileNotFoundError(f"Missing archive: {archive}")

    with zipfile.ZipFile(archive, "r") as z:
        names = set(z.namelist())

        required = {
            "experiment_summary.json",
            "effective_config.json",
            "training_history.csv",
            "environment.json",
            "artifact_provenance.json",
        }

        missing = required - names
        if missing:
            raise RuntimeError(f"{exp_id}: missing files {missing}")

        summary_bytes = z.read("experiment_summary.json")
        config_bytes = z.read("effective_config.json")
        history_bytes = z.read("training_history.csv")
        provenance_bytes = z.read("artifact_provenance.json")
        environment_bytes = z.read("environment.json")

        summary = json.loads(summary_bytes)
        config = json.loads(config_bytes)
        prov = json.loads(provenance_bytes)
        env = json.loads(environment_bytes)

        if summary["experiment_id"] != exp_id:
            raise ValueError(f"Experiment ID mismatch: {exp_id}")

        if summary.get("test_evaluated") is not False:
            raise ValueError(f"Unexpected test evaluation status: {exp_id}")

        rows = list(csv.DictReader(
            history_bytes.decode("utf-8-sig").splitlines()
        ))

        if len(rows) != 15:
            raise ValueError(
                f"{exp_id}: expected 15 history rows, got {len(rows)}"
            )

        architecture = summary["architecture"]
        flip = bool(summary["horizontal_flip_enabled"])

        if architecture != config["architecture"]:
            raise ValueError(f"Architecture mismatch: {exp_id}")

        if flip != bool(config["horizontal_flip_enabled"]):
            raise ValueError(f"Augmentation mismatch: {exp_id}")

        for row in rows:
            if row["status"] != "completed" or row["error"].strip():
                raise ValueError(
                    f"Training status/error problem in {exp_id}"
                )

            row["horizontal_flip_enabled"] = flip
            row["phase"] = int(row["phase"])
            row["epoch"] = int(row["epoch"])
            row["global_epoch"] = (
                row["epoch"] if row["phase"] == 1
                else 3 + row["epoch"]
            )

            for key in [
                "training_loss",
                "validation_loss",
                "validation_roc_auc",
                "learning_rate",
                "epoch_duration_seconds",
            ]:
                row[key] = float(row[key])

            row["experiment_id"] = exp_id
            histories.append(row)

        # Check that the best ROC-AUC in history agrees with summary.
        max_history_auc = max(
            r["validation_roc_auc"] for r in rows
        )

        auc_matches = abs(
            max_history_auc - summary["best_validation_roc_auc"]
        ) < 1e-8

        summaries.append({
            "experiment_id": exp_id,
            "architecture": architecture,
            "horizontal_flip_enabled": flip,
            "best_validation_roc_auc":
                summary["best_validation_roc_auc"],
            "best_validation_loss":
                summary["best_validation_loss"],
            "epochs_recorded": summary["epochs_recorded_this_run"],
            "best_checkpoint": summary["best_checkpoint"],
            "test_evaluated": summary["test_evaluated"],
            "seed": config["seed"],
            "batch_size": config["batch_size"],
            "initialization": config["initialization"],
            "history_rows": len(rows),
            "best_auc_matches_history": auc_matches,
        })

        provenance.append({
            "experiment_id": exp_id,
            "artifact_provenance": prov,
            "environment": env,
        })

        integrity.append({
            "experiment_id": exp_id,
            "archive_exists": True,
            "required_files_present": True,
            "history_rows": len(rows),
            "all_epochs_completed": True,
            "test_evaluated": summary["test_evaluated"],
            "config_sha256": sha256_bytes(config_bytes),
            "history_sha256": sha256_bytes(history_bytes),
            "summary_sha256": sha256_bytes(summary_bytes),
            "zip_size_MB": round(archive.stat().st_size / 1024**2, 2),
            "best_auc_matches_history": auc_matches,
        })

        print(
            f"Verified: {exp_id} | "
            f"15 epochs | ROC-AUC: "
            f"{summary['best_validation_roc_auc']:.5f}"
        )

# Save consolidated results
with open(OUT / "consolidated_experiment_results.csv",
          "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
    writer.writeheader()
    writer.writerows(summaries)

# Save all 90 history records
history_fields = [
    "experiment_id", "architecture", "horizontal_flip_enabled",
    "phase", "epoch", "global_epoch", "training_loss",
    "validation_loss", "validation_roc_auc", "learning_rate",
    "epoch_duration_seconds", "status", "error"
]

with open(OUT / "all_training_history.csv",
          "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=history_fields,
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(histories)

# Compare the flip conditions within each architecture
effects = []

for architecture in ["resnet18", "efficientnet_b0", "mobilenet_v2"]:
    no_flip = next(
        x for x in summaries
        if x["architecture"] == architecture
        and not x["horizontal_flip_enabled"]
    )
    flip = next(
        x for x in summaries
        if x["architecture"] == architecture
        and x["horizontal_flip_enabled"]
    )

    effects.append({
        "architecture": architecture,
        "roc_auc_without_flip": no_flip["best_validation_roc_auc"],
        "roc_auc_with_flip": flip["best_validation_roc_auc"],
        "roc_auc_delta_flip_minus_no_flip":
            flip["best_validation_roc_auc"]
            - no_flip["best_validation_roc_auc"],
        "loss_without_flip": no_flip["best_validation_loss"],
        "loss_with_flip": flip["best_validation_loss"],
        "loss_delta_flip_minus_no_flip":
            flip["best_validation_loss"]
            - no_flip["best_validation_loss"],
    })

with open(OUT / "horizontal_flip_comparison.csv",
          "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(effects[0].keys()))
    writer.writeheader()
    writer.writerows(effects)

# Save provenance and integrity records
with open(OUT / "provenance_and_environment.json",
          "w", encoding="utf-8") as f:
    json.dump(provenance, f, indent=2)

with open(OUT / "artifact_integrity_report.json",
          "w", encoding="utf-8") as f:
    json.dump(integrity, f, indent=2)

# Generate charts
if PLOTS_AVAILABLE:
    order = [
        "resnet18_no_flip_84379f5ec71e",
        "resnet18_horizontal_flip_06a436565256",
        "efficientnet_b0_no_flip_172a343a928e",
        "efficientnet_b0_horizontal_flip_6a975bd7d674",
        "mobilenet_v2_no_flip_42c7dd238088",
        "mobilenet_v2_horizontal_flip_98e1f9823674",
    ]

    summary_map = {x["experiment_id"]: x for x in summaries}

    labels = [
        summary_map[x]["architecture"]
        + (" + Flip" if summary_map[x]["horizontal_flip_enabled"]
           else " - No Flip")
        for x in order
    ]

    auc_values = [
        summary_map[x]["best_validation_roc_auc"] for x in order
    ]

    loss_values = [
        summary_map[x]["best_validation_loss"] for x in order
    ]

    plt.figure(figsize=(11, 6))
    plt.bar(labels, auc_values)
    plt.ylabel("Best Validation ROC-AUC")
    plt.title("Validation ROC-AUC Across Six Experiments")
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "validation_roc_auc_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(11, 6))
    plt.bar(labels, loss_values)
    plt.ylabel("Validation Loss at Selected Checkpoint")
    plt.title("Validation Loss Across Six Experiments")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "validation_loss_comparison.png", dpi=200)
    plt.close()

    # Three architecture-specific training curve figures
    for architecture in ["resnet18", "efficientnet_b0", "mobilenet_v2"]:
        plt.figure(figsize=(10, 6))

        for flip in [False, True]:
            exp = next(
                x for x in summaries
                if x["architecture"] == architecture
                and x["horizontal_flip_enabled"] == flip
            )

            exp_rows = sorted(
                [r for r in histories
                 if r["experiment_id"] == exp["experiment_id"]],
                key=lambda r: r["global_epoch"]
            )

            condition = "Flip enabled" if flip else "Flip disabled"
            epochs = [r["global_epoch"] for r in exp_rows]

            plt.plot(
                epochs,
                [r["training_loss"] for r in exp_rows],
                marker="o",
                label=f"{condition} - Training"
            )

            plt.plot(
                epochs,
                [r["validation_loss"] for r in exp_rows],
                marker="s",
                linestyle="--",
                label=f"{condition} - Validation"
            )

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"{architecture}: Training and Validation Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            OUT / f"{architecture}_training_curves.png",
            dpi=200
        )
        plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(
        [x["architecture"] for x in effects],
        [x["roc_auc_delta_flip_minus_no_flip"] for x in effects]
    )
    plt.axhline(0, linewidth=1)
    plt.ylabel("ROC-AUC Difference (Flip - No Flip)")
    plt.title("Effect of Horizontal Flip on Validation ROC-AUC")
    plt.tight_layout()
    plt.savefig(OUT / "horizontal_flip_effect.png", dpi=200)
    plt.close()

else:
    print("\nMatplotlib not installed. CSV files were still generated.")
    print("Install plots dependency using: py -m pip install matplotlib")

# Write a concise report
best = max(summaries, key=lambda x: x["best_validation_roc_auc"])

report = [
    "# Cardiomegaly CNN Experiment Analysis",
    "",
    "Six archived training experiments were processed.",
    "Each experiment contains 15 completed history records.",
    "Held-out test evaluation was not performed.",
    "",
    f"Highest validation ROC-AUC: {best['architecture']} "
    f"(horizontal flip: {best['horizontal_flip_enabled']}) "
    f"= {best['best_validation_roc_auc']:.6f}.",
    "",
    "## Horizontal flip differences",
]

for e in effects:
    report.append(
        f"- {e['architecture']}: ROC-AUC delta = "
        f"{e['roc_auc_delta_flip_minus_no_flip']:+.6f}; "
        f"validation-loss delta = "
        f"{e['loss_delta_flip_minus_no_flip']:+.6f}."
    )

report += [
    "",
    "## Important limitations",
    "- These are validation results, not held-out test results.",
    "- A single seed was used for these six runs.",
    "- These results alone do not establish statistical significance.",
    "- Patient-level independence must be confirmed separately.",
]

(OUT / "analysis_summary.md").write_text(
    "\n".join(report), encoding="utf-8"
)

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)
print("Experiments processed:", len(summaries))
print("Total epoch records:", len(histories))
print("Output directory:", OUT)
print("\nGenerated files:")

for file in sorted(OUT.iterdir()):
    print(f"  {file.name} ({file.stat().st_size / 1024:.1f} KB)")
