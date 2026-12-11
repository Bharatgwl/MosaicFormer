"""Plot train/validation curves from a copied Colab training log.

Copyright (c) 2026 Bharat Gusaiwal. All rights reserved.

Example:
python tools/plot_training_log.py --log_path colab_output.txt --output_prefix RESULT/colab_curve
"""

import argparse
import re
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_DIR / "RESULT"

RUN_RE = re.compile(r"^Using device:")
MODEL_RE = re.compile(r"^=+\s*(?P<model>.*?)\s*=+$")
LOSS_RE = re.compile(
    r"Epoch\s+(?P<epoch>\d+)\s+Step\s+(?P<step>\d+):\s+"
    r"train loss\s+(?P<train>[0-9.]+),\s+val loss\s+(?P<val>[0-9.]+)"
)


def resolve_output_prefix(prefix_text):
    prefix = Path(prefix_text)
    if prefix.is_absolute():
        return prefix
    if prefix.parts and prefix.parts[0].upper() == "RESULT":
        return PROJECT_DIR / prefix
    return RESULT_DIR / prefix


def parse_log(log_path):
    rows = []
    run_index = 0
    current_model = None

    for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if RUN_RE.search(line):
            run_index += 1
            current_model = None
            continue

        model_match = MODEL_RE.search(line)
        if model_match:
            current_model = model_match.group("model").strip()
            continue

        loss_match = LOSS_RE.search(line)
        if loss_match and current_model is not None:
            rows.append(
                {
                    "Run": run_index,
                    "Model": current_model,
                    "Epoch": int(loss_match.group("epoch")),
                    "Step": int(loss_match.group("step")),
                    "Train Loss": float(loss_match.group("train")),
                    "Validation Loss": float(loss_match.group("val")),
                }
            )

    return pd.DataFrame(rows)


def plot_curves(curve_data, output_png):
    try:
        import matplotlib
    except ModuleNotFoundError:
        plot_curves_with_pillow(curve_data, output_png)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    for (run_index, model_name), model_rows in curve_data.groupby(["Run", "Model"]):
        label = f"run {run_index}: {model_name}"
        axes[0].plot(model_rows["Step"], model_rows["Train Loss"], marker="o", linewidth=1.6, label=label)
        axes[1].plot(model_rows["Step"], model_rows["Validation Loss"], marker="o", linewidth=1.6, label=label)

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Global Step")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Global Step")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)


def plot_curves_with_pillow(curve_data, output_png):
    from PIL import Image, ImageDraw

    width, height = 1800, 800
    margin_left, margin_right = 95, 35
    margin_top, margin_bottom = 90, 150
    gap = 100
    panel_width = (width - margin_left - margin_right - gap) // 2
    panel_height = height - margin_top - margin_bottom
    colors = ["#2563EB", "#059669", "#DC2626", "#7C3AED", "#EA580C", "#0891B2"]

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    def draw_panel(left, title, y_column):
        top = margin_top
        right = left + panel_width
        bottom = top + panel_height
        x_min, x_max = curve_data["Step"].min(), curve_data["Step"].max()
        y_min, y_max = curve_data[y_column].min(), curve_data[y_column].max()
        y_pad = max((y_max - y_min) * 0.08, 0.01)
        y_min -= y_pad
        y_max += y_pad

        draw.text((left, 35), title, fill="#111111")
        draw.rectangle((left, top, right, bottom), outline="#B8BCC4", width=2)

        for tick in range(6):
            y = top + panel_height * tick / 5
            draw.line((left, y, right, y), fill="#E5E7EB", width=1)

        def px(step):
            if x_max == x_min:
                return left + panel_width / 2
            return left + (step - x_min) / (x_max - x_min) * panel_width

        def py(loss):
            if y_max == y_min:
                return top + panel_height / 2
            return bottom - (loss - y_min) / (y_max - y_min) * panel_height

        for index, ((run_index, model_name), rows) in enumerate(curve_data.groupby(["Run", "Model"])):
            rows = rows.sort_values("Step")
            points = [(px(row["Step"]), py(row[y_column])) for _, row in rows.iterrows()]
            color = colors[index % len(colors)]
            if len(points) > 1:
                draw.line(points, fill=color, width=4)
            for point in points:
                x, y = point
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)

        draw.text((left + panel_width // 2 - 45, bottom + 40), "Global step", fill="#4B5563")
        draw.text((left - 70, top + panel_height // 2), "Loss", fill="#4B5563")
        draw.text((left, bottom + 70), f"y range: {y_min:.2f} to {y_max:.2f}", fill="#4B5563")

    draw_panel(margin_left, "Training Loss", "Train Loss")
    draw_panel(margin_left + panel_width + gap, "Validation Loss", "Validation Loss")

    legend_y = height - 60
    legend_x = margin_left
    for index, ((run_index, model_name), _) in enumerate(curve_data.groupby(["Run", "Model"])):
        color = colors[index % len(colors)]
        draw.rectangle((legend_x, legend_y, legend_x + 22, legend_y + 22), fill=color)
        label = f"run {run_index}: {model_name}"
        draw.text((legend_x + 32, legend_y + 2), label, fill="#111111")
        legend_x += min(420, 120 + len(label) * 8)

    image.save(output_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_path", required=True)
    parser.add_argument("--output_prefix", default="training_curves_from_log")
    parser.add_argument("--run", default="all", help="'all', 'last', or a run number such as 3")
    parser.add_argument("--min_step", type=int, default=None)
    parser.add_argument("--max_step", type=int, default=None)
    args = parser.parse_args()

    curve_data = parse_log(args.log_path)
    if curve_data.empty:
        raise ValueError("No training-loss lines found in the log file.")

    if args.run == "last":
        curve_data = curve_data[curve_data["Run"] == curve_data["Run"].max()]
    elif args.run != "all":
        curve_data = curve_data[curve_data["Run"] == int(args.run)]

    if args.min_step is not None:
        curve_data = curve_data[curve_data["Step"] >= args.min_step]
    if args.max_step is not None:
        curve_data = curve_data[curve_data["Step"] <= args.max_step]

    if curve_data.empty:
        raise ValueError("No rows left after applying the selected run filter.")

    output_prefix = resolve_output_prefix(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    output_csv = output_prefix.with_suffix(".csv")
    output_png = output_prefix.with_suffix(".png")

    curve_data.to_csv(output_csv, index=False)
    plot_curves(curve_data, output_png)

    print(f"Saved curve data: {output_csv}")
    print(f"Saved curve plot: {output_png}")


if __name__ == "__main__":
    main()
