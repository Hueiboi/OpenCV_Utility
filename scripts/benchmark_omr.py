"""
scripts/benchmark_omr.py - Chạy thực nghiệm định lượng & Ablation Study
so sánh Baseline (Otsu toàn cục, không tự xoay) vs Smart OMR mới
(Fiducial + Auto-Orientation + Illumination Norm + Circular Mask + Relative Classifier).

Cách chạy:
    python scripts/benchmark_omr.py --samples 12 --output-dir output/benchmark
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipelines import omr
from pipelines.omr_template import OPTIONS, fill_synthetic_sheet, get_template, render_sheet


def _shadow_gradient(img: np.ndarray, strength: float = 0.62) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.linspace(1.0 - strength, 1.0, w, dtype=np.float32)
    y = np.linspace(1.0 - strength * 0.4, 1.0, h, dtype=np.float32)
    mask = np.outer(y, x)[:, :, None]
    return np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def _perspective_tilt(img: np.ndarray, tilt: float = 0.045) -> np.ndarray:
    h, w = img.shape[:2]
    pad = 85
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx, dy = int(w * tilt), int(h * tilt * 0.6)
    dst = np.array(
        [[pad + dx, pad + dy], [pad + w - dx, pad], [pad + w, pad + h - dy], [pad, pad + h]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, M, (w + 2 * pad, h + 2 * pad), borderMode=cv2.BORDER_CONSTANT, borderValue=(42, 48, 58)
    )


def _gaussian_noise_and_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    noise = rng.normal(0, 7.0, blurred.shape).astype(np.float32)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def run_benchmark(samples_per_scenario: int, output_dir: Path, template_id: str = "20_cau"):
    output_dir.mkdir(parents=True, exist_ok=True)
    tmpl = get_template(template_id)
    base_sheet = render_sheet(tmpl)
    rng = np.random.default_rng(2026)

    scenarios = [
        ("clean", "Ảnh sạch chuẩn"),
        ("rotated_180", "Xoay ngược 180°"),
        ("rotated_90", "Xoay ngang 90°"),
        ("shadow", "Bóng đổ mạnh (62%)"),
        ("perspective", "Nghiêng phối cảnh + nhiễu"),
        ("faint_pencil", "Tô bút chì nhạt"),
    ]

    summary = {}
    saved_steps_vis = False

    for sc_id, sc_label in scenarios:
        summary[sc_id] = {"label": sc_label}
        for mode in ("baseline_otsu", "smart"):
            total_q = 0
            correct_q = 0
            exact_sheets = 0
            sbd_ok = 0
            times_ms = []

            for i in range(samples_per_scenario):
                key = "".join(rng.choice(OPTIONS, size=tmpl.num_questions))
                gt_answers = {q + 1: [str(rng.choice(OPTIONS))] for q in range(tmpl.num_questions)}
                gt_sbd = f"{rng.integers(100000, 999999)}"
                gt_code = f"{rng.integers(100, 999)}"

                intensity = 135 if sc_id == "faint_pencil" else 25
                img = fill_synthetic_sheet(
                    tmpl, gt_answers, sbd=gt_sbd, exam_code=gt_code,
                    fill_intensity=intensity, base_sheet=base_sheet,
                )

                if sc_id == "rotated_180":
                    img = cv2.rotate(img, cv2.ROTATE_180)
                elif sc_id == "rotated_90":
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif sc_id == "shadow":
                    img = _shadow_gradient(img, strength=0.62)
                elif sc_id == "perspective":
                    img = _gaussian_noise_and_blur(_perspective_tilt(img, tilt=0.045), rng)

                need_steps = (not saved_steps_vis) and sc_id == "shadow" and mode == "smart" and i == 0
                res = omr.grade_smart_sheet(
                    img,
                    key=key,
                    template=tmpl,
                    mode=mode,
                    low_thresh=0.20 if mode == "baseline_otsu" else 0.18,
                    high_thresh=0.50 if mode == "baseline_otsu" else 0.34,
                    return_steps=need_steps,
                )
                times_ms.append(res["elapsed_ms"])

                if need_steps and res.get("steps"):
                    _save_pipeline_strip(res["steps"], output_dir / "pipeline_steps_shadow.png")
                    saved_steps_vis = True

                sheet_matched = True
                if res["found"]:
                    if res["sbd"] == gt_sbd:
                        sbd_ok += 1
                    for q_idx, d in enumerate(res["details"]):
                        total_q += 1
                        if d["chon"] == gt_answers[q_idx + 1][0]:
                            correct_q += 1
                        else:
                            sheet_matched = False
                else:
                    total_q += tmpl.num_questions
                    sheet_matched = False

                if sheet_matched:
                    exact_sheets += 1

            summary[sc_id][mode] = {
                "bubble_acc": round((correct_q / max(1, total_q)) * 100.0, 2),
                "sheet_exact": round((exact_sheets / max(1, samples_per_scenario)) * 100.0, 2),
                "sbd_acc": round((sbd_ok / max(1, samples_per_scenario)) * 100.0, 2),
                "avg_ms": round(float(np.mean(times_ms)), 1),
            }

    _write_markdown_report(summary, scenarios, samples_per_scenario, tmpl.display_name, output_dir / "ablation_report.md")
    _plot_ablation_chart(summary, scenarios, output_dir / "ablation_chart.png")
    print(f"Benchmark hoàn tất! Đã lưu báo cáo tại: {output_dir}")


def _save_pipeline_strip(steps: dict, out_path: Path):
    """Ghép 6 ảnh trung gian của pipeline Smart OMR thành 1 hình minh hoạ cho báo cáo."""
    keys = [
        ("original", "1. Anh goc (bong do)"),
        ("markers_detected", "2. Do 4 moc Fiducial"),
        ("warped", "3. Keo phang & Tu xoay"),
        ("illumination_norm", "4. Triet tieu bong do"),
        ("heatmap", "5. Ban do nhiet to"),
        ("annotated", "6. Ket qua cham"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 10))
    for ax, (k, title) in zip(axes.flat, keys):
        im = steps[k]
        if im.ndim == 3:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ablation_chart(summary: dict, scenarios: list, out_path: Path):
    labels = [sc_label for _, sc_label in scenarios]
    base_vals = [summary[sc_id]["baseline_otsu"]["bubble_acc"] for sc_id, _ in scenarios]
    smart_vals = [summary[sc_id]["smart"]["bubble_acc"] for sc_id, _ in scenarios]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    b1 = ax.bar(x - width / 2, base_vals, width, label="Baseline (Otsu cũ)", color="#ef4444", alpha=0.85)
    b2 = ax.bar(x + width / 2, smart_vals, width, label="Smart OMR (Mới)", color="#2563eb", alpha=0.92)

    ax.set_ylabel("Độ chính xác nhận diện ô tô (%)")
    ax.set_title("Ablation Study: Baseline Otsu cũ vs Smart OMR mới trên 6 điều kiện chụp")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def _write_markdown_report(summary: dict, scenarios: list, n: int, tmpl_name: str, out_path: Path):
    lines = [
        f"# Kết quả Thực nghiệm & Ablation Study — Smart OMR ({tmpl_name})",
        "",
        f"- Số mẫu kiểm thử mỗi kịch bản: **{n} phiếu** (tổng **{n * len(scenarios)} phiếu**).",
        "- So sánh trực tiếp giữa **Baseline (Otsu toàn cục, không tự xoay)** và **Smart OMR (Fiducial + Auto-Orientation + Illumination Normalization + Circular Mask + Relative Classifier)**.",
        "",
        "| Kịch bản kiểm thử | Baseline Bubble Acc (%) | Smart OMR Bubble Acc (%) | Smart Sheet Exact (%) | Smart SBD Acc (%) | Tốc độ TB (ms/tờ) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc_id, sc_label in scenarios:
        b = summary[sc_id]["baseline_otsu"]
        s = summary[sc_id]["smart"]
        lines.append(
            f"| {sc_label} | {b['bubble_acc']:.2f}% | **{s['bubble_acc']:.2f}%** | {s['sheet_exact']:.2f}% | {s['sbd_acc']:.2f}% | {s['avg_ms']:.1f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy benchmark Ablation Study cho Smart OMR")
    parser.add_argument("--samples", type=int, default=10, help="Số phiếu mỗi kịch bản")
    parser.add_argument("--template", type=str, default="20_cau", help="Mã mẫu phiếu (10_cau, 20_cau, 40_cau, 50_cau)")
    parser.add_argument("--output-dir", type=str, default="output/benchmark", help="Thư mục xuất kết quả")
    args = parser.parse_args()
    run_benchmark(args.samples, Path(args.output_dir), template_id=args.template)
