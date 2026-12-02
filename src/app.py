"""KitCheck app: single-image CLI, batch folder inspector, and web server launcher."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from dataset import CENTERS, SIZE
from model import CLASSES, DEFAULT_MODEL, load_model, predict_tray_slots, read_tray

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PART_CLASSES = tuple(c for c in CLASSES if c != "empty")


def parse_recipe(spec: str | None) -> dict[str, int] | None:
    """Parse a kit recipe string like 'washer=2,nut=2,bolt=2' into expected part counts."""
    if not spec or not spec.strip():
        return None
    recipe = {part: 0 for part in PART_CLASSES}
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Định dạng recipe không hợp lệ: '{token}'. Dùng dạng washer=2,nut=2,bolt=2.")
        key, raw_val = (part.strip().lower() for part in token.split("=", maxsplit=1))
        if key not in recipe:
            raise ValueError(f"Loại linh kiện không hợp lệ: '{key}'. Hợp lệ: {', '.join(PART_CLASSES)}.")
        count = int(raw_val)
        if count < 0:
            raise ValueError("Số lượng trong recipe không được âm.")
        recipe[key] = count
    if sum(recipe.values()) != len(CENTERS):
        raise ValueError(f"Tổng số linh kiện trong recipe phải bằng {len(CENTERS)} (hiện tại là {sum(recipe.values())}).")
    return recipe


def evaluate_tray(image: Image.Image, checkpoint: dict, recipe: dict[str, int] | None = None) -> dict:
    """Run slot predictions and apply tray-level completeness & recipe rules."""
    started = perf_counter()
    readings = predict_tray_slots(image, checkpoint)
    latency_ms = round((perf_counter() - started) * 1000.0, 2)

    missing = [r["slot"] for r in readings if r["predicted_empty"]]
    counts = {cls: 0 for cls in CLASSES}
    for r in readings:
        cls = r["predicted_class"]
        if cls in counts:
            counts[cls] += 1

    recipe_diff = None
    mismatches = []
    if recipe is not None:
        recipe_diff = {part: counts[part] - recipe.get(part, 0) for part in PART_CLASSES}
        for part, diff in recipe_diff.items():
            if diff < 0:
                mismatches.append(f"thiếu {-diff} {part}")
            elif diff > 0:
                mismatches.append(f"dư {diff} {part}")

    if missing:
        status = "refill"
        headline = f"BỔ SUNG {len(missing)} Ô: {', '.join(missing)}"
        detail = f"Phát hiện {len(missing)}/6 ô trống cần bổ sung trước khi bàn giao."
    elif mismatches:
        status = "mismatch"
        headline = f"ĐỦ 6 Ô NHƯNG SAI ĐỊNH MỨC: {', '.join(mismatches)}"
        detail = "Cả 6 ô đều có linh kiện nhưng số lượng từng loại chưa khớp định mức bộ."
    else:
        status = "ready"
        headline = "ĐỦ 6 Ô · CÓ THỂ BÀN GIAO" if recipe is None else "ĐỦ BỘ LINH KIỆN · CÓ THỂ BÀN GIAO"
        detail = "Tất cả 6 ô đều đạt yêu cầu kiểm tra."

    return {
        "status": status,
        "headline": headline,
        "detail": detail,
        "missing_slots": missing,
        "counts": counts,
        "recipe": recipe,
        "recipe_diff": recipe_diff,
        "mismatches": mismatches,
        "readings": readings,
        "threshold": float(checkpoint["threshold"]),
        "model_name": checkpoint.get("model_name", checkpoint.get("features", "kitcheck")),
        "latency_ms": latency_ms,
    }


def annotate(image: Image.Image, result: dict) -> Image.Image:
    """Render annotated PNG inspection card showing slot predictions, counts, and decision."""
    width, height = (value * 2 for value in SIZE)
    panel = Image.new("RGB", (width + 48, height + 210), "#f3f5f2")
    panel.paste(image.resize((width, height), Image.Resampling.LANCZOS), (24, 96))
    draw = ImageDraw.Draw(panel)

    status = result["status"]
    missing = result["missing_slots"]
    counts = result["counts"]
    ink = "#142822"
    if status == "refill":
        color = "#a72e21"
        title = f"Refill {len(missing)} of 6 slots"
        note = "Empty slots: " + ", ".join(missing)
    elif status == "mismatch":
        color = "#b25e09"
        title = "Kit recipe mismatch (6 slots filled)"
        diff_parts = []
        for part, diff in (result.get("recipe_diff") or {}).items():
            if diff < 0:
                diff_parts.append(f"need {-diff} {part}")
            elif diff > 0:
                diff_parts.append(f"extra {diff} {part}")
        note = "Adjust parts: " + ", ".join(diff_parts)
    else:
        color = "#196342"
        title = "All 6 slots filled · Ready"
        note = "A part was detected in every slot."

    inventory = (
        f"Inventory: {counts['washer']} washer · {counts['nut']} nut · "
        f"{counts['bolt']} bolt · {counts['empty']} empty"
    )
    meta = f"Model: {result['model_name']} · Empty threshold {result['threshold']:.2f} · {result['latency_ms']:.1f} ms"

    draw.text((24, 14), "KitCheck", font=ImageFont.load_default(size=26), fill=ink)
    draw.text((24, 54), title, font=ImageFont.load_default(size=20), fill=color)
    draw.text((24, height + 108), note, font=ImageFont.load_default(size=18), fill=ink)
    draw.text((24, height + 138), inventory, font=ImageFont.load_default(size=16), fill="#264037")
    draw.text((24, height + 168), meta, font=ImageFont.load_default(size=15), fill="#455b53")

    for (cx, cy), reading in zip(CENTERS, result["readings"]):
        x, y = cx * 2 + 24, cy * 2 + 96
        is_empty = reading["predicted_empty"]
        border = "#f95a49" if is_empty else "#75e2ae"
        label = (
            f"{reading['slot']} · EMPTY ({reading['empty_score']:.2f})"
            if is_empty
            else f"{reading['slot']} · {reading['predicted_class']} ({reading['confidence']:.2f})"
        )
        draw.rounded_rectangle((x - 100, y - 94, x + 100, y + 94), 21, outline=border, width=4)
        draw.rounded_rectangle((x - 96, y - 89, x + 64, y - 62), 7, fill=ink)
        draw.text((x - 90, y - 84), label, font=ImageFont.load_default(size=14), fill=border)
    return panel


def run_batch(
    folder: Path,
    checkpoint: dict,
    recipe: dict[str, int] | None,
    csv_out: Path | None,
    output_dir: Path | None,
) -> None:
    """Inspect all tray images in a folder and summarize ready vs refill counts."""
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"Không tìm thấy ảnh khay trong thư mục: {folder}")

    records = []
    status_counts = {"ready": 0, "refill": 0, "mismatch": 0}
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    for path in images:
        image = read_tray(path)
        res = evaluate_tray(image, checkpoint, recipe)
        status_counts[res["status"]] += 1
        if output_dir:
            annotate(image, res).save(output_dir / f"{path.stem}.png")
        slot_summary = {r["slot"]: r["predicted_class"] for r in res["readings"]}
        records.append(
            {
                "image": path.name,
                "status": res["status"],
                "missing_count": len(res["missing_slots"]),
                "missing_slots": ";".join(res["missing_slots"]),
                "washer": res["counts"]["washer"],
                "nut": res["counts"]["nut"],
                "bolt": res["counts"]["bolt"],
                "empty": res["counts"]["empty"],
                "latency_ms": res["latency_ms"],
                **slot_summary,
            }
        )

    if csv_out:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    print(
        f"KIỂM TRA HÀNG LOẠT {len(images)} KHAY · "
        f"Đủ: {status_counts['ready']} · Thiếu: {status_counts['refill']} · Sai định mức: {status_counts['mismatch']}"
    )
    if csv_out:
        print(f"Báo cáo CSV: {csv_out}")
    if output_dir:
        print(f"Ảnh kết quả: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="KitCheck · kiểm tra khay linh kiện 2×3 (CLI & Web).")
    parser.add_argument("target", nargs="?", type=Path, help="Đường dẫn ảnh hoặc thư mục ảnh khay.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("runs/kitcheck.png"))
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu ảnh annotate khi chạy batch.")
    parser.add_argument("--batch-csv", type=Path, default=None, help="Xuất CSV kết quả khi đầu vào là thư mục.")
    parser.add_argument("--recipe", type=str, default=None, help="Định mức bộ, ví dụ: washer=2,nut=2,bolt=2")
    parser.add_argument("--serve", action="store_true", help="Khởi động giao diện web FastAPI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        import uvicorn
        from web import create_app

        uvicorn.run(create_app(args.model), host=args.host, port=args.port)
        return

    if args.target is None:
        parser.error("Cần chỉ định đường dẫn ảnh/thư mục hoặc dùng --serve để mở Web UI.")

    try:
        recipe = parse_recipe(args.recipe)
        checkpoint = load_model(args.model)
        if args.target.is_dir():
            run_batch(args.target, checkpoint, recipe, args.batch_csv, args.output_dir)
            return

        if args.target.resolve() == args.output.resolve():
            parser.error("Đường dẫn đầu ra cần khác ảnh đầu vào.")
        image = read_tray(args.target)
        res = evaluate_tray(image, checkpoint, recipe)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        annotate(image, res).save(args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"KitCheck: {error}\n")

    print(res["headline"])
    print(
        f"  Kiểm kê: {res['counts']['washer']} washer · {res['counts']['nut']} nut · "
        f"{res['counts']['bolt']} bolt · {res['counts']['empty']} empty ({res['latency_ms']:.1f} ms)"
    )
    for r in res["readings"]:
        print(
            f"  {r['slot']}  {r['predicted_class']:<6}  "
            f"p_empty={r['empty_score']:.3f}  conf={r['confidence']:.3f}"
        )
    print(f"Ảnh kết quả: {args.output}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
