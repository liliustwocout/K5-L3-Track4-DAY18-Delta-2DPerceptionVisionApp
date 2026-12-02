"""Check a 2×3 tray photo and save an annotated inspection image."""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dataset import CENTERS, SIZE, slot_name
from model import DEFAULT_MODEL, features, load_model, read_tray, scores


def inspect(image, checkpoint):
    confidence = scores(features(image), checkpoint)
    return [(slot_name(i), float(score), bool(score >= checkpoint["threshold"]))
            for i, score in enumerate(confidence)]


def annotate(image, readings, threshold):
    width, height = (value * 2 for value in SIZE)
    panel = Image.new("RGB", (width + 48, height + 180), "#f3f5f2")
    panel.paste(image.resize((width, height), Image.Resampling.LANCZOS), (24, 96))
    draw = ImageDraw.Draw(panel)
    missing = [name for name, _, empty in readings if empty]
    color = "#a72e21" if missing else "#196342"
    ink = "#142822"
    title = f"Refill {len(missing)} of 6 slots" if missing else "All 6 slots filled"
    note = "Empty slots: " + ", ".join(missing) if missing else "A part was detected in every slot."
    draw.text((24, 14), "KitCheck", font=ImageFont.load_default(size=26), fill=ink)
    draw.text((24, 55), title, font=ImageFont.load_default(size=20), fill=color)
    draw.text((24, height + 108), note, font=ImageFont.load_default(size=19), fill=ink)
    draw.text((24, height + 140), f"Empty-slot score · Threshold {threshold:.2f}",
              font=ImageFont.load_default(size=16), fill="#455b53")
    for (cx, cy), (name, score, empty) in zip(CENTERS, readings):
        x, y = cx * 2 + 24, cy * 2 + 96
        border = "#f95a49" if empty else "#75e2ae"
        draw.rounded_rectangle((x - 100, y - 94, x + 100, y + 94), 21, outline=border, width=4)
        draw.rounded_rectangle((x - 96, y - 89, x + 2, y - 63), 7, fill=ink)
        draw.text((x - 90, y - 86), f"{name} · {score:.2f}",
                  font=ImageFont.load_default(size=15), fill=border)
    return panel


def main():
    parser = argparse.ArgumentParser(description="KitCheck · kiểm tra ảnh khay 6 ô theo mẫu 2×3.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=Path("runs/kitcheck.png"))
    args = parser.parse_args()
    if args.image.resolve() == args.output.resolve():
        parser.error("Đường dẫn đầu ra cần khác ảnh đầu vào.")
    try:
        image = read_tray(args.image)
        checkpoint = load_model(args.model)
        readings = inspect(image, checkpoint)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        annotate(image, readings, checkpoint["threshold"]).save(args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"KitCheck: {error}\n")
    missing = [name for name, _, empty in readings if empty]
    if missing:
        print(f"BỔ SUNG {len(missing)} Ô: {', '.join(missing)}")
    else:
        print("ĐỦ 6 Ô · CÓ THỂ BÀN GIAO")
    for name, score, empty in readings:
        print(f"  {name}  {score:.3f}  {'trống' if empty else 'có linh kiện'}")
    print(f"Ảnh kết quả: {args.output}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
