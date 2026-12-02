"""Create label review sheets without using model predictions."""

from itertools import groupby

from PIL import Image, ImageDraw, ImageFont

from dataset import ROOT, rows


def main():
    destination = ROOT / "docs" / "label-review"
    destination.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=14)
    for source, session in groupby(rows(ROOT / "dataset", "test"), key=lambda row: row[1]):
        board = Image.new("RGB", (1048, 667), "#eef3ed")
        draw = ImageDraw.Draw(board)
        draw.text((12, 9), f"{source} | Labels in row order A1 A2 A3 / B1 B2 B3", font=font, fill="#12342a")
        for i, (path, _, labels) in enumerate(session):
            x, y = 12 + (i % 4) * 260, 36 + (i // 4) * 310
            with Image.open(path) as image:
                board.paste(image.resize((244, 163), Image.Resampling.LANCZOS), (x, y))
            draw.text((x, y + 170), f"{path.stem}\nA: {' / '.join(labels[:3])}\nB: {' / '.join(labels[3:])}",
                      font=font, fill="#12342a", spacing=3)
            draw.text((x, y + 232), f"{labels.count('empty')} empty", font=font, fill="#12342a")
        board.save(destination / f"{source}.png")


if __name__ == "__main__":
    main()
