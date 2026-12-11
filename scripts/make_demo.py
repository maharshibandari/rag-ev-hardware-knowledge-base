"""Render the CLI's real output as a terminal-style PNG for the README.

The text in the image is captured from actual runs of `python -m evkb`; this
script only draws it. No output is hand-written.

Usage: python scripts/make_demo.py [output.png]
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BG = (22, 24, 29)
BAR = (38, 41, 48)
FG = (222, 226, 232)
DIM = (140, 148, 160)
PROMPT = (126, 214, 142)
ACCENT = (120, 180, 250)
WARN = (240, 180, 120)

COMMANDS = [
    ("$ python -m evkb ask \"What is the maximum power of first-generation CHAdeMO connectors?\"", None),
    ("", "What is the maximum power of first-generation CHAdeMO connectors?"),
    ("", "How much does it cost to install a home charger in Bengaluru?"),
]


def capture(args: list[str]) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    result = subprocess.run(
        [sys.executable, "-m", "evkb", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parents[1],
    )
    return (result.stdout or result.stderr).strip()


def wrap(text: str, width: int) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        if len(line) <= width:
            out.append(line)
            continue
        words = line.split(" ")
        current = ""
        for word in words:
            if len(current) + len(word) + 1 > width:
                out.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            out.append(current)
    return out


def main() -> int:
    out_path = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/demo.png")
    answered = capture(["ask", "What is the maximum power of first-generation CHAdeMO connectors?"])
    refused = capture(["ask", "How much does it cost to install a home charger in Bengaluru?"])

    width_chars = 96
    font = ImageFont.truetype(FONT_PATH, 15)
    bold = ImageFont.truetype(FONT_BOLD, 15)
    line_h = 22
    pad = 26
    bar_h = 34

    lines: list[tuple[str, tuple[int, int, int], ImageFont.FreeTypeFont]] = []
    lines.append(("$ python -m evkb ask \"What is the maximum power of first-generation CHAdeMO\"", PROMPT, bold))
    lines.append(("                                          \"connectors?\"", PROMPT, bold))
    for line in wrap(answered, width_chars):
        color = FG
        if line.startswith("Sources"):
            color = ACCENT
        elif line.startswith("  ["):
            color = DIM
        elif line.startswith("confidence="):
            color = DIM
        lines.append((line, color, font))
    lines.append(("", FG, font))
    lines.append(("$ python -m evkb ask \"How much does it cost to install a home charger in Bengaluru?\"", PROMPT, bold))
    for line in wrap(refused, width_chars):
        color = WARN if line.startswith("Refused") else FG
        if line.startswith("confidence=") or line.startswith("Q:") or line.startswith("notes:"):
            color = DIM
        lines.append((line, color, font))

    height = bar_h + pad * 2 + line_h * len(lines)
    img = Image.new("RGB", (int(width_chars * 9.2) + pad * 2, height), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, bar_h], fill=BAR)
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([16 + i * 20, 11, 28 + i * 20, 23], fill=color)
    draw.text((100, 9), "evkb - retrieval with citations, no API key", font=font, fill=DIM)

    y = bar_h + pad
    for text, color, use_font in lines:
        draw.text((pad, y), text, font=use_font, fill=color)
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"wrote {out_path} ({img.width}x{img.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
