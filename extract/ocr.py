"""캡처 이미지를 Tesseract OCR로 읽어 단어 단위(좌표 포함)로 돌려준다."""
from __future__ import annotations

import csv
import io
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SCALE = 3  # 작은 글씨를 키워야 숫자 인식이 안정된다


@dataclass
class Word:
    text: str
    conf: float
    x: float  # 원본 이미지 기준 왼쪽 x
    y: float  # 원본 이미지 기준 위쪽 y
    w: float
    h: float
    line: tuple  # (block, paragraph, line)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2


def preprocess(path: Path) -> tuple[Image.Image, int]:
    """회색조로 바꾸고, 초록 강조 칸(흰 글씨)만 반전한 뒤 확대한다."""
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = (0.299 * r + 0.587 * g + 0.114 * b)
    green = (g > 150) & (r < 120) & (b < 150)
    if green.any():
        # 초록 칸의 경계 상자 안쪽만 반전 (옆 칸의 검은 글씨는 그대로 둔다)
        rows = np.where(green.sum(1) > 20)[0]
        if len(rows):
            # 연속된 행 묶음마다 처리
            groups = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
            for grp in groups:
                y0, y1 = grp[0], grp[-1] + 1
                cols = np.where(green[y0:y1].any(0))[0]
                x0, x1 = cols[0], cols[-1] + 1
                box = gray[y0:y1, x0:x1]
                # 흰 글씨는 검게, 초록 배경은 희게: 일반 행과 같은 모양으로 만든다
                gray[y0:y1, x0:x1] = np.where(box > 200, 0, 255)
                # 강조 칸 오른쪽의 검은 화살표(▶) 지우기
                gray[y0:y1, x1:x1 + 20] = np.where(gray[y0:y1, x1:x1 + 20] < 80, 255, gray[y0:y1, x1:x1 + 20])
    im = Image.fromarray(np.clip(gray, 0, 255).astype("uint8"))
    im = im.resize((im.width * SCALE, im.height * SCALE), Image.LANCZOS)
    return im, rgb.shape[1]


_CACHE: dict[Path, tuple[Image.Image, int]] = {}


def _prepared(path: Path) -> tuple[Image.Image, int]:
    if path not in _CACHE:
        _CACHE[path] = preprocess(path)
    return _CACHE[path]


def _read_region(path: Path, ws: list["Word"], args: list[str], pad: float = 4) -> str:
    im, _ = _prepared(path)
    box = [int((min(w.x for w in ws) - pad) * SCALE), int((min(w.y for w in ws) - pad) * SCALE),
           int((max(w.x + w.w for w in ws) + pad) * SCALE), int((max(w.y + w.h for w in ws) + pad) * SCALE)]
    crop = im.crop(box)
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", *args],
                         input=buf.getvalue(), capture_output=True, check=True).stdout.decode("utf-8")
    return out.strip()


def read_digits(path: Path, w: "Word") -> str:
    """한 단어 영역을 숫자 전용 OCR로 다시 읽는다 (숫자·소수점·%만 허용)."""
    return _read_region(path, [w], ["-l", "eng", "-c", "tessedit_char_whitelist=0123456789.%"])


def read_line(path: Path, ws: list["Word"], lang: str) -> str:
    """여러 단어 영역을 한 줄로 다시 읽는다 (예: 영어 이름은 영어 OCR로)."""
    return _read_region(path, ws, ["-l", lang])


def read_words(path: Path, lang: str = "kor+eng") -> tuple[list[Word], int]:
    im, width = _prepared(path)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    out = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", lang, "--psm", "6", "tsv"],
        input=buf.getvalue(), capture_output=True, check=True,
    ).stdout.decode("utf-8")
    words = []
    for row in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (row.get("text") or "").strip()
        if row["level"] != "5" or not text:
            continue
        words.append(Word(
            text=text, conf=float(row["conf"]),
            x=int(row["left"]) / SCALE, y=int(row["top"]) / SCALE,
            w=int(row["width"]) / SCALE, h=int(row["height"]) / SCALE,
            line=(int(row["block_num"]), int(row["par_num"]), int(row["line_num"])),
        ))
    return words, width


def lines(words: list[Word]) -> list[list[Word]]:
    """같은 줄의 단어끼리 묶어 왼쪽부터 정렬한다 (위에서 아래 순서)."""
    groups: dict[tuple, list[Word]] = {}
    for w in words:
        groups.setdefault(w.line, []).append(w)
    out = [sorted(g, key=lambda w: w.x) for g in groups.values()]
    return sorted(out, key=lambda g: min(w.y for w in g))


def join(words: list[Word]) -> str:
    """단어를 이어 붙인다. Tesseract는 한글을 음절마다 끊기도 해서, 간격이 좁으면 띄어 쓰지 않는다."""
    out = ""
    prev = None
    for w in sorted(words, key=lambda w: w.x):
        if prev is not None:
            gap = w.x - (prev.x + prev.w)
            out += " " if gap > 0.3 * max(w.h, prev.h) else ""
        out += w.text
        prev = w
    return out
