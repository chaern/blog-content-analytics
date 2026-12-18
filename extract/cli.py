"""캡처 → CSV 변환 도구.

사용법:
    python -m extract.cli data/screenshots/*.png --out data/extracted

검증을 통과한 캡처만 CSV에 넣고, 나머지는 review.md 에 이유와 함께 남긴다.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .ocr import read_words
from .screens import (Screen, classify, cross_check, parse_inflow, parse_top_posts,
                      parse_traffic, validate)


def extract_one(path: Path) -> Screen:
    ws, width = read_words(path)
    kind, period = classify(ws)
    scr = Screen(file=path.name, kind=kind, period=period)
    if kind in ("views", "visitors"):
        parse_traffic(scr, ws)
    elif kind == "inflow":
        parse_inflow(scr, ws, width, path)
    elif kind == "top_posts":
        parse_top_posts(scr, ws)
    validate(scr)
    return scr


def run(paths: list[Path], out: Path) -> tuple[list[Screen], list[str]]:
    screens = [extract_one(p) for p in sorted(paths)]
    cross = cross_check([s for s in screens if s.ok])

    # 조회수 순위 화면의 조회수 합은 같은 달 전체 조회수를 넘을 수 없다
    views = {(r.month): r.total for s in screens if s.ok and s.kind == "views" for r in s.rows.itertuples()}
    for s in screens:
        if s.ok and s.kind == "top_posts" and s.period in views and s.rows.views.sum() > views[s.period]:
            s.issues.append(f"글별 조회수 합 {s.rows.views.sum()} > {s.period} 전체 조회수 {views[s.period]}")

    out.mkdir(parents=True, exist_ok=True)
    good = [s for s in screens if s.ok]
    traffic = [s.rows for s in good if s.kind in ("views", "visitors")]
    if traffic:
        t = pd.concat(traffic).drop_duplicates(["month", "metric"])
        t.sort_values(["metric", "month"], ascending=[False, True]).to_csv(out / "monthly_traffic.csv", index=False)
    inflow = [s for s in good if s.kind == "inflow"]
    if inflow:
        pd.concat([s.rows for s in inflow])[["month", "channel", "share_pct"]].to_csv(
            out / "inflow_channels.csv", index=False)
        pd.concat([s.keywords for s in inflow])[["month", "rank", "keyword", "share_pct"]].to_csv(
            out / "inflow_keywords.csv", index=False)
    for s in good:
        if s.kind == "top_posts":
            s.rows.to_csv(out / f"top_posts_{s.period}.csv", index=False)

    (out / "review.md").write_text(report(screens, cross), encoding="utf-8")
    return screens, cross


def report(screens: list[Screen], cross: list[str]) -> str:
    names = {"views": "조회수", "visitors": "순방문자수", "inflow": "유입분석", "top_posts": "조회수 순위", None: "알 수 없음"}
    passed = sum(s.ok for s in screens)
    md = ["# 캡처 변환 검수 목록", "",
          f"캡처 {len(screens)}장 중 **{passed}장 자동 통과**, {len(screens) - passed}장은 사람이 확인해야 합니다.", "",
          "| 파일 | 화면 | 기준 월 | 읽은 행 | 결과 |", "| --- | --- | --- | --- | --- |"]
    for s in screens:
        n = 0 if s.rows is None else len(s.rows)
        md.append(f"| {s.file} | {names[s.kind]} | {s.period or '-'} | {n} | {'통과' if s.ok else '확인 필요'} |")
    for s in screens:
        if s.issues or s.text_review:
            md += ["", f"## {s.file}"]
            md += [f"- ❌ {i}" for i in s.issues]
            if s.text_review:
                md.append(f"- 한글 확인 필요 {len(s.text_review)}개 (숫자는 검증 통과 여부와 별개):")
                md += [f"  - {t}" for t in s.text_review]
    if cross:
        md += ["", "## 캡처 사이 불일치"] + [f"- ❌ {c}" for c in cross]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="네이버 블로그 통계 캡처를 CSV로 변환하고 검증합니다.")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/extracted"))
    a = ap.parse_args()
    t0 = time.time()
    screens, cross = run(a.images, a.out)
    for s in screens:
        print(f"{'통과' if s.ok else '확인':4} {s.file:32} {s.kind or '?':9} {s.period or '-':8} "
              f"{0 if s.rows is None else len(s.rows):3}행  " + (s.issues[0] if s.issues else ""))
    for c in cross:
        print("불일치", c)
    print(f"{len(screens)}장, {time.time() - t0:.1f}초 → {a.out}/review.md")


if __name__ == "__main__":
    main()
