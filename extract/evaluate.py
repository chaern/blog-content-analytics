"""변환 도구 평가: 사람이 검수한 정답(data/raw)과 도구 결과를 비교한다.

측정하는 것
1. 값 정확도: 숫자 칸과 글자 칸이 정답과 얼마나 맞는가 (검증 실패한 캡처도 포함해 OCR 자체 성능을 본다)
2. 오류 검출: 틀린 값이 하나라도 있는 캡처를 검증 규칙이 '확인 필요'로 걸렀는가
3. 자동 통과한 캡처에 틀린 값이 섞였는가 (가장 위험한 경우)

사용법: python -m extract.evaluate data/screenshots/*.png
"""
from __future__ import annotations

import difflib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from .cli import extract_one
from .screens import cross_check

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _sim(a: str, b: str) -> float:
    a, b = str(a).replace(" ", ""), str(b).replace(" ", "")
    return difflib.SequenceMatcher(None, a, b).ratio()


def compare(scr, truth) -> dict:
    """캡처 하나의 결과를 정답과 비교한다."""
    num_total = num_ok = txt_total = txt_exact = 0
    txt_sim = []
    wrong = []
    if scr.kind in ("views", "visitors"):
        t = truth["traffic"].query("metric == @scr.kind").set_index("month")
        got = scr.rows.set_index("month") if scr.rows is not None and not scr.rows.empty else pd.DataFrame()
        months = pd.period_range(end=scr.period, periods=13, freq="M").astype(str)
        for m in months:
            for c in ["total", "mutual_neighbor", "neighbor", "other"]:
                num_total += 1
                g = got.loc[m, c] if m in got.index else None
                if g is not None and int(g) == int(t.loc[m, c]):
                    num_ok += 1
                else:
                    wrong.append(f"{m} {c}: {g} (정답 {t.loc[m, c]})")
    elif scr.kind == "inflow":
        tc = truth["channels"].query("month == @scr.period")
        got = scr.rows if scr.rows is not None else pd.DataFrame(columns=["channel", "share_pct"])
        for x in tc.itertuples():
            num_total += 1
            txt_total += 1
            hit = got[got.channel == x.channel]
            if len(hit) and abs(hit.share_pct.iloc[0] - x.share_pct) < 0.005:
                num_ok += 1
            else:
                wrong.append(f"{x.channel} {x.share_pct}%: {hit.share_pct.tolist() or '없음'}")
            if len(hit):
                txt_exact += 1  # 이름을 정답 목록의 이름으로 맞췄다
        tk = truth["keywords"].query("month == @scr.period").set_index("rank")
        gk = scr.keywords.set_index("rank") if scr.keywords is not None and not scr.keywords.empty else pd.DataFrame()
        for r, x in tk.iterrows():
            num_total += 1
            txt_total += 1
            g = gk.loc[r] if r in gk.index else None
            if g is not None and abs(g.share_pct - x.share_pct) < 0.005:
                num_ok += 1
            else:
                wrong.append(f"검색어 {r}위 {x.share_pct}%: {None if g is None else g.share_pct}")
            s = _sim(g.keyword, x.keyword) if g is not None else 0
            txt_sim.append(s)
            txt_exact += s == 1
    elif scr.kind == "top_posts":
        tp = truth["posts"]
        got = scr.rows if scr.rows is not None else pd.DataFrame(columns=["rank", "title", "views", "written"])
        for i, x in enumerate(tp.itertuples()):
            g = got.iloc[i] if i < len(got) else None
            for c in ["rank", "views", "written"]:
                num_total += 1
                if g is not None and str(g[c]) == str(getattr(x, c)):
                    num_ok += 1
                else:
                    wrong.append(f"{i + 1}행 {c}: {None if g is None else g[c]} (정답 {getattr(x, c)})")
            txt_total += 1
            s = _sim(g.title, x.title) if g is not None else 0
            txt_sim.append(s)
            txt_exact += s == 1
    return dict(file=scr.file, kind=scr.kind, period=scr.period, passed=scr.ok,
                numbers=num_total, numbers_ok=num_ok, texts=txt_total, texts_exact=txt_exact,
                text_similarity=round(sum(txt_sim) / len(txt_sim), 3) if txt_sim else None,
                wrong=wrong, issues=scr.issues)


def main(paths: list[Path]) -> dict:
    truth = {
        "traffic": pd.read_csv(RAW / "monthly_traffic.csv", dtype={"month": str}),
        "channels": pd.read_csv(RAW / "inflow_channels.csv", dtype={"month": str}),
        "keywords": pd.read_csv(RAW / "inflow_keywords.csv", dtype={"month": str}),
        "posts": pd.read_csv(RAW / "top_posts_2026-11.csv", dtype={"written": str}),
    }
    t0 = time.time()
    screens = [extract_one(p) for p in sorted(paths)]
    elapsed = time.time() - t0
    cross = cross_check([s for s in screens if s.ok])
    res = [compare(s, truth) for s in screens]
    df = pd.DataFrame(res)
    df["has_error"] = df.numbers_ok < df.numbers
    summary = {
        "screenshots": len(df),
        "seconds": round(elapsed, 1),
        "numbers": int(df.numbers.sum()),
        "numbers_ok": int(df.numbers_ok.sum()),
        "screens_with_number_error": int(df.has_error.sum()),
        "caught": int((df.has_error & ~df.passed).sum()),
        "passed_with_error": int((df.has_error & df.passed).sum()),  # 0이어야 안전
        "false_alarm": int((~df.has_error & ~df.passed).sum()),
        "auto_passed": int(df.passed.sum()),
        "keyword_text_exact": f"{int(df.query('kind==\"inflow\"').texts_exact.sum())}",
        "cross_check_issues": cross,
    }
    return {"summary": summary, "screens": res}


if __name__ == "__main__":
    out = main([Path(p) for p in sys.argv[1:]])
    dest = Path(__file__).resolve().parents[1] / "docs" / "extract_eval.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for r in out["screens"]:
        print(f"{'통과' if r['passed'] else '확인'} {r['file']:30} 숫자 {r['numbers_ok']}/{r['numbers']}"
              + (f"  글자 유사도 {r['text_similarity']}" if r["text_similarity"] is not None else ""))
        for w in r["wrong"][:8]:
            print("     틀림:", w)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
