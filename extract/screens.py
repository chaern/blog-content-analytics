"""네이버 블로그 통계 캡처 4종을 구조화된 표로 바꾸고 검증한다.

화면 종류: 조회수(월간 표), 순방문자수(월간 표), 유입분석, 조회수 순위
OCR은 숫자보다 한글을 자주 틀리고, 숫자도 소수점이나 자릿수를 놓친다.
그래서 값을 그대로 믿지 않고 화면마다 '맞으면 반드시 성립해야 하는 규칙'으로 확인한다.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import pandas as pd

from .ocr import Word, join, lines, read_digits, read_line

# 네이버 블로그 통계에 나오는 유입경로 이름. OCR 결과를 이 목록 중 가장 가까운 이름으로 맞춘다.
CHANNELS = [
    f"{site}_{dev}"
    for site in ["네이버 통합검색", "네이버 블로그검색", "네이버 이미지검색", "네이버 블로그",
                 "네이버 플레이스", "네이버 뉴스검색", "네이버 카페", "네이버 지도",
                 "Daum 검색", "Daum"]
    for dev in ["모바일", "PC"]
] + ["네이버 메인_모바일_홈판", "네이버 메인_PC", "Google", "Bing", "Zum", "Nate"]

NAME_PASS = 0.95  # 유입경로 이름 자동 통과 기준 (평가에서 0.90 구간에 오배정이 있었음)
PCT = re.compile(r"(\d{1,3})[.,]?(\d{2})%")
MONTH = re.compile(r"(20\d{2})\s*[.,]\s*(\d{1,2})\s*[.,]?")
DATE = re.compile(r"(20\d{2})\.(\d{2})\.(\d{2})")


@dataclass
class Screen:
    file: str
    kind: str | None = None          # views / visitors / inflow / top_posts
    period: str | None = None        # 화면 위쪽에 선택된 달 (YYYY-MM)
    rows: pd.DataFrame | None = None
    keywords: pd.DataFrame | None = None  # 유입분석의 오른쪽 표
    issues: list[str] = field(default_factory=list)   # 검증 실패 → 사람이 확인해야 함
    notes: list[str] = field(default_factory=list)    # 자동 보정 등 참고
    text_review: list[str] = field(default_factory=list)  # 한글 텍스트 확인이 필요한 값

    @property
    def ok(self) -> bool:
        return self.kind is not None and not self.issues


def _norm(s: str) -> str:
    return re.sub(r"[\s_.\-]", "", s).lower()


def _int(tok: str) -> int | None:
    t = tok.replace(",", "")
    return int(t) if t.isdigit() else None


# ---------------------------------------------------------------- 화면 판별
def classify(ws: list[Word]) -> tuple[str | None, str | None]:
    """화면 종류와 기준 월. 제목 글자는 OCR이 자주 놓치므로 표 구조를 먼저 본다."""
    head = "".join(w.text for w in sorted((w for w in ws if w.y < 45), key=lambda w: w.x))  # 맨 위 제목 줄
    body = [join(ln) for ln in lines(ws)]
    n_date = sum(bool(DATE.search(t)) for t in body)
    n_pct = sum(t.count("%") for t in body)
    n_month = sum("월간" in t and bool(MONTH.match(t)) for t in body)
    kind = None
    if n_date >= 3:
        kind = "top_posts"
    elif n_pct >= 10:
        kind = "inflow"
    elif n_month >= 3:
        # 순방문자수는 제목이나 큰 숫자의 단위('명')로 구분한다
        top = "".join(w.text for w in ws if w.y < 130)
        kind = "visitors" if ("방문" in top or "순방" in top or "명" in top) else "views"
    m = MONTH.search(head)
    period = f"{m.group(1)}-{int(m.group(2)):02d}" if m else None
    return kind, period


# ---------------------------------------------------------------- 파서
def parse_traffic(scr: Screen, ws: list[Word]) -> None:
    rows = []
    for ln in lines(ws):
        text = join(ln)
        if "월간" not in text:
            continue
        m = MONTH.match(text)
        if not m:
            continue
        rest = text[m.end():].replace("월간", " ")
        nums = [_int(t) for t in rest.split()]
        nums = [n for n in nums if n is not None]
        month = f"{m.group(1)}-{int(m.group(2)):02d}"
        if not nums:
            continue  # 표 위쪽의 '2025.10. 월간' 제목 줄
        if len(nums) != 4:
            scr.issues.append(f"{month}: 숫자 4개(전체·피이웃·서로이웃·기타)를 찾지 못함 → '{text}'")
            continue
        rows.append(dict(month=month, metric=scr.kind, total=nums[0],
                         mutual_neighbor=nums[1], neighbor=nums[2], other=nums[3]))
    scr.rows = pd.DataFrame(rows)


def _pct(tok: str) -> tuple[float | None, bool]:
    """'48.90%' → 48.90. 소수점을 놓친 '171%' 는 둘째 자리까지 표시하는 규칙으로 1.71 로 보정."""
    m = PCT.search(tok)
    if not m:
        return None, False
    repaired = not re.search(r"\d[.,]\d{2}%", tok)
    return float(f"{m.group(1)}.{m.group(2)}"), repaired


def _device(readings: list[str]) -> str | None:
    t = " ".join(readings)
    if "모바" in t or "바일" in t:
        return "모바일"
    if re.search(r"pc|PC|Pc|[『\[][0ㅁ6]?<", t):
        return "PC"
    return None


def channel_scores(readings: list[str]) -> dict[str, float]:
    """후보 이름마다 점수: 여러 판독 결과 중 가장 비슷한 것 + 기기(모바일/PC) 단서 일치 가산점."""
    dev = _device(readings)
    out = {}
    for c in CHANNELS:
        sim = max(difflib.SequenceMatcher(None, _norm(r), _norm(c)).ratio() for r in readings)
        if dev and c not in ("Google", "Bing", "Zum", "Nate"):
            sim += 0.1 if c.endswith(dev) else -0.1
        out[c] = sim
    return out


def match_channel(raw: str) -> tuple[str, float]:
    sc = channel_scores([raw])
    best = max(sc, key=sc.get)
    return best, sc[best]


def assign_channels(readings: list[list[str]]) -> list[tuple[str, float]]:
    """한 화면 안에서 같은 경로는 한 번만 나온다는 조건으로 이름을 한꺼번에 배정한다."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    sc = [channel_scores(r) for r in readings]
    m = np.array([[x[c] for c in CHANNELS] for x in sc])
    rows, cols = linear_sum_assignment(-m)
    out = [None] * len(readings)
    for r, c in zip(rows, cols):
        out[r] = (CHANNELS[c], float(m[r, c]))
    return out


def choose_shares(cands: list[list[float]]) -> list[float] | None:
    """비율마다 판독 후보가 1~2개일 때, 합이 100%이고 하나의 유입 건수로 설명되는 조합이
    정확히 하나면 그 조합을 고른다. 없거나 여러 개면 None (사람이 확인)."""
    import itertools
    ok = []
    for combo in itertools.product(*[sorted(set(c)) for c in cands]):
        if abs(sum(combo) - 100) <= 0.1 and infer_denominator(list(combo)) is not None:
            ok.append(list(combo))
            if len(ok) > 1:
                return None
    return ok[0] if ok else None


def parse_inflow(scr: Screen, ws: list[Word], width: int, path=None) -> None:
    split = width * 0.485  # 왼쪽 '유입경로' 표와 오른쪽 '상세 유입경로' 표의 경계
    left, right = [], []
    for ln in lines(ws):
        for side, bucket in (("L", left), ("R", right)):
            part = [w for w in ln if (w.cx < split) == (side == "L")]
            pct_words = [w for w in part if "%" in w.text]
            if not pct_words:
                continue
            pw = pct_words[-1]
            share, repaired = _pct(pw.text)
            cands = [share] if share is not None else []
            if path is not None:
                # 비율은 숫자 전용 OCR로 한 번 더 읽어 후보로 둔다
                share2, _ = _pct(read_digits(path, pw))
                if share2 is not None:
                    cands.append(share2)
                    if share is None:
                        share = share2
            if share is None:
                continue
            label_words = [w for w in part if w.x < pct_words[-1].x and "%" not in w.text]
            label = join(label_words).strip(" >)|(")
            conf = min([w.conf for w in label_words], default=0)
            bucket.append(dict(label=label, share_pct=share, repaired=repaired, conf=conf,
                               words=label_words, cands=cands))

    # 비율: 두 판독이 다르면 검증 규칙을 모두 만족하는 조합을 찾는다
    if any(len(set(r["cands"])) > 1 for r in left):
        picked = choose_shares([r["cands"] for r in left])
        if picked is not None:
            for r, v in zip(left, picked):
                if v != r["share_pct"]:
                    scr.notes.append(f"비율 {r['share_pct']}% → {v}% (판독 후보 중 합계·건수 규칙을 만족하는 값)")
                r["share_pct"] = v

    # 이름: 한국어 판독 + (필요하면) 영어 판독을 모두 후보로 두고, 화면 안에서 겹치지 않게 배정
    readings = []
    for r in left:
        rd = [r["label"]]
        if path is not None and r["words"] and match_channel(r["label"])[1] < 0.8:
            rd.append(read_line(path, r["words"], "eng"))
        readings.append(rd)
    assigned = assign_channels(readings) if readings else []
    ch = []
    for r, rd, (name, score) in zip(left, readings, assigned):
        ch.append(dict(month=scr.period, channel=name, share_pct=r["share_pct"],
                       ocr_text=" / ".join(rd), match_score=round(score, 2)))
        if r["repaired"]:
            scr.notes.append(f"유입경로 '{name}' 비율 소수점 보정 → {r['share_pct']}%")
        # 이름이 틀리면 숫자 규칙으로는 잡히지 않으므로 기준을 높게 둔다
        if score < NAME_PASS:
            scr.issues.append(f"유입경로 이름 확인 필요: '{' / '.join(rd)}' → '{name}'로 추정 ({score:.2f})")
    scr.rows = pd.DataFrame(ch)

    kw = []
    for i, r in enumerate(right, start=1):
        kw.append(dict(month=scr.period, rank=i, keyword=r["label"], share_pct=r["share_pct"],
                       ocr_conf=round(r["conf"], 1)))
        if r["repaired"]:
            scr.notes.append(f"검색어 {i}위 비율 소수점 보정 → {r['share_pct']}%")
        if r["conf"] < 85:
            scr.text_review.append(f"{i}위 '{r['label']}' (OCR 신뢰도 {r['conf']:.0f})")
    scr.keywords = pd.DataFrame(kw)


def parse_top_posts(scr: Screen, ws: list[Word]) -> None:
    rows = []
    for ln in lines(ws):
        text = join(ln)
        d = DATE.search(text)
        if not d:
            continue
        toks = text[:d.start()].split()
        if len(toks) < 4:
            scr.issues.append(f"행 구조를 읽지 못함 → '{text}'")
            continue
        rank, views = _int(toks[0]), _int(toks[-2])
        title = " ".join(toks[1:-2])
        if rank is None or views is None:
            scr.issues.append(f"순위·조회수를 숫자로 읽지 못함 → '{text}'")
            continue
        conf = min(w.conf for w in ln)
        rows.append(dict(rank=rank, title=title, views=views,
                         written=f"{d.group(1)}-{d.group(2)}-{d.group(3)}"))
        if conf < 85:
            scr.text_review.append(f"{rank}위 제목 '{title}'")
    scr.rows = pd.DataFrame(rows)


# ---------------------------------------------------------------- 검증
def infer_denominator(shares: list[float]) -> int | None:
    """모든 비율을 소수 둘째 자리까지 재현하는 가장 작은 분모(유입 건수). 없으면 None."""
    lo = min(shares)
    for n in range(max(1, int(100 / lo * 0.5)), int(100 / lo * 4) + 2):
        if all(abs(round(round(s * n / 100) / n * 100, 2) - s) < 0.005 for s in shares):
            return n
    return None


def validate(scr: Screen) -> None:
    if scr.kind is None:
        scr.issues.append("화면 종류(조회수·순방문자수·유입분석·조회수 순위)를 알 수 없음")
        return
    if scr.period is None and scr.kind in ("views", "visitors") and scr.rows is not None and not scr.rows.empty:
        scr.period = scr.rows.month.iloc[0]
        scr.notes.append("기준 월을 표 첫 행에서 가져옴")
    if scr.period is None:
        scr.issues.append("화면 위쪽의 기준 월을 읽지 못함")
    r = scr.rows
    if r is None or r.empty:
        scr.issues.append("표에서 읽은 행이 없음")
        return

    if scr.kind in ("views", "visitors"):
        months = list(r.month)
        exp = pd.period_range(end=months[0], periods=len(months), freq="M").astype(str)[::-1]
        if months != list(exp):
            scr.issues.append(f"월이 한 달씩 이어지지 않음: {months}")
        if scr.period and months[0] != scr.period:
            scr.issues.append(f"표 첫 행({months[0]})이 화면 기준 월({scr.period})과 다름")
        seg = r[["mutual_neighbor", "neighbor", "other"]]
        if scr.kind == "views":
            bad = r[seg.sum(axis=1) != r.total]
            for _, b in bad.iterrows():
                scr.issues.append(f"{b.month}: 전체 {b.total} ≠ 피이웃+서로이웃+기타 {b.mutual_neighbor + b.neighbor + b.other}")
        else:  # 순방문자수는 구분끼리 더해지지 않지만, 구분값이 전체보다 클 수는 없다
            bad = r[(seg.gt(r.total, axis=0)).any(axis=1) | (seg.sum(axis=1) < r.total)]
            for _, b in bad.iterrows():
                scr.issues.append(f"{b.month}: 순방문자 구분값이 전체와 맞지 않음")

    elif scr.kind == "inflow":
        total = r.share_pct.sum()
        if abs(total - 100) > 0.1:
            scr.issues.append(f"유입경로 비율 합계 {total:.2f}% (100%여야 함) → 잘못 읽은 비율이 있음")
        dup = r.channel[r.channel.duplicated()].tolist()
        if dup:
            scr.issues.append(f"같은 유입경로가 두 번 나옴: {dup}")
        n = infer_denominator(list(r.share_pct))
        if n is None:
            scr.issues.append("모든 유입경로 비율을 설명하는 유입 건수가 없음 → 잘못 읽은 비율이 있음")
        else:
            scr.notes.append(f"역산한 유입 건수 {n}건")
            k = scr.keywords
            if k is not None and not k.empty:
                bad = [f"{x.rank}위 {x.share_pct}%" for x in k.itertuples()
                       if abs(round(round(x.share_pct * n / 100) / n * 100, 2) - x.share_pct) >= 0.005]
                if bad:
                    scr.issues.append(f"유입 건수 {n}건으로 만들 수 없는 검색어 비율: {', '.join(bad)}")
        k = scr.keywords
        if k is not None and not k.empty:
            if not k.share_pct.is_monotonic_decreasing:
                scr.issues.append("검색어 비율이 내림차순이 아님 → 잘못 읽은 비율이 있음")
            if len(k) != 20:
                scr.issues.append(f"검색어가 {len(k)}개 (화면에는 20개) → 빠지거나 잘못 나뉜 행이 있음")

    elif scr.kind == "top_posts":
        # 공동 순위 규칙: 순위 = 1 + (조회수가 더 많은 글 수)
        prev_views = None
        for i, x in enumerate(r.itertuples()):
            above = int((r.views > x.views).sum())
            if x.rank != above + 1:
                scr.issues.append(f"'{x.title[:20]}' 순위 {x.rank}위가 조회수 순서와 맞지 않음 "
                                  f"(위에 {x.rank - 1 - above}개 행이 빠졌을 수 있음)")
                break
            if prev_views is not None and x.views > prev_views:
                scr.issues.append("조회수가 내림차순이 아님")
                break
            prev_views = x.views


def cross_check(screens: list[Screen]) -> list[str]:
    """여러 캡처 사이의 일관성: 같은 달·같은 지표는 값이 같아야 하고, 조회수 ≥ 순방문자수."""
    issues = []
    frames = [s.rows.assign(file=s.file) for s in screens
              if s.kind in ("views", "visitors") and s.rows is not None and not s.rows.empty]
    if not frames:
        return issues
    t = pd.concat(frames)
    for (m, metric), g in t.groupby(["month", "metric"]):
        if g[["total", "mutual_neighbor", "neighbor", "other"]].drop_duplicates().shape[0] > 1:
            issues.append(f"{m} {metric}: 캡처마다 값이 다름 ({', '.join(g.file)})")
    w = t.drop_duplicates(["month", "metric"]).pivot(index="month", columns="metric", values="total")
    if {"views", "visitors"} <= set(w.columns):
        bad = w[w.views < w.visitors].index.tolist()
        if bad:
            issues.append(f"조회수가 순방문자수보다 작은 달: {bad}")
    return issues
