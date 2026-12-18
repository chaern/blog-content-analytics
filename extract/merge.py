"""검증을 통과한 캡처 결과를 원본 데이터(data/raw)에 합친다.

원칙
- 이미 있는 값과 다르면 덮어쓰지 않는다. 충돌로 보고하고 사람이 고른다.
- 아직 끝나지 않은 달(실행한 날이 속한 달 이후)은 숫자가 계속 바뀌므로 넣지 않는다.
- 조회수 순위의 글 제목은 OCR이 자주 틀리므로, 이미 아는 글이면 기존 제목과 체험단 여부를 쓴다.
  처음 보는 글은 체험단 여부를 사람이 정해야 하므로 확인 목록에 올린다.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from .screens import Screen

TRAFFIC_COLS = ["total", "mutual_neighbor", "neighbor", "other"]
TITLE_MATCH = 0.75  # 이 이상 비슷하면 같은 글로 본다


@dataclass
class MergeReport:
    added: list[str] = field(default_factory=list)      # 새로 들어간 값
    same: int = 0                                        # 기존 값과 같아서 그대로 둔 행
    conflicts: list[str] = field(default_factory=list)   # 기존 값과 달라서 넣지 않은 것
    skipped: list[str] = field(default_factory=list)     # 규칙상 넣지 않은 것 (진행 중인 달 등)
    todo: list[str] = field(default_factory=list)        # 사람이 채워야 하는 것

    @property
    def changed(self) -> bool:
        return bool(self.added)


def _current_month(today: date) -> str:
    return f"{today.year}-{today.month:02d}"


def merge_traffic(scr: Screen, raw: Path, rep: MergeReport, today: date) -> None:
    path = raw / "monthly_traffic.csv"
    df = pd.read_csv(path, dtype={"month": str})
    cur = _current_month(today)
    new_rows = []
    for r in scr.rows.itertuples():
        if r.month >= cur:
            rep.skipped.append(f"{r.month} {scr.kind}: 아직 끝나지 않은 달이라 넣지 않음 ({scr.file})")
            continue
        hit = df[(df.month == r.month) & (df.metric == scr.kind)]
        got = [int(getattr(r, c)) for c in TRAFFIC_COLS]
        if len(hit):
            old = [int(hit.iloc[0][c]) for c in TRAFFIC_COLS]
            if old == got:
                rep.same += 1
            else:
                rep.conflicts.append(f"{r.month} {scr.kind}: 기존 {old} ≠ 캡처 {got} ({scr.file})")
            continue
        new_rows.append(dict(month=r.month, metric=scr.kind, **dict(zip(TRAFFIC_COLS, got)),
                             source=f"자동 변환: {scr.file}"))
        rep.added.append(f"{r.month} {scr.kind} {got[0]}")
    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df["_m"] = df.metric.map({"views": 0, "visitors": 1})
        df = df.sort_values(["_m", "month"]).drop(columns="_m")
        df.to_csv(path, index=False)


def merge_inflow(scr: Screen, raw: Path, rep: MergeReport, today: date) -> None:
    if scr.period >= _current_month(today):
        rep.skipped.append(f"{scr.period} 유입분석: 아직 끝나지 않은 달이라 넣지 않음 ({scr.file})")
        return
    for name, frame, cols in (("inflow_channels.csv", scr.rows, ["month", "channel", "share_pct"]),
                              ("inflow_keywords.csv", scr.keywords, ["month", "rank", "keyword", "share_pct"])):
        path = raw / name
        df = pd.read_csv(path, dtype={"month": str})
        mine = frame[cols].reset_index(drop=True)
        old = df[df.month == scr.period].reset_index(drop=True)
        if len(old):
            key = "channel" if "channel" in cols else "rank"
            a = old.set_index(key).share_pct.sort_index()
            b = mine.set_index(key).share_pct.sort_index()
            if a.index.equals(b.index) and (a - b).abs().max() < 0.005:
                rep.same += 1
            else:
                rep.conflicts.append(f"{scr.period} {name}: 기존 값과 다름 ({scr.file})")
            continue
        df = pd.concat([df, mine], ignore_index=True).sort_values(cols[:2])
        df.to_csv(path, index=False)
        rep.added.append(f"{scr.period} {name} {len(mine)}행")


def known_posts(raw: Path) -> pd.DataFrame:
    files = sorted(raw.glob("top_posts_*.csv"))
    if not files:
        return pd.DataFrame(columns=["title", "written", "sponsored"])
    allp = pd.concat([pd.read_csv(f, dtype={"written": str}) for f in files])
    return allp.drop_duplicates("title")[["title", "written", "sponsored"]]


def merge_top_posts(scr: Screen, raw: Path, rep: MergeReport, today: date) -> None:
    if scr.period >= _current_month(today):
        rep.skipped.append(f"{scr.period} 조회수 순위: 아직 끝나지 않은 달이라 넣지 않음 ({scr.file})")
        return
    path = raw / f"top_posts_{scr.period}.csv"
    if path.exists():
        old = pd.read_csv(path, dtype={"written": str})
        new = scr.rows
        if old[["rank", "views", "written"]].astype(str).values.tolist() == \
                new[["rank", "views", "written"]].astype(str).values.tolist():
            rep.same += 1
        else:
            rep.conflicts.append(f"{path.name}: 기존 파일과 다름 ({scr.file})")
        return
    known = known_posts(raw)
    rows = []
    for r in scr.rows.itertuples():
        # 같은 작성일의 글 중 제목이 가장 비슷한 글을 찾는다 (작성일은 숫자라 OCR이 정확하다)
        cand = known[known.written == r.written]
        best, score = None, 0.0
        for k in cand.itertuples():
            s = difflib.SequenceMatcher(None, r.title.replace(" ", ""), k.title.replace(" ", "")).ratio()
            if s > score:
                best, score = k, s
        # 그날 쓴 글이 하나뿐이면 제목이 덜 비슷해도 같은 글로 본다
        threshold = TITLE_MATCH if len(cand) > 1 else 0.5
        if best is not None and score >= threshold:
            rows.append(dict(rank=r.rank, title=best.title, views=r.views, written=r.written,
                             sponsored=int(best.sponsored)))
        else:
            rows.append(dict(rank=r.rank, title=r.title, views=r.views, written=r.written, sponsored=None))
            rep.todo.append(f"{scr.period} 순위 {r.rank}위 '{r.title}' ({r.written}): 처음 보는 글 → "
                            f"제목 확인, 체험단 여부(sponsored 0/1) 입력")
    new = pd.DataFrame(rows)
    if new.sponsored.isna().any():
        # 체험단 여부를 모르는 글이 있으면 파일을 만들지 않는다 (분석이 0/1을 가정)
        rep.skipped.append(f"{path.name}: 체험단 여부를 모르는 글이 있어 보류")
        return
    new.to_csv(path, index=False)
    rep.added.append(f"{path.name} {len(new)}행")


def merge(screens: list[Screen], raw: Path, today: date | None = None) -> MergeReport:
    today = today or date.today()
    rep = MergeReport()
    for s in screens:
        if not s.ok:
            continue
        if s.kind in ("views", "visitors"):
            merge_traffic(s, raw, rep, today)
        elif s.kind == "inflow":
            if s.text_review:
                rep.skipped.append(f"{s.period} 유입분석: 숫자는 통과했지만 검색어 글자 확인이 끝나지 않아 보류 ({s.file})")
                continue
            merge_inflow(s, raw, rep, today)
        elif s.kind == "top_posts":
            merge_top_posts(s, raw, rep, today)
    return rep
