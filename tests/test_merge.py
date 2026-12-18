"""자동 반영 시나리오: 새 달, 충돌, 진행 중인 달, 처음 보는 글, OCR 제목 보정."""
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from extract.merge import merge
from extract.screens import Screen

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    shutil.copytree(ROOT / "data" / "raw", d)
    return d


def views(rows):
    df = pd.DataFrame(rows, columns=["month", "total", "mutual_neighbor", "neighbor", "other"])
    return Screen(file="views_new.png", kind="views", period=rows[0][0], rows=df.assign(metric="views"))


def traffic(raw):
    return pd.read_csv(raw / "monthly_traffic.csv", dtype={"month": str})


def test_new_month_is_added_and_overlap_is_checked(raw):
    s = views([("2026-12", 40, 0, 1, 39), ("2026-11", 36, 0, 4, 32)])
    rep = merge([s], raw, today=date(2027, 1, 5))
    assert rep.added == ["2026-12 views 40"]
    assert rep.same == 1 and not rep.conflicts
    t = traffic(raw)
    assert t[(t.month == "2026-12") & (t.metric == "views")].total.iloc[0] == 40


def test_conflict_is_not_overwritten(raw):
    s = views([("2026-11", 99, 0, 4, 95)])
    rep = merge([s], raw, today=date(2027, 1, 5))
    assert rep.conflicts and not rep.added
    t = traffic(raw)
    assert t[(t.month == "2026-11") & (t.metric == "views")].total.iloc[0] == 36  # 그대로


def test_unfinished_month_is_skipped(raw):
    s = views([("2026-12", 25, 0, 0, 25), ("2026-11", 36, 0, 4, 32)])
    rep = merge([s], raw, today=date(2026, 12, 19))
    assert not rep.added and rep.skipped


def test_failed_screen_is_never_merged(raw):
    s = views([("2026-12", 40, 0, 1, 39)])
    s.issues.append("검증 실패")
    rep = merge([s], raw, today=date(2027, 1, 5))
    assert not rep.added


def posts_screen(rows, period="2026-12"):
    return Screen(file="top.png", kind="top_posts", period=period,
                  rows=pd.DataFrame(rows, columns=["rank", "title", "views", "written"]))


def test_known_post_title_is_corrected_from_existing_list(raw):
    # OCR이 '파스타애요'를 'PRES'로 읽은 실제 사례
    s = posts_screen([(1, "고구마 에어프라이어 시간 온도 고구마 굽는법", 5, "2024-05-10"),
                      (2, "해 운대구청 맛집 PRES 해운대본점", 2, "2024-06-19")])
    rep = merge([s], raw, today=date(2027, 1, 5))
    out = pd.read_csv(raw / "top_posts_2026-12.csv", dtype={"written": str})
    assert out.title[1] == "해운대구청 맛집 파스타애요 해운대본점"
    assert out.sponsored.tolist() == [0, 1]
    assert rep.added and not rep.todo


def test_unknown_post_waits_for_a_person(raw):
    s = posts_screen([(1, "새로 쓴 글", 3, "2026-12-01")])
    rep = merge([s], raw, today=date(2027, 1, 5))
    assert rep.todo and not (raw / "top_posts_2026-12.csv").exists()
