"""캡처 변환 도구의 검증 규칙 테스트. OCR 없이 규칙만 확인한다."""
import shutil
from pathlib import Path

import pandas as pd
import pytest

from extract.screens import (Screen, _pct, assign_channels, choose_shares, cross_check,
                             infer_denominator, match_channel, validate)

ROOT = Path(__file__).resolve().parents[1]


def traffic(kind, rows):
    return Screen(file="t.png", kind=kind, period=rows[0][0], rows=pd.DataFrame(
        rows, columns=["month", "total", "mutual_neighbor", "neighbor", "other"]).assign(metric=kind))


def test_traffic_ok():
    s = traffic("views", [("2025-10", 105, 0, 1, 104), ("2025-09", 54, 0, 0, 54)])
    validate(s)
    assert s.ok


def test_traffic_sum_mismatch_is_caught():
    s = traffic("views", [("2025-10", 105, 0, 1, 194), ("2025-09", 54, 0, 0, 54)])
    validate(s)
    assert not s.ok and "≠" in s.issues[0]


def test_traffic_missing_month_is_caught():
    s = traffic("views", [("2025-10", 105, 0, 1, 104), ("2025-08", 85, 0, 0, 85)])
    validate(s)
    assert any("이어지지" in i for i in s.issues)


def test_cross_check_finds_disagreeing_captures():
    a = traffic("views", [("2025-10", 105, 0, 1, 104)])
    b = traffic("views", [("2025-10", 106, 0, 1, 105)])
    assert cross_check([a, b])


def test_pct_repairs_missing_decimal_point():
    assert _pct("1.71%") == (1.71, False)
    assert _pct("171%") == (1.71, True)


def test_infer_denominator():
    assert infer_denominator([66.67, 33.33]) == 3
    oct24 = pd.read_csv(ROOT / "data/raw/inflow_channels.csv", dtype={"month": str}).query("month == '2024-10'")
    shares = list(oct24.share_pct)
    assert infer_denominator(shares) == 409  # 2024.10 실제 유입 건수
    shares[0] = 48.30  # OCR이 48.90을 48.30으로 읽은 실제 사례
    assert infer_denominator(shares) is None


def test_choose_shares_fixes_one_misread_digit():
    # 정답 2/3 = 66.67, 1/3 = 33.33. 첫 비율은 '66.07' 로도 읽혔다
    assert choose_shares([[66.07, 66.67], [33.33]]) == [66.67, 33.33]
    # 두 후보 모두 규칙을 못 맞추면 고르지 않는다
    assert choose_shares([[66.07, 61.67], [33.33]]) is None


def test_inflow_sum_rule():
    rows = pd.DataFrame({"channel": ["A", "B"], "share_pct": [66.67, 32.33]})
    s = Screen(file="i.png", kind="inflow", period="2024-10", rows=rows,
               keywords=pd.DataFrame({"rank": range(1, 21), "share_pct": [1.0] * 20}))
    validate(s)
    assert any("합계" in i for i in s.issues)


def test_top_posts_missing_first_row_is_caught():
    # 1위 행을 놓치면 남은 첫 행의 순위가 2위로 시작한다
    rows = pd.DataFrame({"rank": [2, 2, 4], "title": ["a", "b", "c"], "views": [4, 4, 3]})
    s = Screen(file="p.png", kind="top_posts", period="2026-11", rows=rows)
    validate(s)
    assert any("빠졌을" in i for i in s.issues)


def test_channel_matching():
    assert match_channel("네이버 블로그검 색_모바일")[0] == "네이버 블로그검색_모바일"
    assert match_channel("네이버 플레이스pc")[0] == "네이버 플레이스_PC"
    names = [n for n, _ in assign_channels([["Daum_PC"], ["Daum_PC 모바일"]])]
    assert len(set(names)) == 2  # 한 화면 안에서 같은 이름을 두 번 배정하지 않는다


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract 없음")
def test_real_capture_end_to_end():
    from extract.cli import extract_one
    s = extract_one(ROOT / "data/screenshots/views_2025-10.png")
    assert s.ok and s.kind == "views" and len(s.rows) == 13
    assert s.rows.iloc[-1].total == 452
