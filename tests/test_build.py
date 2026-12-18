import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import build  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("build")
    return build.build(out_dir=d / "processed", docs_dir=d / "docs")


def test_all_error_checks_pass(data):
    assert all(c["ok"] for c in data["checks"] if c["level"] == "error")


def test_inflow_count_reproduces_every_share(data):
    # 역산한 유입 건수로 모든 비율을 소수 둘째 자리까지 그대로 재현해야 한다
    for row in data["inflow"]:
        assert row["inflow_fit_max_error_pct"] < 0.005, row["month"]


def test_inflow_count_never_exceeds_views(data):
    for row in data["inflow"]:
        assert row["inflow_count_est"] <= row["views"], row["month"]


def test_infer_inflow_count_known_case():
    # 1/3, 2/3 → 33.33%, 66.67% 의 분모는 3
    assert build.infer_inflow_count(pd.Series([66.67, 33.33]))["n"] == 3
    # 최솟값이 2건인 경우: 2/7, 5/7
    assert build.infer_inflow_count(pd.Series([71.43, 28.57]))["n"] == 7


def test_keyword_counts_are_consistent(data):
    kw = pd.DataFrame(data["keywords"])
    assert (kw.count_est >= 1).all()


@pytest.mark.parametrize("channel,group", [
    ("네이버 통합검색_모바일", "네이버 검색"),
    ("네이버 블로그검색_PC", "네이버 검색"),
    ("네이버 이미지검색_모바일", "네이버 검색"),
    ("Daum 검색_PC", "다음 검색"),
    ("Daum_모바일", "포털 기타"),
    ("네이버 블로그_모바일", "블로그 내부"),
    ("네이버 플레이스_PC", "네이버 플레이스"),
    ("Google", "해외 검색엔진"),
    ("네이버 메인_모바일_홈판", "포털 기타"),
])
def test_channel_group(channel, group):
    assert build.channel_group(channel) == group


@pytest.mark.parametrize("kw,topic,intent", [
    ("돈키호테 키리모찌 가격", "돈키호테 키리모찌", "정보형"),
    ("호랑이젤라떡 낱개", "돈키호테 키리모찌", "정보형"),
    ("궤법르네시떼 노상주차", "괘법르네시떼 돼지찌개", "정보형"),
    ("명지아외카페", "명지 카페 데미타세", "장소·상품명형"),
    ("자갈치시장 회", "자갈치 영도상회", "장소·상품명형"),
])
def test_keyword_rules(kw, topic, intent):
    assert build.topic_of(kw) == topic
    assert build.intent_of(kw) == intent


def test_decay_fit_recovers_known_rate():
    months = pd.Series([f"m{i}" for i in range(12)])
    vals = pd.Series([100 * 0.9 ** i for i in range(12)])
    fit = build.fit_decay(months, vals)
    assert fit["monthly_change"] == pytest.approx(-0.1, abs=1e-9)
    assert fit["half_life_months"] == pytest.approx(6.579, abs=1e-3)
