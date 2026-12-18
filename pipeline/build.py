"""블로그 콘텐츠 성과 데이터 검증·집계 파이프라인.

data/raw 의 CSV(네이버 블로그 통계 캡처를 옮겨 적은 값)를 읽어
1) 원본 값을 검증하고  2) 지표를 계산해  3) docs/data.json 과 data/processed/*.csv 로 내보낸다.

실행: python pipeline/build.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

LAST_POST_MONTH = "2024-08"  # 블로그 운영자 확인: 마지막 글 작성 시점

# ---------------------------------------------------------------- 분류 규칙
CHANNEL_GROUPS = [
    # (그룹, 판정 함수) — 위에서부터 처음 맞는 규칙을 쓴다
    ("네이버 검색", lambda c: c.startswith("네이버") and "검색" in c),
    ("다음 검색", lambda c: c.startswith("Daum 검색")),
    ("해외 검색엔진", lambda c: c in ("Google", "Bing")),
    ("네이버 플레이스", lambda c: "플레이스" in c),
    ("블로그 내부", lambda c: c.startswith("네이버 블로그_")),
    ("포털 기타", lambda c: True),
]
SEARCH_GROUPS = {"네이버 검색", "다음 검색", "해외 검색엔진"}

# 검색어 → 콘텐츠(글) 주제. 검색어에 들어 있는 단어로 판정한다.
TOPIC_RULES = [
    ("돈키호테 키리모찌", ["키리모찌", "모찌", "찹쌀", "젤라떡"]),
    ("괘법르네시떼 돼지찌개", ["르네시떼", "괘법", "궤법"]),
    ("중앙동 오향장육", ["오향장육"]),
    ("서면 지코바", ["지코바"]),
    ("부산대 돈쇼우", ["돈쇼우"]),
    ("이정태 본참치", ["본참치"]),
    ("개나리아구찜", ["아구찜"]),
    ("덕천 더도이·국밥", ["더도이", "국밥", "덕천"]),
    ("김해공항 설렁탕", ["설렁탕"]),
    ("세부 여행", ["라오라오", "아얄라몰", "세부", "막탄"]),
    ("자갈치 영도상회", ["자갈치"]),
    ("명지 카페 데미타세", ["아외카페", "야외카페"]),
    ("고구마 에어프라이어", ["고구마"]),
]
SPONSORED_TOPICS = {"자갈치 영도상회", "명지 카페 데미타세"}  # 운영자 확인: 체험단 글

# 장소·상호를 찾는 검색이 아니라 방법·가격·의미를 묻는 검색
INFO_WORDS = ["가격", "먹는법", "굽는법", "굽는방법", "구우는법", "시간", "에어프라이어",
              "낱개", "뜻", "vs", "양념", "공기밥", "곱빼기", "포장", "노상주차", "상품권"]


def channel_group(channel: str) -> str:
    for group, rule in CHANNEL_GROUPS:
        if rule(channel):
            return group
    raise AssertionError(channel)


def topic_of(keyword: str) -> str:
    for topic, words in TOPIC_RULES:
        if any(w in keyword for w in words):
            return topic
    return "기타"


def intent_of(keyword: str) -> str:
    return "정보형" if any(w in keyword for w in INFO_WORDS) else "장소·상품명형"


# ---------------------------------------------------------------- 추정
def infer_inflow_count(shares: pd.Series) -> dict:
    """비율(%)만 공개된 표에서 분모(유입 건수)를 역산한다.

    네이버 통계의 비율은 '건수 / 전체' 를 소수 둘째 자리로 반올림한 값이다.
    가장 작은 비율은 보통 1건이므로 분모는 100/최솟값 근처에 있다.
    후보 분모마다 모든 비율이 정수 건수로 설명되는지 확인해, 오차가 가장 작은 값을 고른다.
    """
    lo = shares.min()
    best = None
    # 최솟값이 1건이 아닐 수도 있으므로(예: 2건) 분모 후보를 넉넉히 본다
    for n in range(max(1, int(100 / lo * 0.5)), int(100 / lo * 4) + 2):
        counts = shares * n / 100
        rebuilt = (counts.round() / n * 100).round(2)  # 반올림된 비율을 그대로 재현하는가
        err = float((rebuilt - shares).abs().max())
        if err < 0.005:  # 모든 비율을 정확히 재현하는 가장 작은 분모
            return {"n": n, "max_pct_error": err}
        if best is None or err < best["max_pct_error"]:
            best = {"n": n, "max_pct_error": err}
    return best


def fit_decay(months: pd.Series, values: pd.Series, t=None) -> dict:
    """log(값) = a + b·t 최소제곱 적합. 월 감소율과 반감기를 돌려준다.

    t: 첫 달을 0으로 한 경과 개월. 중간 달을 뺀 경우에도 실제 간격을 쓰도록 넘긴다.
    """
    t = np.arange(len(values)) if t is None else np.asarray(t, dtype=float)
    b, a = np.polyfit(t, np.log(values.to_numpy(dtype=float)), 1)
    monthly = math.exp(b) - 1
    return {
        "monthly_change": monthly,
        "half_life_months": math.log(0.5) / b if b < 0 else None,
        "intercept": math.exp(a),  # t=0(첫 달)에서의 적합값
        "slope": b,
        "from": months.iloc[0],
        "to": months.iloc[-1],
        "n": int(len(values)),
    }


def flag_spikes(values: pd.Series, ratio: float = 1.6) -> pd.Series:
    """앞뒤 두 달 중앙값보다 ratio 배 이상 큰 달을 일시적 급증으로 표시한다."""
    flags = []
    v = values.to_numpy(dtype=float)
    for i in range(len(v)):
        neigh = [v[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(v)]
        flags.append(bool(v[i] >= ratio * float(np.median(neigh))))
    return pd.Series(flags, index=values.index)


# ---------------------------------------------------------------- 검증
def validate(traffic: pd.DataFrame, channels: pd.DataFrame, keywords: pd.DataFrame) -> list[dict]:
    checks: list[dict] = []

    def add(name, ok, detail, level="error"):
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "level": level})

    wide = traffic.pivot(index="month", columns="metric", values="total")
    months = pd.period_range(wide.index.min(), wide.index.max(), freq="M").astype(str)
    add("월 데이터 연속성", list(months) == list(wide.index),
        f"{wide.index.min()} ~ {wide.index.max()}, {len(wide)}개월 빠짐 없음")

    v = traffic[traffic.metric == "views"]
    seg = v[["mutual_neighbor", "neighbor", "other"]].sum(axis=1)
    bad = v.loc[seg != v.total, "month"].tolist()
    add("조회수 = 피이웃+서로이웃+기타", not bad, "모든 달 일치" if not bad else f"불일치: {bad}")

    u = traffic[traffic.metric == "visitors"]
    useg = u[["mutual_neighbor", "neighbor", "other"]].sum(axis=1)
    over = u.loc[useg > u.total, "month"].tolist()
    add("순방문자수 구분값 합계", True,
        "구분값 합이 전체보다 큰 달: " + ", ".join(over) +
        ". 한 사람이 한 달 안에 여러 구분으로 집계될 수 있어 순방문자수는 구분별로 더하지 않는다."
        if over else "구분값 합이 전체와 같음", level="note")

    vv = wide["views"] >= wide["visitors"]
    add("조회수 ≥ 순방문자수", vv.all(), "모든 달 충족" if vv.all() else str(wide[~vv].index.tolist()))

    sums = channels.groupby("month").share_pct.sum()
    off = sums[(sums - 100).abs() > 0.1]
    add("유입경로 비율 합 = 100%", off.empty,
        "월별 합계 " + ", ".join(f"{m} {s:.2f}%" for m, s in sums.items()))

    mono = keywords.groupby("month").share_pct.apply(lambda s: s.is_monotonic_decreasing)
    add("상세 유입경로 정렬", mono.all(), "모든 달 비율 내림차순" if mono.all() else str(mono[~mono]))
    return checks


# ---------------------------------------------------------------- 메인
def build(out_dir: Path = OUT, docs_dir: Path = DOCS) -> dict:
    """out_dir·docs_dir 를 바꾸면 저장소 파일을 건드리지 않고 실행할 수 있다 (테스트용)."""
    traffic = pd.read_csv(RAW / "monthly_traffic.csv", dtype={"month": str})
    channels = pd.read_csv(RAW / "inflow_channels.csv", dtype={"month": str})
    keywords = pd.read_csv(RAW / "inflow_keywords.csv", dtype={"month": str})
    # 조회수 순위는 가장 최근 달의 캡처를 쓴다 (data/raw/top_posts_YYYY-MM.csv)
    post_file = sorted(RAW.glob("top_posts_*.csv"))[-1]
    posts_month = post_file.stem.replace("top_posts_", "")
    posts = pd.read_csv(post_file, dtype={"written": str})

    checks = validate(traffic, channels, keywords)
    failed = [c for c in checks if c["level"] == "error" and not c["ok"]]
    if failed:
        raise SystemExit(f"검증 실패: {failed}")

    # --- 월별 트래픽
    wide = traffic.pivot(index="month", columns="metric", values="total").reset_index()
    wide["views_per_visitor"] = (wide.views / wide.visitors).round(2)
    last = pd.Period(LAST_POST_MONTH, "M")
    wide["months_since_last_post"] = [(pd.Period(m, "M") - last).n for m in wide.month]
    wide["spike"] = flag_spikes(wide.views)
    wide["t"] = range(len(wide))  # 첫 달(2024-10)부터 경과 개월
    wide["yoy_views"] = (wide.views / wide.views.shift(12) - 1).round(3)

    decay_all = fit_decay(wide.month, wide.views, wide.t)
    calm = wide[~wide.spike]
    decay_calm = fit_decay(calm.month, calm.views, calm.t)
    # 같은 달끼리 비교(계절 영향 제거)
    yoy = wide.dropna(subset=["yoy_views"])[["month", "views", "yoy_views"]]

    # --- 유입경로
    channels["group"] = channels.channel.map(channel_group)
    channels["is_search"] = channels.group.isin(SEARCH_GROUPS)
    channels["is_mobile"] = channels.channel.str.contains("모바일")
    inflow = []
    for m, g in channels.groupby("month"):
        inf = infer_inflow_count(g.share_pct)
        inflow.append({
            "month": m,
            "inflow_count_est": inf["n"],
            "inflow_fit_max_error_pct": inf["max_pct_error"],
            "search_share": round(g.loc[g.is_search, "share_pct"].sum(), 2),
            "naver_search_share": round(g.loc[g.group == "네이버 검색", "share_pct"].sum(), 2),
            "mobile_share": round(g.loc[g.is_mobile, "share_pct"].sum(), 2),
            "top_channel": g.sort_values("share_pct").iloc[-1].channel,
            "top_channel_share": float(g.share_pct.max()),
        })
    inflow = pd.DataFrame(inflow)
    inflow = inflow.merge(wide[["month", "views"]], on="month")
    group_share = (channels.groupby(["month", "group"]).share_pct.sum().round(2)
                   .unstack(fill_value=0).reset_index())

    # --- 검색어
    keywords["topic"] = keywords.keyword.map(topic_of)
    keywords["intent"] = keywords.keyword.map(intent_of)
    keywords["sponsored"] = keywords.topic.isin(SPONSORED_TOPICS)
    keywords = keywords.merge(inflow[["month", "inflow_count_est"]], on="month")
    keywords["count_est"] = (keywords.share_pct * keywords.inflow_count_est / 100).round().astype(int)

    covered = keywords.groupby("month").share_pct.sum().round(2).rename("top20_share")
    topic_month = (keywords.groupby(["month", "topic"]).share_pct.sum().round(2)
                   .unstack(fill_value=0))
    topic_total = keywords.groupby("topic").count_est.sum().sort_values(ascending=False)
    intent_month = (keywords.groupby(["month", "intent"]).share_pct.sum().round(2)
                    .unstack(fill_value=0))
    intent_ratio = (intent_month["정보형"] / covered).round(3).rename("info_share_of_top20")
    kiri = topic_month.get("돈키호테 키리모찌")
    kiri_ratio = (kiri / covered).round(3).rename("kirimochi_share_of_top20")

    # --- 최근 달 게시물
    posts["age_months"] = [(pd.Period(posts_month, "M") - pd.Period(d[:7], "M")).n for d in posts.written]
    posts["info_post"] = posts.title.str.contains("굽는법|시간 온도")
    post_summary = {
        "posts_with_views": int(len(posts)),
        "listed_views": int(posts.views.sum()),
        "month": posts_month,
        "month_views": int(wide.loc[wide.month == posts_month, "views"].iloc[0]),
        "info_posts": int(posts.info_post.sum()),
        "info_post_views": int(posts.loc[posts.info_post, "views"].sum()),
        "sponsored_posts": int(posts.sponsored.sum()),
        "sponsored_views": int(posts.loc[posts.sponsored == 1, "views"].sum()),
        "nonsponsored_posts": int((posts.sponsored == 0).sum()),
        "nonsponsored_views": int(posts.loc[posts.sponsored == 0, "views"].sum()),
        "age_min": int(posts.age_months.min()),
        "age_max": int(posts.age_months.max()),
    }

    # --- 내보내기
    out_dir.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out_dir / "monthly_traffic_metrics.csv", index=False)
    inflow.to_csv(out_dir / "inflow_summary.csv", index=False)
    keywords.to_csv(out_dir / "keywords_classified.csv", index=False)
    channels.to_csv(out_dir / "channels_classified.csv", index=False)

    peak = wide.loc[wide.views.idxmax()]
    latest = wide.iloc[-1]
    data = {
        "generated_from": "data/raw/*.csv (네이버 블로그 통계 캡처 전사)",
        "last_post_month": LAST_POST_MONTH,
        "checks": checks,
        "monthly": wide.to_dict(orient="records"),
        "decay": {"all": decay_all, "excluding_spikes": decay_calm},
        "yoy": yoy.to_dict(orient="records"),
        "inflow": inflow.to_dict(orient="records"),
        "channel_groups": group_share.to_dict(orient="records"),
        "keyword_topics_month": topic_month.reset_index().to_dict(orient="records"),
        "keyword_topic_totals": [{"topic": t, "count_est": int(c), "sponsored": t in SPONSORED_TOPICS}
                                 for t, c in topic_total.items()],
        "keyword_coverage": covered.reset_index().to_dict(orient="records"),
        "intent": pd.concat([intent_month, intent_ratio, kiri_ratio, covered], axis=1)
                    .reset_index().to_dict(orient="records"),
        "keywords": keywords.drop(columns=["inflow_count_est"]).to_dict(orient="records"),
        "posts_latest": posts.to_dict(orient="records"),
        "post_summary": post_summary,
        "kpi": {
            "peak_month": peak.month, "peak_views": int(peak.views),
            "latest_month": latest.month, "latest_views": int(latest.views),
            "total_views": int(wide.views.sum()),
            "months": int(len(wide)),
            "months_without_posts": int(wide.months_since_last_post.iloc[-1]),
            "calm_months": int((~wide.spike).sum()),
        },
    }
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "data.json").write_text(json.dumps(_clean(data), ensure_ascii=False, indent=1,
                                               default=_json_default, allow_nan=False),
                                    encoding="utf-8")
    return data


def _clean(o):
    """NaN 을 null 로 바꾼다 (브라우저 JSON.parse 는 NaN 을 읽지 못한다)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        # 운영체제마다 마지막 자리가 달라 매번 '변경'으로 잡히지 않도록 반올림
        return None if math.isnan(o) else round(o, 10)
    return o


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    d = build()
    for c in d["checks"]:
        print(("OK  " if c["ok"] else "FAIL") + f" [{c['level']}] {c['check']}: {c['detail']}")
    print(json.dumps({k: d[k] for k in ("kpi", "decay", "post_summary")}, ensure_ascii=False, indent=1,
                     default=_json_default))
