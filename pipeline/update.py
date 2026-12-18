"""캡처 폴더 → 변환·검증 → 원본 데이터 병합 → 대시보드 재생성.

GitHub Actions와 로컬에서 같은 명령으로 돌아간다.
    python pipeline/update.py

결과
- data/extracted/      : 이번 실행의 변환 결과와 review.md
- data/raw/            : 검증을 통과하고 기존 값과 충돌하지 않는 값만 추가됨
- docs/data.json       : 원본 데이터가 바뀌었으면 다시 생성
- data/extracted/update_report.md : 사람이 확인할 것 (GitHub 이슈 본문으로 쓰임)
종료 코드는 항상 0이고, 확인할 것이 있는지는 GITHUB_OUTPUT(needs_review)로 알린다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))

from extract.cli import run  # noqa: E402
from extract.merge import merge  # noqa: E402

import build  # noqa: E402  (pipeline/build.py)
import pandas as pd  # noqa: E402


def already_entered(s) -> bool:
    raw = ROOT / "data" / "raw"
    if s.period is None:
        return False
    if s.kind in ("views", "visitors"):
        t = pd.read_csv(raw / "monthly_traffic.csv", dtype={"month": str})
        return bool(((t.month == s.period) & (t.metric == s.kind)).any())
    if s.kind == "inflow":
        c = pd.read_csv(raw / "inflow_channels.csv", dtype={"month": str})
        return bool((c.month == s.period).any())
    if s.kind == "top_posts":
        return (raw / f"top_posts_{s.period}.csv").exists()
    return False


def main() -> int:
    shots = sorted((ROOT / "data" / "screenshots").glob("*.png"))
    screens, cross = run(shots, ROOT / "data" / "extracted")
    rep = merge([s for s in screens if s.ok], ROOT / "data" / "raw")
    if rep.changed:
        build.build()

    failed_all = [s for s in screens if not s.ok]
    # 자동 변환에 실패했어도 그 달 값을 이미 사람이 넣어 두었으면 다시 알리지 않는다
    done = [s for s in failed_all if already_entered(s)]
    failed = [s for s in failed_all if s not in done]
    needs_review = bool(failed or cross or rep.conflicts or rep.todo)

    lines = ["# 캡처 자동 반영 결과", ""]
    lines.append(f"캡처 {len(screens)}장 · 자동 통과 {len(screens) - len(failed_all)}장 · "
                 f"새로 반영 {len(rep.added)}건 · 기존과 같음 {rep.same}건")
    if rep.added:
        lines += ["", "## 새로 반영한 값"] + [f"- {a}" for a in rep.added]
    if rep.conflicts:
        lines += ["", "## 기존 값과 달라서 넣지 않은 것 (어느 쪽이 맞는지 확인)"] + [f"- {c}" for c in rep.conflicts]
    if rep.todo:
        lines += ["", "## 사람이 채워야 하는 것"] + [f"- [ ] {t}" for t in rep.todo]
    if failed:
        lines += ["", "## 검증을 통과하지 못한 캡처", "",
                  "자세한 이유는 `data/extracted/review.md`에 있습니다. 확인 후 `data/raw`에 직접 고쳐 넣으면 됩니다."]
        lines += [f"- {s.file}: {s.issues[0] if s.issues else ''}" for s in failed]
    if done:
        lines += ["", "## 자동 변환은 실패했지만 이미 사람이 입력한 달 (참고)"]
        lines += [f"- {s.file}" for s in done]
    if cross:
        lines += ["", "## 캡처 사이 불일치"] + [f"- {c}" for c in cross]
    if rep.skipped:
        lines += ["", "## 규칙상 넣지 않은 것"] + [f"- {s}" for s in rep.skipped]
    report = "\n".join(lines) + "\n"
    (ROOT / "data" / "extracted" / "update_report.md").write_text(report, encoding="utf-8")
    print(report)

    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"needs_review={'true' if needs_review else 'false'}\n")
            f.write(f"changed={'true' if rep.changed else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
