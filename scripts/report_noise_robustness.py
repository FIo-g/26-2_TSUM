"""Build publication files directly from completed WSL runs, including paired differences."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd

from noise_inference import CONDITIONS
from tsum.eval.noise_metrics import summarize_draws
from tsum.eval.noise_robustness import BOOT_SEED, DATA, NOISE_SEED, ROOT
from tsum.schema import AV2_ATTRIBUTION

STEM = "noise_robustness"
OUT = Path(__file__).resolve().parents[1] / "results"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
NAMES = {"M6-v2-HR": "M6-v2 예고", "M5-v2-HR": "M5-v2 예고", "M3": "M3 시드 평균", "M1": "M1"}
COLORS = ["#006e63", "#2b5ea8", "#c4590d", "#724989"]
SERIES = [("트랙별 상관 오차", ["clean", "ar05", "ar1", "ar2"]),
          ("프레임별 독립 오차", ["clean", "iid05", "iid1", "iid2"])]


def figure(df):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Noto Sans CJK KR", "Noto Sans CJK JP", "AppleGothic", "Malgun Gothic") if f in fonts)
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#bec7d6",
                         "text.color": "#14243a", "ytick.color": "#45566b", "xtick.color": "#45566b"})
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.2), sharey="col")
    fig.subplots_adjust(top=.80, bottom=.14, left=.105, right=.974, hspace=.41, wspace=.31)
    fig.text(.035, .935, "과거 위치 오차에 따른 끼어들기 경보 성능", fontsize=21, weight="bold")
    fig.text(.035, .885, "AV2 모의 실험   /   동일한 평가창과 예고 임계값 유지   /   음영은 시나리오 부트스트랩 95% 신뢰구간",
             color="#526277", fontsize=11.5)
    for i, (title, conditions) in enumerate(SERIES):
        for j, (metric, label) in enumerate([("pr_auc_env", "사건 PR-AUC (상단 포락선)"),
                                            ("recall", "사건 재현율"), ("fp", "오경보 건수 (로그 눈금)")]):
            ax = axes[i, j]
            for k, (key, legend) in enumerate(NAMES.items()):
                group = df.loc[df.model == key].set_index("condition").loc[conditions]
                if group[metric].isna().all():
                    continue
                color = COLORS[k]
                x = group.scale.to_numpy()
                ax.plot(x, group[metric], label=legend, marker="os^D"[k], markersize=5,
                        color=color, lw=2.3 if k == 0 else 1.8)
                ax.fill_between(x, group[metric+"_lo"], group[metric+"_hi"], color=color,
                                linewidth=0, alpha=.14)
            if i == 0:
                ax.set_title(label, loc="left", pad=10, fontsize=12.5, weight="bold")
            if j == 0:
                ax.set_ylabel(title, labelpad=10, weight="bold", fontsize=12)
                ax.set_ylim(bottom=0)
            if metric == "recall":
                ax.set_ylim(0, 1.03)
                ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
            if metric == "fp":
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.set_xticks([0, .5, 1, 2], ["0", "0.5×", "1×", "2×"])
            ax.set_xlim(-.07, 2.07)
            ax.grid(axis="y", color="#dae1e8", linewidth=.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5)
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="upper right", ncol=4,
               bbox_to_anchor=(.985, .976), frameon=False, fontsize=10)
    fig.text(.035, .058, "가로축은 위치 오차 배율입니다. 1×는 거리 구간별 IPM 중앙값에 맞춘 합성 잡음입니다.", fontsize=10.5)
    fig.text(.035, .021, AV2_ATTRIBUTION, color="#57687a", fontsize=9)
    source = df.loc[(df.condition == "clean") & (df.model == "M6-v2-HR"), "m6a"].item()
    fig.text(.974, .058, f"M6-v2 · {source}", ha="right", color="#57687a", fontsize=10)
    fig.savefig(FIGURES / f"{STEM}.png", dpi=160)
    plt.close(fig)


def write_differences(promoted):
    records = []
    with np.load(ROOT / "clean_draws.npz") as base:
        for name in CONDITIONS:
            if name == "clean":
                continue
            with np.load(ROOT / f"{name}_draws.npz") as noise:
                for key in base.files:
                    model, metric = key.split(".")
                    diff = noise[key] - base[key]
                    records.append(dict(condition=name, reference="clean", model=model, metric=metric,
                                        **summarize_draws({"delta": diff})))
    if promoted:
        with np.load(ROOT / "frozen_draws.npz") as base, np.load(ROOT / "v4_draws.npz") as v4:
            for key in v4.files:
                model, metric = key.split(".")
                diff = v4[key] - base[key.replace("v4-", "M6-v2-")]
                records.append(dict(condition="v4", reference="frozen", model=model, metric=metric,
                                    **summarize_draws({"delta": diff})))
    pd.DataFrame(records).to_csv(TABLES / f"{STEM}_paired.csv", index=False)


def write_summary(df, meta, lock):
    """Emit Markdown for inclusion in the briefing without copying numbers by hand."""
    def interval(row, key, fmt):
        return (f"{row[key]:{fmt}} "
                f"[{row[key+'_lo']:{fmt}}, {row[key+'_hi']:{fmt}}]")

    rows = df.set_index(["condition", "model"])
    summary = [
        "| 입력 | PR-AUC_env [95% CI] | 재현율 | 정밀도 | F1 | 전체 FP [95% CI] | 곡선 FP | 정차 FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cases = [("frozen", "동결"), ("restored", "복원 · 저장 특징"), ("clean", "복원 · 0×")]
    for title, conditions in SERIES:
        cases += [(name, f"{title} {CONDITIONS[name][0]:g}×") for name in conditions[1:]]
    if lock["promotion_passed"]:
        cases.append(("v4", "v4 · 동결 입력"))
    for name, label in cases:
        r = rows.loc[(name, "v4-HR" if name == "v4" else "M6-v2-HR")]
        summary.append(f"| {label} | {interval(r, 'pr_auc_env', '.4f')} | {r.recall:.2%} | "
                       f"{r.precision:.2%} | {r.f1:.4f} | {interval(r, 'fp', ',.0f')} | "
                       f"{r.curve_fp:,.0f} | {r.stationary_fp:,.0f} |")
    summary += ["", "## 복원 검산", "",
                "| 비교 대상 | 행 수 | 최대 절대오차 | 평균 절대오차 | 원본 지표 | 복원 − 원본 |",
                "|---|---:|---:|---:|---:|---:|"]
    for model, name in [("oof_fit", "M6-A · OOF"), ("pred_dev", "M6-A · dev"),
                        ("pred_val", "M6-A · val"), ("m6b_v2", "M6-v2 · val")]:
        d = meta["parity"][model]
        metric, delta = "—", "—"
        if "ap" in d:
            metric, delta = f"AP {d['ap']:.6f}", d["delta_ap"]
        elif "auc" in d:
            metric, delta = f"PR-AUC_env {d['auc']:.6f}", d["delta_auc"]
        summary.append(f"| {name} | {d['rows']:,} | {d['max_abs']} | {d['mean_abs']} | {metric} | {delta} |")
    summary += ["", "## v4 후보 선정", "",
                "| train-3 후보 | 상승 / 하강 계수 | PR-AUC_env | 곡선 PR-AUC_env | 평균 선행 시간 (초) |",
                "|---|---:|---:|---:|---:|"]
    for record in lock["grid_search"]:
        tag = {"baseline": "M6-v2", "asymmetric": "비대칭 평활", "peak": "최댓값 감쇠"}[record["method"]]
        if record == lock["selected"]:
            tag = f"**{tag}**"
        summary.append(f"| {tag} | {record['attack']:g} / {record['release']:g} | "
                       f"{record['dev_pr_auc_env']:.6f} | {record['dev_curve_pr_auc_env']:.6f} | "
                       f"{record['dev_lead_mean']:.3f} |")
    (ROOT / "summary.md").write_text("\n".join(summary) + "\n")


def read(file):
    return json.loads((ROOT / file).read_text())


def clean_audit():
    """Distinguish exact training replay from end-to-end GPU batching effects."""
    from tsum.eval.noise_robustness import RESTORED, difference, v2_lock

    saved = pd.read_parquet(RESTORED / "m6b_v2.parquet", columns=["prob"]).prob.to_numpy()
    scores = pd.read_parquet(ROOT / "clean/predictions.parquet", columns=["m6b_v2", "roi"])
    recomputed = scores.m6b_v2[scores.roi].to_numpy()
    result = difference(saved, recomputed)
    for op, tau in v2_lock()["models"]["m6b_v2"]["thresholds"].items():
        result[op+"_flips"] = int(np.count_nonzero((saved >= tau) != (recomputed >= tau)))
    with np.load(ROOT / "clean_draws.npz") as clean, np.load(ROOT / "frozen_draws.npz") as frozen:
        key = "M6-v2-HR.pr_auc_env"
        result["delta_auc"] = float(clean[key][0]-frozen[key][0])
        result["changed_draws"] = [k for k in clean.files if not np.array_equal(clean[k], frozen[k])]
    return result


def main():
    for d in (TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    lock = read("dev_selection_lock_v4.json")
    conditions = ["frozen", "restored", *CONDITIONS]
    digest = sha256((ROOT / "dev_selection_lock_v4.json").read_bytes()).hexdigest()
    if lock["promotion_passed"]:
        if (ROOT / "v4_val_started").read_text() != digest:
            raise ValueError("Validation used another lock")
        conditions.append("v4")
    elif (ROOT / "v4_val_started").exists():
        raise ValueError("Rejected candidate has a validation record")
    df = pd.concat([pd.read_csv(ROOT / f"{c}.csv", engine="pyarrow") for c in conditions], ignore_index=True)
    if df.n_windows.nunique() != 1 or df.n_events.nunique() != 1 or df.n_scenarios.nunique() != 1:
        raise ValueError("Cohort changed")
    if df.duplicated(["condition", "model"]).any() or set(df.condition) != set(conditions):
        raise ValueError("Duplicate or missing condition")
    end_to_end = clean_audit()
    if end_to_end["changed"] or read("clean/control.json")["m6a"]:
        rows = df.condition.isin(CONDITIONS) & df.model.str.startswith("M6-v2")
        df.loc[rows, "m6a"] = "restored M6-A (not bit-identical)"
    df.to_csv(TABLES / f"{STEM}.csv", index=False)
    write_differences(lock["promotion_passed"])
    figure(df)
    meta = dict(attribution=AV2_ATTRIBUTION, noise_seed=NOISE_SEED, bootstrap_seed=BOOT_SEED,
                clean_vs_replay=end_to_end, parity=read("parity.json"), control=read("clean/control.json"),
                conditions=CONDITIONS,
                v2_thresholds={k: m["thresholds"] for k, m in json.loads(
                    (DATA/"eval/dev_selection_lock_v2.json").read_text())["models"].items()
                    if k in ("m5_v2", "m6b_v2")},
                dev_lock_sha256=digest,
                dev_v2_lock_sha256=sha256((DATA/"eval/dev_selection_lock_v2.json").read_bytes()).hexdigest(),
                source_m6a_sha256=sha256((ROOT/"code/.venv/replay/original_m6a.py").read_bytes()).hexdigest())
    (TABLES / "dev_selection_lock_v4.json").write_bytes((ROOT / "dev_selection_lock_v4.json").read_bytes())
    write_summary(df, meta, lock)
    (TABLES / f"{STEM}_audit.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
