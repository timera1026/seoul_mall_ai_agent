"""
닻 점수 (DAT Score)
===================
'이 상권 × 이 업종' 조합이 창업하기에 얼마나 좋은지 0~100점과 등급(A~D)으로 매긴다.
위치 → 업종 추천, 업종 → 위치 추천, 매물 수익 계산이 모두 이 점수 하나를 같이 쓴다.

다섯 가지 항목을 '서울에서 같은 업종을 하는 상권들'과 비교한 백분위(0~1)로 바꾼 뒤 가중합한다.

  항목     비중  쓰는 데이터                               높을수록 좋은 것
  ------  ----  ---------------------------------------  ------------------------------
  수요     30%  하루 관심 유동인구 (유동인구 × 업종 궁합)    찾아올 사람이 많다
  매출력   25%  점포당 월매출 (서울시 추정매출 ÷ 점포 수)    여기 가게들이 실제로 번다
  경쟁     15%  점포 1곳당 관심 유동인구 (내가 들어간 뒤)    손님을 나눠 먹을 가게가 적다
  생존     15%  폐업률 (낮을수록 좋음)                      이 업종이 여기서 오래 버틴다
  추세     15%  직전 분기 대비 유동인구·점포당 매출 증감      좋아지는 동네다

- 데이터가 없거나 점포가 너무 적어 믿기 어려운 항목은 '중간보다 조금 아래(40점)'로 본다.
  (같은 업종 가게가 0곳인 상권이 경쟁 항목 하나로 1등이 되는 것을 막기 위한 보수적 처리)
- 5개 항목을 평균 내면 대부분 50점 근처로 몰리므로(평균 효과), 최종 점수는 그 종합값을
  '서울에서 같은 업종을 하는 상권들 사이의 순위'로 다시 펼친다.
  → 닻 점수 80점 = 서울 같은 업종 상권 중 상위 20%.
- 매물 월세를 알면 rent_adjust()로 '임대료 ÷ 예상 매출' 비율에 따라 감점한다.
- 가중치·등급 기준은 아래 WEIGHTS, GRADES만 바꾸면 전체에 반영된다.

데이터 출처: 서울시 상권분석서비스 (추정매출·점포·길단위인구)
"""

import bisect
import threading
import time

from foot_traffic import load_quarter_table, find_latest_quarter, previous_quarter
from compare_trade_area import summarize_population, compute_demand_score
from location_recommender import (
    SALES_FIELDS, STORE_FIELDS, MIN_STORES, DEMAND_PROFILE_MAP,
    per_store_table, calibrated_sales, resolve_business, _num,
)

WEIGHTS = {"수요": 0.30, "매출력": 0.25, "경쟁": 0.15, "생존": 0.15, "추세": 0.15}

# (최소 점수, 등급, 한 줄 판정)
GRADES = [
    (80, "A", "적극 검토할 만한 자리 (서울 상위 20%)"),
    (60, "B", "검토해 볼 만한 자리 (상위 40%)"),
    (40, "C", "신중하게 따져볼 자리 (중간)"),
    (0, "D", "다른 자리를 먼저 찾아볼 것 (하위 40%)"),
]
MIN_KNOWN_ITEMS = 3  # 이보다 적은 항목만 알면 점수를 '참고용'으로 표시
UNKNOWN_VALUE = 0.4  # 모르는 항목은 중간(0.5)보다 조금 낮게

# 임대료 ÷ 예상 월매출 비율에 따른 감점 (비율 상한, 감점)
RENT_PENALTY = [(0.15, 0), (0.20, 5), (0.25, 12), (9.99, 20)]

AGES = ["10대", "20대", "30대", "40대", "50대", "60대_이상"]
DAYS_PER_QUARTER = 91
TREND_CLIP = 0.5  # 분기 증감은 ±50%까지만 반영 (이상값 방지)

_CTX_TTL_SEC = 6 * 3600
_LOCK = threading.Lock()
_CTX = {"at": 0, "data": None}
_METRICS_CACHE = {}


# ---------------------------------------------------------------------------
# 1) 서울 전체 데이터 묶음 (현재 분기 + 직전 분기)
# ---------------------------------------------------------------------------

def _load_context():
    """서울 전체 상권의 매출·점포·유동인구 표를 현재/직전 분기로 불러와 둔다."""
    std_ym = find_latest_quarter() or "20241"

    sales, sales_q, msg = load_quarter_table("VwsmTrdarSelngQq", std_ym, SALES_FIELDS)
    if not sales:
        sales, sales_q, msg = load_quarter_table("VwsmTrdarSelngQq", previous_quarter(std_ym), SALES_FIELDS)
    if not sales:
        return {"error": "서울시 추정매출 데이터를 불러오지 못했습니다 (" + str(msg) + ")"}
    stores, _, _ = load_quarter_table("VwsmTrdhlStorQq", sales_q, STORE_FIELDS)

    prev_q = previous_quarter(sales_q)
    prev_sales, prev_sales_q, _ = load_quarter_table("VwsmTrdarSelngQq", prev_q, SALES_FIELDS)
    prev_stores, _, _ = load_quarter_table("VwsmTrdhlStorQq", prev_q, STORE_FIELDS)
    if prev_sales_q != prev_q:  # 직전 분기가 없으면 표가 최신 분기를 대신 돌려주므로 버린다
        prev_sales, prev_stores = [], []

    flpop, flpop_q, _ = load_quarter_table("VwsmTrdarFlpopQq", std_ym)
    prev_flpop, prev_flpop_q, _ = load_quarter_table("VwsmTrdarFlpopQq", previous_quarter(flpop_q or std_ym))
    if prev_flpop_q == flpop_q:
        prev_flpop = []

    return {
        "error": None,
        "sales_q": sales_q, "flpop_q": flpop_q,
        "sales": sales, "stores": stores,
        "prev_sales": prev_sales, "prev_stores": prev_stores,
        "flpop": {str(r.get("TRDAR_CD")): r for r in flpop},
        "prev_flpop": {str(r.get("TRDAR_CD")): r for r in prev_flpop},
        "svc_names": sorted({r.get("SVC_INDUTY_CD_NM") for r in sales if r.get("SVC_INDUTY_CD_NM")}),
    }


def get_context(force=False):
    with _LOCK:
        if not force and _CTX["data"] and time.time() - _CTX["at"] < _CTX_TTL_SEC:
            return _CTX["data"]
    data = _load_context()
    with _LOCK:
        if not data.get("error"):
            _CTX["data"], _CTX["at"] = data, time.time()
            _METRICS_CACHE.clear()
    return data


# ---------------------------------------------------------------------------
# 2) 업종 하나에 대한 서울 전체 상권별 원지표
# ---------------------------------------------------------------------------

def _growth(cur, prev):
    if not cur or not prev:
        return None
    return max(-TREND_CLIP, min(TREND_CLIP, cur / prev - 1))


def _fit(svc, pop, target_ages=None):
    """유동인구 구성과 이 업종 주 고객층의 궁합(0~1). 모르면 None."""
    fit = None
    key = DEMAND_PROFILE_MAP.get(svc)
    if pop and key:
        fit = compute_demand_score(key, pop)
    if pop and target_ages:
        total = sum(_num(pop.get(a)) or 0 for a in AGES)
        share = (sum(_num(pop.get(a)) or 0 for a in target_ages) / total) if total else None
        fit = share if fit is None or share is None else (fit + share) / 2
    return fit


def svc_metrics(svc, target_ages=None, ctx=None):
    """
    업종 svc에 대해 서울 모든 상권의 원지표를 계산한다.
    반환: {상권코드: {...원지표}}, {항목: 정렬된 값 리스트(백분위 계산용)}
    """
    ctx = ctx or get_context()
    cache_key = (svc, tuple(target_ages or []), ctx.get("sales_q"))
    with _LOCK:
        if cache_key in _METRICS_CACHE:
            return _METRICS_CACHE[cache_key]

    table, seoul_median = per_store_table(svc, ctx["sales"], ctx["stores"])
    prev_table, _ = per_store_table(svc, ctx["prev_sales"], ctx["prev_stores"]) if ctx["prev_sales"] else ({}, None)

    rows = {}
    for cd, fl in ctx["flpop"].items():
        pop = {k: _num(v) for k, v in summarize_population([fl]).items()}
        total = _num(pop.get("총_유동인구"))
        daily = total / DAYS_PER_QUARTER if total else None
        fit = _fit(svc, pop, target_ages)
        interested = daily * fit if (daily and fit is not None) else daily

        t = table.get(cd) or {}
        n = int(t.get("n") or 0)
        reliable = n >= MIN_STORES
        raw = t.get("raw") if reliable else None
        st = t.get("store_row") or {}
        closure = _num(st.get("CLSBIZ_RT")) if reliable else None

        prev_total = _num((ctx["prev_flpop"].get(cd) or {}).get("TOT_FLPOP_CO"))
        g_flpop = _growth(total, prev_total)
        prev_raw = (prev_table.get(cd) or {}).get("raw")
        g_sales = _growth(raw, prev_raw) if (raw and (prev_table.get(cd) or {}).get("n", 0) >= MIN_STORES) else None
        trends = [g for g in (g_flpop, g_sales) if g is not None]

        idx, est = calibrated_sales(svc, raw, seoul_median) if raw else (None, None)
        rows[cd] = {
            "점포수": n,
            "하루_유동인구": daily,
            "하루_관심_유동인구": interested,
            "점포당_원매출": raw,
            "서울평균_대비_매출지수": idx,
            "점포당_월매출_추정_만원": est,
            "폐업률": closure,
            "점포1곳당_관심고객": (interested / (n + 1)) if interested else None,  # +1 = 내가 들어간 뒤
            "유동인구_증감": g_flpop,
            "매출_증감": g_sales,
            "추세": (sum(trends) / len(trends)) if trends else None,
        }

    def _sorted(key):
        return sorted(v[key] for v in rows.values() if v[key] is not None)

    dist = {
        "수요": _sorted("하루_관심_유동인구"),
        "매출력": _sorted("점포당_원매출"),
        "경쟁": _sorted("점포1곳당_관심고객"),
        "생존": _sorted("폐업률"),
        "추세": _sorted("추세"),
    }
    # 항목별 백분위 → 가중평균(종합값, 모르는 항목은 0.4) → 서울 내 순위로 다시 펼친다
    for m in rows.values():
        parts = _parts(m, dist)
        m["_parts"] = parts
        known = [p for p in parts.values() if p is not None]
        m["_composite"] = sum(WEIGHTS[k] * (p if p is not None else UNKNOWN_VALUE) for k, p in parts.items()) if known else None
    dist["종합"] = sorted(m["_composite"] for m in rows.values() if m["_composite"] is not None)

    out = (rows, dist, seoul_median)
    with _LOCK:
        _METRICS_CACHE[cache_key] = out
    return out


# ---------------------------------------------------------------------------
# 3) 점수 계산
# ---------------------------------------------------------------------------

def _pct(sorted_vals, v):
    """v가 서울 분포에서 어디쯤인지 0(가장 낮음)~1(가장 높음)."""
    n = len(sorted_vals)
    if v is None or n < 2:
        return None
    lo = bisect.bisect_left(sorted_vals, v)
    hi = bisect.bisect_right(sorted_vals, v)
    return ((lo + hi - 1) / 2) / (n - 1)


def _inv(p):
    return None if p is None else 1 - p


def _top(p):
    return "상위 " + str(max(1, round((1 - p) * 100))) + "%"


def grade_of(score):
    for cut, g, label in GRADES:
        if score >= cut:
            return g, label
    return GRADES[-1][1], GRADES[-1][2]


def _fmt_pct(g):
    return ("+" if g >= 0 else "") + str(round(g * 100)) + "%"


def _reasons(m, parts):
    """점수 근거를 쉬운 말로: 강점 최대 2개 + 약점 1개."""
    text = {}
    if m["하루_관심_유동인구"]:
        text["수요"] = "하루 관심 고객 약 " + format(round(m["하루_관심_유동인구"]), ",") + "명"
    if m["서울평균_대비_매출지수"]:
        text["매출력"] = "점포당 매출이 서울 같은 업종 평균의 " + str(m["서울평균_대비_매출지수"]) + "배"
    if m["점포1곳당_관심고객"]:
        text["경쟁"] = "가게 1곳당 관심 고객 약 " + format(round(m["점포1곳당_관심고객"]), ",") + "명 (같은 업종 " + str(m["점포수"]) + "곳)"
    if m["폐업률"] is not None:
        text["생존"] = "이 업종 폐업률 " + str(round(m["폐업률"], 1)) + "%"
    if m["추세"] is not None:
        bits = []
        if m["유동인구_증감"] is not None:
            bits.append("유동인구 " + _fmt_pct(m["유동인구_증감"]))
        if m["매출_증감"] is not None:
            bits.append("점포당 매출 " + _fmt_pct(m["매출_증감"]))
        text["추세"] = "직전 분기 대비 " + ", ".join(bits)

    known = [(k, p) for k, p in parts.items() if p is not None and k in text]
    known.sort(key=lambda kp: kp[1], reverse=True)
    out = []
    for k, p in known[:2]:
        if p >= 0.6:
            out.append("👍 " + k + ": " + text[k] + " — 서울 " + _top(p))
    if known and known[-1][1] <= 0.4:
        k, p = known[-1]
        out.append("⚠️ " + k + ": " + text[k] + " — 서울 하위 " + str(max(1, round(p * 100))) + "%")
    if not out and known:
        k, p = known[0]
        out.append("• " + k + ": " + text[k] + " — 서울 " + _top(p))
    return out


def _parts(m, dist):
    return {
        "수요": _pct(dist["수요"], m["하루_관심_유동인구"]),
        "매출력": _pct(dist["매출력"], m["점포당_원매출"]),
        "경쟁": _pct(dist["경쟁"], m["점포1곳당_관심고객"]),
        "생존": _inv(_pct(dist["생존"], m["폐업률"])),  # 폐업률은 낮을수록 좋다
        "추세": _pct(dist["추세"], m["추세"]),
    }


def _score_row(m, dist):
    parts = m["_parts"]
    comp = m["_composite"]
    rank = _pct(dist["종합"], comp) if comp is not None else None
    score = round(100 * rank, 1) if rank is not None else 50.0
    g, label = grade_of(score)
    missing = [k for k, p in parts.items() if p is None]
    out = {
        "닻_점수": score,
        "등급": g,
        "판정": label,
        "서울_순위": _top(rank) if rank is not None else None,
        "항목별_서울_순위": {k: (_top(p) if p is not None else "데이터 부족(40점으로 계산)") for k, p in parts.items()},
        "항목별_점수": {k: (round(100 * p) if p is not None else None) for k, p in parts.items()},
        "근거": _reasons(m, parts),
        "데이터_부족_항목": missing,
    }
    if len(parts) - len(missing) < MIN_KNOWN_ITEMS:
        out["신뢰도"] = "낮음 - 알 수 있는 항목이 " + str(len(parts) - len(missing)) + "개뿐이라 참고용"
    return out


def _public_metrics(m):
    return {
        "점포수": m["점포수"],
        "하루_유동인구": round(m["하루_유동인구"]) if m["하루_유동인구"] else None,
        "하루_관심_유동인구": round(m["하루_관심_유동인구"]) if m["하루_관심_유동인구"] else None,
        "점포1곳당_관심고객": round(m["점포1곳당_관심고객"]) if m["점포1곳당_관심고객"] else None,
        "서울평균_대비_매출지수": m["서울평균_대비_매출지수"],
        "점포당_월매출_추정_만원": m["점포당_월매출_추정_만원"],
        "폐업률": m["폐업률"],
        "유동인구_증감": round(m["유동인구_증감"], 3) if m["유동인구_증감"] is not None else None,
        "매출_증감": round(m["매출_증감"], 3) if m["매출_증감"] is not None else None,
    }


def score_all_for_svc(svc, target_ages=None, ctx=None):
    """업종 svc의 서울 모든 상권 닻 점수. {상권코드: 점수 결과}"""
    rows, dist, _ = svc_metrics(svc, target_ages, ctx)
    return {cd: dict(_score_row(m, dist), 지표=_public_metrics(m)) for cd, m in rows.items()}


def score_one(trdar_cd, business, target_ages=None):
    """한 상권 × 한 업종의 닻 점수."""
    ctx = get_context()
    if ctx.get("error"):
        return {"error": ctx["error"]}
    svc = resolve_business(business, set(ctx["svc_names"]))
    if not svc:
        return {"error": "'" + str(business) + "' 업종을 찾지 못했습니다.", "선택_가능한_업종": ctx["svc_names"]}
    rows, dist, _ = svc_metrics(svc, target_ages, ctx)
    m = rows.get(str(trdar_cd))
    if not m:
        return {"error": "이 상권의 유동인구 데이터가 없어 닻 점수를 계산할 수 없습니다.", "업종": svc}
    out = _score_row(m, dist)
    out.update({"업종": svc, "지표": _public_metrics(m), "기준_분기": ctx["sales_q"]})
    return out


def score_area(trdar_cd, top_n=8, avoid_n=3):
    """
    한 상권에서 업종별 닻 점수를 매겨 추천 순위와 피할 업종을 돌려준다.
    고객층 특성표가 있는 업종(DEMAND_PROFILE_MAP)만 비교한다.
    """
    ctx = get_context()
    if ctx.get("error"):
        return {"error": ctx["error"]}
    cd = str(trdar_cd)
    if cd not in ctx["flpop"]:
        return {"error": "이 상권의 유동인구 데이터가 없어 닻 점수를 계산할 수 없습니다."}

    ranked = []
    for svc in ctx["svc_names"]:
        if svc not in DEMAND_PROFILE_MAP:
            continue
        rows, dist, _ = svc_metrics(svc, None, ctx)
        m = rows.get(cd)
        if not m:
            continue
        r = _score_row(m, dist)
        r.update({"업종": svc, "지표": _public_metrics(m)})
        ranked.append(r)
    ranked.sort(key=lambda r: r["닻_점수"], reverse=True)
    if not ranked:
        return {"error": "비교할 업종 데이터가 없습니다."}
    return {
        "기준_분기": ctx["sales_q"],
        "추천_업종": ranked[:top_n],
        "피할_업종": ranked[-avoid_n:][::-1] if len(ranked) > top_n else [],
        "비교한_업종_수": len(ranked),
        "점수_계산법": EXPLAIN,
    }


def rent_adjust(score_result, rent_ratio):
    """
    매물의 '(월세+관리비) ÷ 예상 월매출' 비율로 닻 점수를 감점한다.
    rent_ratio: 0.15 = 15%
    """
    if not score_result or score_result.get("error") or rent_ratio is None:
        return score_result
    penalty = 0
    for cap, p in RENT_PENALTY:
        if rent_ratio <= cap:
            penalty = p
            break
    adj = round(max(0, score_result["닻_점수"] - penalty), 1)
    g, label = grade_of(adj)
    out = dict(score_result)
    out.update({
        "자리_점수(매물_반영_전)": score_result["닻_점수"],
        "닻_점수": adj, "등급": g, "판정": label,
        "임대료_감점": penalty,
        "임대료_매출_비율": str(round(rent_ratio * 100, 1)) + "%",
    })
    if penalty:
        out["근거"] = list(out.get("근거", [])) + [
            "⚠️ 임대료: 월세+관리비가 예상 매출의 " + str(round(rent_ratio * 100)) + "% (적정선 10~15%) — " + str(penalty) + "점 감점"]
    return out


EXPLAIN = (
    "닻 점수(0~100) = 서울에서 같은 업종을 하는 상권 중 종합 순위. 80점이면 상위 20%. "
    "종합은 수요 30% + 매출력 25% + 경쟁 15% + 생존 15% + 추세 15%(각각 서울 대비 순위)이고, "
    "데이터가 없는 항목은 보수적으로 40점으로 계산. 등급: A 80점 이상(상위 20%), B 60~79, C 40~59, D 40 미만. "
    "매물 월세를 알면 임대료가 예상 매출의 15%를 넘을 때부터 감점."
)
