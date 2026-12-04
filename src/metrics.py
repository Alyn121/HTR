"""
Metrics Calculator cho OCR chữ viết tay tiếng Việt.

Metrics:
  - CER            Character Error Rate (mức ký tự, có dấu)
  - CER_no_diac    CER sau khi bỏ dấu → tách lỗi "sai chữ" khỏi lỗi "sai dấu"
  - WER            Word Error Rate, tokenize = ÂM TIẾT (whitespace split), xem NOTE
  - NED            Normalized Edit Distance = dist / max(len(ref), len(hyp))  (ICDAR-style)
  - Exact Match
  - Edit ops       số substitution / insertion / deletion ở cả mức ký tự và mức từ
  - Failure mode   ok / empty / refusal / hallucination / truncation / api_error
  - Latency        p50 / p95 / p99, throughput
  - Tokens + cost  quy đổi USD theo bảng giá trong config

NOTE — tokenize tiếng Việt cho WER:
    Tiếng Việt viết rời từng âm tiết ("học sinh" = 2 token khi split theo space).
    Pipeline này CHỐT ở mức ÂM TIẾT (syllable-level, whitespace split) vì:
      1. Không cần word segmenter → không phụ thuộc model tách từ (underthesea/VnCoreNLP),
         nên số đo tái lập được và so sánh được giữa các paper.
      2. Ground truth OCR không có nhãn ranh giới từ ghép.
    Hệ quả: WER ở đây = Syllable Error Rate, và sẽ THẤP HƠN WER mức từ ghép.
    Khi trích dẫn kết quả, phải ghi rõ "syllable-level WER".

NOTE — corpus vs macro:
    `*_mean` = trung bình CER từng sample (macro) → sample ngắn có trọng số lớn bất thường.
    `*_corpus` = tổng edit distance / tổng độ dài ref (micro) → số chuẩn để báo cáo.
    Report in cả hai.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from dataclasses import dataclass, field, fields
from typing import Callable, Iterable, Optional, Sequence

from jiwer import process_characters, process_words

# --- Ngưỡng phân loại failure mode -------------------------------------------
# ponytail: heuristic ngưỡng cố định, đủ để phân loại thô. Nếu cần chính xác hơn
# thì gán nhãn tay trên ~50 sample rồi tune lại 3 hằng số này.
HALLUCINATION_LEN_RATIO = 1.5   # pred dài hơn ref 50% + CER cao → model tự bịa
TRUNCATION_LEN_RATIO = 0.6      # pred ngắn hơn 40% so với ref → bị cắt
HIGH_CER = 0.5

REFUSAL_PATTERNS = re.compile(
    r"(tôi không thể|không thể đọc|không nhận diện|xin lỗi|không (?:có|chứa) (?:nội dung|chữ)|"
    r"phiếu trắng|blank (?:answer|sheet|page)|"
    r"i (?:can'?t|cannot|am unable)|unable to|sorry,? i)",
    re.IGNORECASE,
)

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


# ============================================================================
# Normalization
# ============================================================================

def normalize_text(text: str) -> str:
    """NFC + trim + collapse whitespace + lowercase. Giữ nguyên dấu thanh."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


# --- Quy đổi cách viết tương đương (CER "eq") --------------------------------
# Cùng một công thức/chữ có nhiều cách viết đúng ngang nhau (`2.15` ≡ `2 \cdot 15`,
# `\rightarrow` ≡ `->`, "hoá" ≡ "hóa"). CER thô phạt những khác biệt này như lỗi đọc,
# nên báo thêm CER-eq: áp CÙNG một phép quy đổi cho cả nhãn lẫn dự đoán (đối xứng),
# chỉ gộp các cách viết tương đương, KHÔNG sửa/che lỗi đọc thật (bar≠hat, số sai vẫn sai).
_TONE_OLD_TO_NEW = {  # kiểu cũ (hoà, thuý) → kiểu mới (hòa, thúy); cả hai đều đúng chính tả
    "oá": "óa", "oà": "òa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "uý": "úy", "uỳ": "ùy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_TONE_RE = re.compile("|".join(map(re.escape, _TONE_OLD_TO_NEW)))
_ARROWS = re.compile(r"\\(?:long)?(?:right|Right|leftright|Leftright)arrow|\\to\b|\\implies|->|=>|→|⇒")
_MUL = re.compile(r"\\(?:cdot|times)\b|[×·∙*]")
_SYMBOLS = {
    r"\\leq?\b": "≤", r"\\geq?\b": "≥", r"\\neq?\b": "≠", r"\\approx\b": "≈",
    r"\\(?:ldots|cdots|dots)\b": "...", r"\\(?:left|right|big|Big|bigg|Bigg)\b": "",
    r"\\[,;:! ]": "", r"\\q?quad\b": " ", "~": " ", "−": "-",
}
_SYMBOLS_RE = [(re.compile(k), v) for k, v in _SYMBOLS.items()]
_OPS_SPACE = re.compile(r"\s*([=+\-*/^_()\[\]<>≤≥≠≈|&,;:])\s*")


def equivalence_key(text: str) -> str:
    """normalize_text + quy đổi các cách viết tương đương. Xem chú thích phía trên."""
    t = normalize_text(text)
    # nhãn ghi "[không đọc được]" ở chỗ người chấm cũng không đọc nổi — model không thể khớp nên bỏ
    t = t.replace("[không đọc được]", "").replace("$", "")
    t = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", t)
    t = _ARROWS.sub("⇒", t)
    for pat, rep in _SYMBOLS_RE:
        t = pat.sub(rep, t)
    # dấu nhân: \cdot / \times / × / * và chữ x, dấu chấm GIỮA HAI SỐ (quy ước nhãn: `2.15` = 2·15)
    t = _MUL.sub("*", t)
    t = re.sub(r"(?<=[\d)}\]])\s*[x.]\s*(?=[\d(\\])", "*", t)
    # chỉ số/số mũ một ký tự: x_{1} → x_1 ; ngoặc nhọn còn lại chỉ để nhóm nên bỏ
    t = re.sub(r"([_^])\{(\w)\}", r"\1\2", t).replace("{", "").replace("}", "")
    t = _TONE_RE.sub(lambda m: _TONE_OLD_TO_NEW[m.group(0)], t)
    return _OPS_SPACE.sub(r"\1", re.sub(r"\s+", " ", t)).strip()


def strip_diacritics(text: str) -> str:
    """Bỏ toàn bộ dấu thanh + dấu phụ tiếng Việt (ă â ê ô ơ ư đ → a a e o o u d)."""
    nfd = unicodedata.normalize("NFD", text)
    base = "".join(c for c in nfd if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", base).replace("đ", "d").replace("Đ", "D")


def tokenize_syllables(text: str) -> list[str]:
    """Tokenize mức âm tiết: bỏ dấu câu rồi split whitespace. Xem NOTE đầu file."""
    return _PUNCT.sub(" ", text).split()


# ============================================================================
# Per-sample metrics
# ============================================================================

@dataclass
class SampleMetrics:
    sample_id: str
    model_name: str

    # Accuracy
    cer: float
    cer_no_diacritics: float
    diacritic_error_share: float   # phần lỗi CER do riêng dấu, 0..1
    wer: float                     # syllable-level
    ned: float                     # normalized edit distance
    exact_match: bool

    # Edit ops (để biết model thiên về bịa thêm hay bỏ sót)
    char_sub: int
    char_ins: int
    char_del: int
    char_ref_len: int
    char_hyp_len: int
    word_sub: int
    word_ins: int
    word_del: int
    word_ref_len: int

    failure_mode: str

    # Cost / speed
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0       # gồm cả thought_tokens (đều tính giá output)
    thought_tokens: int = 0
    cost_usd: float = 0.0

    # Thuộc tính ảnh, dùng để slice robustness
    variant: str = "original"      # "original" hoặc tên degradation
    quality: dict = field(default_factory=dict)
    content_type: str = ""         # thể loại nội dung (từ classify_content_type)

    # CER sau quy đổi cách viết tương đương (equivalence_key); cer_eq = char_eq_dist / char_eq_ref_len
    cer_eq: float = 0.0
    char_eq_dist: int = 0
    char_eq_ref_len: int = 0


def _classify_failure(pred: str, ref: str, cer: float, error: Optional[str]) -> str:
    if error:
        return "api_error"
    if not pred.strip():
        return "empty"
    if len(pred) < 200 and REFUSAL_PATTERNS.search(pred):
        return "refusal"
    if not ref:
        return "ok"
    ratio = len(pred) / len(ref)
    if ratio > HALLUCINATION_LEN_RATIO and cer > HIGH_CER:
        return "hallucination"
    if ratio < TRUNCATION_LEN_RATIO:
        return "truncation"
    return "ok"


def calculate_sample_metrics(
    sample_id: str,
    model_name: str,
    prediction: str,
    ground_truth: str,
    *,
    latency_ms: float = 0.0,
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    thought_tokens: int = 0,
    cost_usd: float = 0.0,
    error: Optional[str] = None,
    variant: str = "original",
    quality: Optional[dict] = None,
    content_type: str = "",
) -> SampleMetrics:
    pred = normalize_text(prediction)
    ref = normalize_text(ground_truth)

    if not ref:
        # Ref rỗng → không tính được error rate; đánh dấu để loại khỏi aggregate.
        return SampleMetrics(
            sample_id=sample_id, model_name=model_name,
            cer=0.0, cer_no_diacritics=0.0, diacritic_error_share=0.0,
            wer=0.0, ned=0.0, exact_match=not pred,
            char_sub=0, char_ins=len(pred), char_del=0,
            char_ref_len=0, char_hyp_len=len(pred),
            word_sub=0, word_ins=len(tokenize_syllables(pred)), word_del=0, word_ref_len=0,
            failure_mode="empty_reference",
            latency_ms=latency_ms, prompt_tokens=prompt_tokens,
            output_tokens=output_tokens, thought_tokens=thought_tokens,
            cost_usd=cost_usd, variant=variant, quality=quality or {},
            content_type=content_type,
        )

    c = process_characters(ref, pred)
    dist = c.substitutions + c.insertions + c.deletions
    cer = dist / len(ref)

    ref_eq, pred_eq = equivalence_key(ground_truth), equivalence_key(prediction)
    if ref_eq:
        ce = process_characters(ref_eq, pred_eq)
        eq_dist = ce.substitutions + ce.insertions + ce.deletions
    else:
        eq_dist = len(pred_eq)
    ned = dist / max(len(ref), len(pred), 1)

    # CER sau khi bỏ dấu: nếu thấp hơn hẳn CER thường → lỗi chủ yếu là lỗi DẤU.
    ref_nd, pred_nd = strip_diacritics(ref), strip_diacritics(pred)
    c_nd = process_characters(ref_nd, pred_nd) if ref_nd else None
    cer_nd = (
        (c_nd.substitutions + c_nd.insertions + c_nd.deletions) / len(ref_nd)
        if c_nd else 0.0
    )
    diac_share = max(0.0, (cer - cer_nd) / cer) if cer > 0 else 0.0

    ref_w = tokenize_syllables(ref)
    hyp_w = tokenize_syllables(pred)
    if ref_w:
        w = process_words([" ".join(ref_w)], [" ".join(hyp_w) or " "])
        wer, w_sub, w_ins, w_del = w.wer, w.substitutions, w.insertions, w.deletions
    else:
        wer, w_sub, w_ins, w_del = 0.0, 0, len(hyp_w), 0

    return SampleMetrics(
        sample_id=sample_id,
        model_name=model_name,
        cer=cer,
        cer_no_diacritics=cer_nd,
        diacritic_error_share=diac_share,
        wer=wer,
        ned=ned,
        exact_match=pred == ref,
        char_sub=c.substitutions, char_ins=c.insertions, char_del=c.deletions,
        char_ref_len=len(ref), char_hyp_len=len(pred),
        word_sub=w_sub, word_ins=w_ins, word_del=w_del, word_ref_len=len(ref_w),
        failure_mode=_classify_failure(pred, ref, cer, error),
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        thought_tokens=thought_tokens,
        cost_usd=cost_usd,
        variant=variant,
        quality=quality or {},
        content_type=content_type,
        cer_eq=eq_dist / max(len(ref_eq), 1),
        char_eq_dist=eq_dist,
        char_eq_ref_len=len(ref_eq),
    )


# ============================================================================
# Cost
# ============================================================================

def estimate_cost(
    model_name: str,
    prompt_tokens: int,
    output_tokens: int,
    pricing: dict,
) -> float:
    """USD cho 1 request. `pricing` = {model: {input: usd_per_1M, output: usd_per_1M}}."""
    p = pricing.get(model_name) or pricing.get("default") or {}
    return (
        prompt_tokens / 1_000_000 * float(p.get("input", 0.0))
        + output_tokens / 1_000_000 * float(p.get("output", 0.0))
    )


def base_model_name(name: str) -> str:
    """
    Bỏ hậu tố biến thể pipeline ("gemini-x+linechunk" → "gemini-x") để tra đúng bảng giá.

    Không có hàm này thì model ảo rơi vào `pricing.default` (0.30/2.50) thay vì giá thật
    (0.10/0.40) — đội chi phí báo cáo lên 3–6 lần.
    """
    return name.split("+", 1)[0]


# ============================================================================
# Aggregate
# ============================================================================

@dataclass
class AggregateMetrics:
    model_name: str
    num_samples: int
    num_errors: int

    # Accuracy — corpus (micro) là số chuẩn để báo cáo
    cer_corpus: float
    cer_mean: float
    cer_median: float
    cer_std: float
    cer_p90: float
    cer_max: float
    cer_no_diacritics_corpus: float
    diacritic_error_share: float    # (cer_corpus - cer_nd_corpus) / cer_corpus
    cer_eq_corpus: float            # CER sau quy đổi cách viết tương đương (equivalence_key)
    cer_eq_median: float

    wer_corpus: float
    wer_mean: float
    wer_median: float
    wer_std: float

    ned_mean: float
    accuracy_1_ned: float           # 1 - NED, cách báo cáo của ICDAR/CCPD

    exact_match_rate: float

    # Error profile
    char_sub: int
    char_ins: int
    char_del: int
    failure_modes: dict             # {mode: count}

    # Speed
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    wall_seconds: float
    throughput_rpm: float           # request/phút thực tế (gồm cả thời gian chờ rate limit)
    chars_per_second: float         # ký tự output / giây (chỉ tính latency, không tính chờ)

    # Cost
    prompt_tokens: int
    output_tokens: int
    thought_tokens: int
    thinking_share: float           # thought / output — phần token thinking trong tiền output
    tokens_per_sample: float
    cost_usd: float
    cost_per_1k_samples: float


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def calculate_aggregate_metrics(
    sample_metrics: list[SampleMetrics],
    model_name: str,
    num_errors: int = 0,
    wall_seconds: float = 0.0,
) -> AggregateMetrics:
    scored = [m for m in sample_metrics if m.failure_mode != "empty_reference"]

    if not scored:
        zeros = {f.name: 0 for f in fields(AggregateMetrics)}
        zeros.update(model_name=model_name, num_samples=0, num_errors=num_errors,
                     failure_modes={}, wall_seconds=wall_seconds)
        return AggregateMetrics(**zeros)

    cers = [m.cer for m in scored]
    wers = [m.wer for m in scored]
    neds = [m.ned for m in scored]
    lats = [m.latency_ms for m in scored if m.latency_ms > 0]

    ref_chars = sum(m.char_ref_len for m in scored) or 1
    ref_words = sum(m.word_ref_len for m in scored) or 1
    char_dist = sum(m.char_sub + m.char_ins + m.char_del for m in scored)
    word_dist = sum(m.word_sub + m.word_ins + m.word_del for m in scored)

    # CER-no-diacritics ở mức corpus: xấp xỉ bằng tổng có trọng số theo độ dài ref.
    cer_nd_corpus = sum(m.cer_no_diacritics * m.char_ref_len for m in scored) / ref_chars
    cer_corpus = char_dist / ref_chars

    modes: dict[str, int] = {}
    for m in sample_metrics:
        modes[m.failure_mode] = modes.get(m.failure_mode, 0) + 1

    out_chars = sum(m.char_hyp_len for m in scored)
    lat_total_s = sum(lats) / 1000 if lats else 0.0
    p_tok = sum(m.prompt_tokens for m in scored)
    o_tok = sum(m.output_tokens for m in scored)
    t_tok = sum(m.thought_tokens for m in scored)
    cost = sum(m.cost_usd for m in scored)

    return AggregateMetrics(
        model_name=model_name,
        num_samples=len(scored),
        num_errors=num_errors,
        cer_corpus=cer_corpus,
        cer_mean=statistics.mean(cers),
        cer_median=statistics.median(cers),
        cer_std=statistics.stdev(cers) if len(cers) > 1 else 0.0,
        cer_p90=_pct(cers, 0.90),
        cer_max=max(cers),
        cer_no_diacritics_corpus=cer_nd_corpus,
        diacritic_error_share=(
            max(0.0, (cer_corpus - cer_nd_corpus) / cer_corpus) if cer_corpus > 0 else 0.0
        ),
        cer_eq_corpus=sum(m.char_eq_dist for m in scored) / (sum(m.char_eq_ref_len for m in scored) or 1),
        cer_eq_median=statistics.median([m.cer_eq for m in scored]),
        wer_corpus=word_dist / ref_words,
        wer_mean=statistics.mean(wers),
        wer_median=statistics.median(wers),
        wer_std=statistics.stdev(wers) if len(wers) > 1 else 0.0,
        ned_mean=statistics.mean(neds),
        accuracy_1_ned=1.0 - statistics.mean(neds),
        exact_match_rate=sum(m.exact_match for m in scored) / len(scored),
        char_sub=sum(m.char_sub for m in scored),
        char_ins=sum(m.char_ins for m in scored),
        char_del=sum(m.char_del for m in scored),
        failure_modes=modes,
        latency_mean_ms=statistics.mean(lats) if lats else 0.0,
        latency_p50_ms=statistics.median(lats) if lats else 0.0,
        latency_p95_ms=_pct(lats, 0.95),
        latency_p99_ms=_pct(lats, 0.99),
        wall_seconds=wall_seconds,
        throughput_rpm=(len(scored) / wall_seconds * 60) if wall_seconds > 0 else 0.0,
        chars_per_second=(out_chars / lat_total_s) if lat_total_s > 0 else 0.0,
        prompt_tokens=p_tok,
        output_tokens=o_tok,
        thought_tokens=t_tok,
        thinking_share=(t_tok / o_tok) if o_tok else 0.0,
        tokens_per_sample=(p_tok + o_tok) / len(scored),
        cost_usd=cost,
        cost_per_1k_samples=cost / len(scored) * 1000,
    )


# ============================================================================
# Slicing — "case nào mạnh, case nào yếu"
# ============================================================================

def quantile_buckets(
    values: Sequence[float],
    labels: Sequence[str] = ("low", "mid", "high"),
) -> Callable[[float], str]:
    """Trả hàm gán bucket theo phân vị của chính dataset (tránh hardcode ngưỡng)."""
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return lambda v: labels[0]
    n = len(labels)
    edges = [_pct(clean, i / n) for i in range(1, n)]

    def assign(v: float) -> str:
        if v is None:
            return "unknown"
        for i, e in enumerate(edges):
            if v <= e:
                return labels[i]
        return labels[-1]

    return assign


def slice_metrics(
    sample_metrics: Iterable[SampleMetrics],
    key: Callable[[SampleMetrics], str],
) -> dict[str, dict]:
    """
    Gom sample theo `key` rồi tính CER/WER/EM corpus cho từng nhóm.
    Dùng để trả lời "model mạnh ở case nào, yếu ở case nào".
    """
    groups: dict[str, list[SampleMetrics]] = {}
    for m in sample_metrics:
        if m.failure_mode == "empty_reference":
            continue
        groups.setdefault(key(m), []).append(m)

    out = {}
    for name, ms in sorted(groups.items()):
        ref_c = sum(m.char_ref_len for m in ms) or 1
        ref_w = sum(m.word_ref_len for m in ms) or 1
        out[name] = {
            "n": len(ms),
            "cer": sum(m.char_sub + m.char_ins + m.char_del for m in ms) / ref_c,
            "cer_eq": sum(m.char_eq_dist for m in ms) / (sum(m.char_eq_ref_len for m in ms) or 1),
            "wer": sum(m.word_sub + m.word_ins + m.word_del for m in ms) / ref_w,
            "exact_match": sum(m.exact_match for m in ms) / len(ms),
            "latency_ms": statistics.median([m.latency_ms for m in ms]),
        }
    return out


def length_bucket(m: SampleMetrics) -> str:
    """Bucket theo độ dài ground truth (ký tự)."""
    n = m.char_ref_len
    if n < 30:
        return "1. 0-30 ký tự"
    if n < 80:
        return "2. 30-80"
    if n < 200:
        return "3. 80-200"
    return "4. 200+"


IMAGE_ATTRS = (
    ("sharpness", "Độ nét (blur)"),
    ("brightness", "Độ sáng"),
    ("contrast", "Tương phản"),
    ("pixels", "Độ phân giải"),
)


def build_analysis(sample_metrics: list[SampleMetrics]) -> dict[str, dict]:
    """Toàn bộ slice dùng cho phần strength/weakness của report."""
    scored = [m for m in sample_metrics if m.failure_mode != "empty_reference"]
    analysis = {
        "Theo độ dài text": slice_metrics(scored, length_bucket),
    }
    if len({m.variant for m in scored}) > 1:
        analysis["Theo variant ảnh (robustness)"] = slice_metrics(scored, lambda m: m.variant)

    # Slice theo thuộc tính ảnh; ngưỡng lấy từ phân vị của chính dataset
    for attr, label in IMAGE_ATTRS:
        subset = [m for m in scored if m.quality.get(attr) is not None]
        if len(subset) < 6:
            continue
        assign = quantile_buckets([m.quality[attr] for m in subset])
        analysis[label] = slice_metrics(
            subset, lambda m, a=attr, f=assign: f(m.quality[a])
        )

    # Slice theo thể loại nội dung (nếu có)
    typed = [m for m in scored if m.content_type]
    if typed:
        analysis["Theo thể loại nội dung"] = slice_metrics(
            typed, lambda m: m.content_type
        )

    return analysis


# ============================================================================

def compute_cer(prediction: str, ground_truth: str) -> float:
    """Shortcut chỉ trả CER (dùng cho debug nhanh)."""
    ref = normalize_text(ground_truth)
    if not ref:
        return 0.0 if not normalize_text(prediction) else 1.0
    c = process_characters(ref, normalize_text(prediction))
    return (c.substitutions + c.insertions + c.deletions) / len(ref)


def _self_check():
    """Chạy: python -m src.metrics"""
    assert compute_cer("cá", "ca") > 0

    m = calculate_sample_metrics("s1", "m", "toi di hoc", "tôi đi học")
    assert m.cer > 0 and m.cer_no_diacritics == 0.0, m
    assert m.diacritic_error_share == 1.0, m.diacritic_error_share  # 100% lỗi là lỗi dấu
    assert not m.exact_match

    perfect = calculate_sample_metrics("s2", "m", "Tôi đi học.", "tôi đi học.")
    assert perfect.cer == 0 and perfect.wer == 0 and perfect.exact_match
    assert perfect.ned == 0 and perfect.diacritic_error_share == 0

    # WER âm tiết: "học sinh" -> "hoc sinh" = 1/2 token sai
    w = calculate_sample_metrics("s3", "m", "hoc sinh", "học sinh")
    assert abs(w.wer - 0.5) < 1e-9, w.wer

    # NED chuẩn hoá theo max(len) nên luôn <= 1 dù model bịa dài; CER thì có thể > 1
    hall = calculate_sample_metrics("s4", "m", "a" * 100, "abc")
    assert hall.ned <= 1.0 and hall.cer > 1.0
    assert hall.failure_mode == "hallucination", hall.failure_mode

    assert calculate_sample_metrics("s5", "m", "", "abc").failure_mode == "empty"
    assert calculate_sample_metrics(
        "s6", "m", "Tôi không thể đọc ảnh này.", "abc"
    ).failure_mode == "refusal"

    # Aggregate: corpus CER phải khác macro mean khi độ dài lệch nhau
    short = calculate_sample_metrics("a", "m", "x", "y")                    # cer 1.0, ref 1
    long_ = calculate_sample_metrics("b", "m", "a" * 99 + "b", "a" * 100)   # cer 0.01, ref 100
    agg = calculate_aggregate_metrics([short, long_], "m", wall_seconds=10)
    assert abs(agg.cer_mean - 0.505) < 1e-6, agg.cer_mean
    assert abs(agg.cer_corpus - 2 / 101) < 1e-6, agg.cer_corpus
    assert abs(agg.throughput_rpm - 12.0) < 1e-6, agg.throughput_rpm
    assert abs(agg.accuracy_1_ned - (1 - agg.ned_mean)) < 1e-12

    # Cost
    assert abs(estimate_cost("m", 1_000_000, 0, {"m": {"input": 0.3, "output": 2.5}}) - 0.3) < 1e-9
    assert estimate_cost("unknown", 1_000_000, 0, {"default": {"input": 1.0}}) == 1.0

    # Slicing
    sl = slice_metrics([short, long_], length_bucket)
    assert sl["1. 0-30 ký tự"]["n"] == 1 and sl["3. 80-200"]["n"] == 1, sl

    # CER-eq: gộp cách viết tương đương nhưng KHÔNG che lỗi đọc thật
    same = [
        ("2.15", r"2 \cdot 15"), (r"$a \rightarrow b$", "a -> b"), (r"\Rightarrow", "=>"),
        ("số hoá", "số hóa"), ("thuý", "thúy"), (r"x_{1}", "x_1"), (r"\text{khối}", "khối"),
        (r"\frac{1}{4}\left[(10-30)\right]", r"\frac{1}{4} [ (10 - 30) ]"), ("3 x 5", r"3 \times 5"),
        (r"a \quad b", "a b"), ("ta [không đọc được] xong", "ta xong"),
    ]
    for a, b_ in same:
        assert equivalence_key(a) == equivalence_key(b_), (a, b_, equivalence_key(a), equivalence_key(b_))
    for a, b_ in [(r"\bar{t}", r"\hat{t}"), ("2.15", "2.16"), ("22,4", "224"), ("hóa", "hoa"), (r"\sqrt{5}", r"\sqrt{6}")]:
        assert equivalence_key(a) != equivalence_key(b_), (a, b_)
    e = calculate_sample_metrics("s7", "m", r"3 \cdot 15 -> x", "3.15 => x")
    assert e.cer > 0 and e.cer_eq == 0, (e.cer, e.cer_eq)
    assert calculate_sample_metrics(
        "s8", "m", "Ảnh không chứa nội dung viết tay.", "Câu 11:"
    ).failure_mode == "refusal"
    agg_eq = calculate_aggregate_metrics([e], "m")
    assert agg_eq.cer_eq_corpus == 0 and agg_eq.cer_corpus > 0

    b = quantile_buckets([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert b(1) == "low" and b(9) == "high"

    print("metrics.py: all checks passed")


if __name__ == "__main__":
    _self_check()
