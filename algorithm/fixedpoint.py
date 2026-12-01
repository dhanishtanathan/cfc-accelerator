"""
fixedpoint.py — Phase 2: the fixed-point arithmetic contract.

This module is *the* specification the RTL must reproduce bit-for-bit. Every
operation here is integer-exact and is mirrored by the Verilog in rtl/src.
Nothing about the datapath may change here without changing the RTL, and
vice-versa (CLAUDE.md working rule: the fixed-point spec is written down and not
changed silently).

Number format
-------------
All operands share one signed fixed-point format Q(I).(F) in a W-bit word:
    W = 1 (sign) + I (integer) + F (fraction),   value = int_code / 2**F
Saturating on assignment to the word width.

Per-timestep cell (default-mode CfC, backbone-free, ts == 1 for this dataset)
    xin  = concat(x_t, h_prev)                       # W-bit each
    ff1  = TANH( mac(W1, xin, b1) )                  # tanh gate 1
    ff2  = TANH( mac(W2, xin, b2) )                  # tanh gate 2
    ta   = mac(Wa, xin, ba)
    tb   = mac(Wb, xin, bb)
    ti   = SIGMOID( sat( ta + tb ) )                 # ts==1 -> ta*ts + tb = ta+tb
    h_new = requant( (ff1<<F) + ti*(ff2-ff1) )       # M2 single-multiply blend
                                                     # == ff1*(1-ti) + ti*ff2
Readout:  logit = mac(Wo, h_final, bo)

MAC: products accumulate at 2F fractional bits in a wide accumulator; bias is
left-shifted by F to align; the result is round-shifted back to F bits and
saturated to the word width.

TANH / SIGMOID have two selectable implementations (design knob #2):
  * "lut" — table addressed by the saturated pre-activation over [-8, 8].
  * "pwl" — shift-and-add piecewise-linear (hard-tanh / hard-sigmoid), no table.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

NL_INMAX_LOG2 = 3            # nonlinearity input saturates at +/-2**3 = +/-8
NL_INMAX = float(1 << NL_INMAX_LOG2)  # tanh/sigmoid are flat beyond +/-8


# ---------------------------------------------------------------------------
# Design points (cap 6 — CLAUDE.md section 5 amendment 2026-08-04). Spans the
# full precision x nonlinearity cross at 4/8 bits plus the 16-bit anchors:
#   precision  16b -> 8b -> 4b     and     nonlinearity  LUT <-> PWL
# ---------------------------------------------------------------------------
def DESIGN_POINTS():
    from dataclasses import replace  # noqa
    return [
        FxpConfig(name="dp1_16b_lut", W=16, F=10, nonlin="lut", lut_bits=8),  # Q5.10, anchor
        FxpConfig(name="dp2_8b_lut",  W=8,  F=4,  nonlin="lut", lut_bits=6),  # Q3.4
        FxpConfig(name="dp3_8b_pwl",  W=8,  F=4,  nonlin="pwl"),              # Q3.4, cheap NL
        FxpConfig(name="dp4_4b_pwl",  W=4,  F=2,  nonlin="pwl"),              # Q1.2, aggressive
        FxpConfig(name="dp5_4b_lut",  W=4,  F=2,  nonlin="lut", lut_bits=4),  # Q1.2 (R5-3)
        FxpConfig(name="dp6_16b_pwl", W=16, F=10, nonlin="pwl"),              # Q5.10 (R5-3)
    ]


# ---------------------------------------------------------------------------
# M1 / R5-1: log-domain Δt operand. 5-bit code {k[2:0], m1, m0} encodes
#   Δt = m0*2^-k + m1*2^-(k+1),  k in 0..7.
# ts_scale applies ta*Δt as two arithmetic (floor) shifts on the integer code —
# multiplier-free, mirrored exactly by `ts_scale` in rtl/src/cfc_cell.v.
# TS_ONE (k=0, m0=1) encodes Δt = 1.0 exactly: ta >> 0 == ta, so the default
# reproduces the frozen uniform-sampling behavior bit-for-bit.
# ---------------------------------------------------------------------------
TS_ONE = 0b00001


def ts_decode(code):
    """Real Δt value of a 5-bit log-domain code (scalar or array)."""
    code = np.asarray(code)
    k = (code >> 2) & 7
    return (code & 1) * np.power(2.0, -k.astype(float)) \
        + ((code >> 1) & 1) * np.power(2.0, -(k.astype(float) + 1))


def ts_encode(dt):
    """Nearest 5-bit code for real Δt (scalar or array), by exhaustive search."""
    codes = np.arange(32)
    vals = ts_decode(codes)                       # 32 representable values
    dt = np.asarray(dt, dtype=np.float64)
    err = np.abs(vals[None, ...] - dt[..., None])
    return codes[np.argmin(err, axis=-1)]


def ts_scale(a, code):
    """Integer ta*Δt: two arithmetic shift-adds (floor), no multiplier.
    `a` int array; `code` scalar or broadcastable int array."""
    a = np.asarray(a, dtype=np.int64)
    code = np.asarray(code, dtype=np.int64)
    k = (code >> 2) & 7
    out = np.where(code & 1, a >> k, 0) + np.where(code & 2, a >> (k + 1), 0)
    return out.astype(np.int64)


@dataclass(frozen=True)
class FxpConfig:
    name: str
    W: int              # total word bits (signed)
    F: int              # fractional bits
    nonlin: str         # "lut" or "pwl"
    lut_bits: int = 8   # LUT address bits (LUT variants only) -> 2**lut_bits entries

    @property
    def I(self):        # integer bits (excl. sign)
        return self.W - 1 - self.F

    @property
    def qmax(self):
        return (1 << (self.W - 1)) - 1

    @property
    def qmin(self):
        return -(1 << (self.W - 1))


# ---------------------------------------------------------------------------
# quantize / dequantize
# ---------------------------------------------------------------------------
def to_fixed(x, cfg: FxpConfig):
    q = np.round(np.asarray(x, dtype=np.float64) * (1 << cfg.F))
    return np.clip(q, cfg.qmin, cfg.qmax).astype(np.int64)


def from_fixed(q, cfg: FxpConfig):
    return np.asarray(q, dtype=np.float64) / (1 << cfg.F)


def _sat(q, cfg: FxpConfig):
    return np.clip(q, cfg.qmin, cfg.qmax).astype(np.int64)


def _round_shift(acc, f):
    """Arithmetic round-shift right by f bits (round half up), integer-exact."""
    return (acc + (1 << (f - 1))) >> f


# ---------------------------------------------------------------------------
# R5-7 saturation instrumentation. Observation only: the counters never change
# a computed value, so the fixed-point contract (and the RTL) is untouched and
# no PPA/power number is invalidated. Off (None) unless sat_stats_begin() ran.
# For PWL nonlinearities "clipped" means the input landed in the flat/clamped
# region; for LUT it means the input exceeded the [-8, 8) table range.
# ---------------------------------------------------------------------------
SAT_STATS = None


def sat_stats_begin():
    global SAT_STATS
    SAT_STATS = {}
    return SAT_STATS


def sat_stats_end():
    global SAT_STATS
    s = SAT_STATS
    SAT_STATS = None
    return s


def _sat_count(site, vals, lo, hi):
    if SAT_STATS is not None:
        v = np.asarray(vals)
        d = SAT_STATS.setdefault(site, {"total": 0, "clipped": 0})
        d["total"] += int(v.size)
        d["clipped"] += int(np.count_nonzero((v < lo) | (v > hi)))


def _sat_hist(site, vals):
    if SAT_STATS is not None:
        h = SAT_STATS.setdefault(site, {})
        v, c = np.unique(np.asarray(vals), return_counts=True)
        for vi, ci in zip(v.tolist(), c.tolist()):
            h[str(vi)] = h.get(str(vi), 0) + int(ci)


# ---------------------------------------------------------------------------
# integer MAC:  W_int[out,in] @ x_int[in] + b_int[out]  ->  Q(I.F), saturated
# ---------------------------------------------------------------------------
def mac(W_int, x_int, b_int, cfg: FxpConfig):
    acc = W_int.astype(np.int64) @ x_int.astype(np.int64)   # at 2F frac
    acc = acc + (b_int.astype(np.int64) << cfg.F)           # align bias to 2F
    pre = _round_shift(acc, cfg.F)                          # back to F frac
    _sat_count("mac", pre, cfg.qmin, cfg.qmax)
    return _sat(pre, cfg)


# ---------------------------------------------------------------------------
# Nonlinearities (integer in -> integer out, both Q(I.F))
# ---------------------------------------------------------------------------
def _lut_shift(cfg: FxpConfig):
    """Right-shift that maps a clamped pre-activation to a lut_bits address.

    Input range is [-2**(F+3), 2**(F+3)) = [-8, 8) in real units -> width
    2**(F+4). Dividing that into 2**lut_bits bins is a right shift by:
        shift = (F + NL_INMAX_LOG2 + 1) - lut_bits
    Requires shift >= 0, i.e. lut_bits <= F + 4.  (Pure shift/clamp: HW-native.)
    """
    return (cfg.F + NL_INMAX_LOG2 + 1) - cfg.lut_bits


def build_lut(fn, cfg: FxpConfig):
    """Table of 2**lut_bits entries; entry a = fn at the bin's left-edge input."""
    n = 1 << cfg.lut_bits
    shift = _lut_shift(cfg)
    inmax_code = 1 << (cfg.F + NL_INMAX_LOG2)
    a = np.arange(n, dtype=np.int64)
    input_code = (a << shift) - inmax_code           # left edge of each bin
    return to_fixed(fn(input_code / (1 << cfg.F)), cfg)


def _lut_addr(pre_int, cfg: FxpConfig):
    shift = _lut_shift(cfg)
    inmax_code = 1 << (cfg.F + NL_INMAX_LOG2)
    p = np.clip(pre_int, -inmax_code, inmax_code - 1)
    return ((p + inmax_code) >> shift).astype(np.int64)


def apply_tanh(pre_int, cfg: FxpConfig, luts):
    if cfg.nonlin == "lut":
        inmax_code = 1 << (cfg.F + NL_INMAX_LOG2)
        _sat_count("tanh_in", pre_int, -inmax_code, inmax_code - 1)
        return luts["tanh"][_lut_addr(pre_int, cfg)]
    # hard-tanh: clamp to [-1, 1] (slope 1 through origin, matches tanh'(0)=1)
    one = 1 << cfg.F
    _sat_count("tanh_in", pre_int, -one, one)
    return _sat(np.clip(pre_int, -one, one), cfg)


def apply_sigmoid(pre_int, cfg: FxpConfig, luts):
    if cfg.nonlin == "lut":
        inmax_code = 1 << (cfg.F + NL_INMAX_LOG2)
        _sat_count("sigmoid_in", pre_int, -inmax_code, inmax_code - 1)
        out = luts["sigmoid"][_lut_addr(pre_int, cfg)]
        _sat_hist("ti_out_hist", out)
        return out
    # hard-sigmoid: clamp(0.5 + x/4, 0, 1); slope 1/4 matches sigmoid'(0)=1/4
    half = 1 << (cfg.F - 1)
    one = 1 << cfg.F
    y = half + (pre_int >> 2)
    _sat_count("sigmoid_in", y, 0, one)
    out = _sat(np.clip(y, 0, one), cfg)
    _sat_hist("ti_out_hist", out)
    return out


def make_luts(cfg: FxpConfig):
    if cfg.nonlin != "lut":
        return None
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    return {"tanh": build_lut(np.tanh, cfg), "sigmoid": build_lut(sig, cfg)}


# ---------------------------------------------------------------------------
# Quantized weights + full fixed-point sequence
# ---------------------------------------------------------------------------
def quantize_weights(Wf, cfg: FxpConfig):
    keys = ["W1", "b1", "W2", "b2", "Wa", "ba", "Wb", "bb", "Wo", "bo"]
    q = {k: to_fixed(Wf[k], cfg) for k in keys}
    q["hidden_size"] = int(Wf["hidden_size"])
    q["input_size"] = int(Wf["input_size"])
    return q


def fx_cell_step(Wq, x_int, h_int, cfg: FxpConfig, luts, ts_code=TS_ONE):
    xin = np.concatenate([x_int, h_int])
    ff1 = apply_tanh(mac(Wq["W1"], xin, Wq["b1"], cfg), cfg, luts)
    ff2 = apply_tanh(mac(Wq["W2"], xin, Wq["b2"], cfg), cfg, luts)
    ta = mac(Wq["Wa"], xin, Wq["ba"], cfg)
    tb = mac(Wq["Wb"], xin, Wq["bb"], cfg)
    ta_dt = ts_scale(ta, ts_code)                          # M1 log-domain Δt
    _sat_count("gate_add", ta_dt + tb, cfg.qmin, cfg.qmax)
    ti = apply_sigmoid(_sat(ta_dt + tb, cfg), cfg, luts)
    # M2: single-multiply interpolation, integer-identical to
    # ff1*(one-ti) + ff2*ti (same accumulator value before the round-shift).
    blend = (ff1.astype(np.int64) << cfg.F) \
        + ti.astype(np.int64) * (ff2.astype(np.int64) - ff1.astype(np.int64))
    hb = _round_shift(blend, cfg.F)
    _sat_count("blend", hb, cfg.qmin, cfg.qmax)
    h_new = _sat(hb, cfg)
    return h_new


def fx_run_sequence(Wq, x_seq_int, cfg: FxpConfig, luts, ts_codes=None):
    """ts_codes: optional [T] array of per-step Δt codes (default: Δt=1)."""
    h = np.zeros(Wq["hidden_size"], dtype=np.int64)
    for t in range(x_seq_int.shape[0]):
        code = TS_ONE if ts_codes is None else int(ts_codes[t])
        h = fx_cell_step(Wq, x_seq_int[t], h, cfg, luts, ts_code=code)
    logit = mac(Wq["Wo"], h, Wq["bo"], cfg)
    return h, int(logit[0])
