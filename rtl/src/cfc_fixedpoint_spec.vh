//============================================================================
// cfc_fixedpoint_spec.vh
//
// FIXED-POINT SPECIFICATION for the CfC cell datapath.
// This is the hardware side of the contract defined in algorithm/fixedpoint.py.
// It is written down BEFORE the RTL and must not change without regenerating the
// Phase-2 reference vectors (CLAUDE.md working rule).
//
// ---------------------------------------------------------------------------
// Number format  Q(I).(F) in a W-bit signed word
//   W = 1 (sign) + I (integer) + F (fraction),  value = code / 2**F
//   qmax = 2**(W-1) - 1,  qmin = -2**(W-1)
//   Assignments to a W-bit result SATURATE (clamp) to [qmin, qmax].
//
// Design points (parameters W / F / NL / LUT_BITS) — R5-3 completes the
// precision x nonlinearity cross (cap 6, CLAUDE.md section 5 amendment):
//   dp1_16b_lut : W=16 F=10 NL=LUT LUT_BITS=8   (Q5.10)
//   dp2_8b_lut  : W=8  F=4  NL=LUT LUT_BITS=6   (Q3.4)
//   dp3_8b_pwl  : W=8  F=4  NL=PWL              (Q3.4)
//   dp4_4b_pwl  : W=4  F=2  NL=PWL              (Q1.2)
//   dp5_4b_lut  : W=4  F=2  NL=LUT LUT_BITS=4   (Q1.2)
//   dp6_16b_pwl : W=16 F=10 NL=PWL              (Q5.10)
//
// ---------------------------------------------------------------------------
// MAC (multiply-accumulate), one projection output o:
//   acc(2F frac) = sum_i  Wq[o][i] * xin[i]           // signed W x W products
//   acc         += bias[o] << F                        // align bias to 2F frac
//   pre          = sat( round_shift(acc, F) )           // back to F frac, saturate
//   round_shift(a,F) = (a + (1<<(F-1))) >>> F           // arithmetic, round half up
//
// Vector order:  xin = { x_t[0..IN-1], h_prev[0..H-1] }   (input first, then state)
// Weight memory: row-major, addr = o*IN_TOT + i,  IN_TOT = IN + H
//
// ---------------------------------------------------------------------------
// Log-domain Δt operand (M1 / R5-1). 5-bit code {k[2:0], m1, m0}:
//   Δt = m0*2^-k + m1*2^-(k+1),   k in 0..7
//   ta*Δt = (m0 ? ta >>> k : 0) + (m1 ? ta >>> (k+1) : 0)
//     — arithmetic (floor) shifts on the integer code; multiplier-free.
//   Code 5'b00001 (k=0, m0=1) encodes Δt = 1.0 exactly: ta >>> 0 == ta,
//   bit-identical to the frozen uniform-sampling ("ts==1") behavior.
//   Range: Δt in {0} U [2^-8, 1.5]; relative encoding error <= 1/6 for
//   Δt in [2^-8, 1.5] (2-bit mantissa {0.5, 1, 1.5} per octave).
//
// Per-timestep cell:
//   ta  = mac(Wa,xin,ba)                       // gate projections first (M4)
//   tb  = mac(Wb,xin,bb)
//   ti  = SIGMOID( sat( ts_scale(ta, ts_code) + tb ) )
//   ff1 = TANH( mac(W1,xin,b1) )               // row skipped when ti == ONE
//   ff2 = TANH( mac(W2,xin,b2) )               // row skipped when ti == 0
//   h_new = sat( round_shift( (ff1<<F) + ti*(ff2-ff1) , F ) )
//     (M2 single-multiply interpolation; integer-identical to the two-multiply
//      form ff1*(ONE-ti) + ff2*ti, ONE = 1<<F — same pre-shift accumulator.
//      M4 skipping is bit-exact: at ti==ONE the stale ff1 cancels,
//      (ff1<<F) + ONE*(ff2-ff1) == ff2<<F; at ti==0 ff2 is never multiplied.)
// Readout (top level): logit = mac(Wo, h_final, bo)
//
// ---------------------------------------------------------------------------
// Nonlinearities (W-bit signed in -> W-bit signed out):
//   PWL tanh    : sat( clamp(pre, -ONE, ONE) )                    // hard-tanh
//   PWL sigmoid : sat( clamp( (1<<(F-1)) + (pre>>>2), 0, ONE) )   // hard-sigmoid
//   LUT         : table lookup, INMAX = 2**3 = 8
//                 shift = F + 4 - LUT_BITS   (>= 0)
//                 inmax_code = 1 << (F + 3)
//                 addr = ( clamp(pre, -inmax_code, inmax_code-1) + inmax_code ) >>> shift
//                 y    = table[addr]         // 2**LUT_BITS entries, left-edge sampled
//============================================================================
