//============================================================================
// lstm_fixedpoint_spec.vh
//
// FIXED-POINT SPECIFICATION for the LSTM baseline cell (R1 hardware baseline).
// Hardware side of the contract in algorithm/fixedpoint_lstm.py. Written down
// BEFORE the RTL; must not change without regenerating the reference vectors.
//
// Shares every arithmetic rule with cfc_fixedpoint_spec.vh: Q(I).(F) format,
// saturating assignment, the MAC (2F-frac accumulate, bias << F, round-shift,
// saturate) and the LUT/PWL nonlinearities are IDENTICAL. Only the cell
// equations differ.
//
// Baseline design point (mirrors dp2_8b_lut, the accuracy-preserving point):
//   lstm_8b_lut : W=8  F=4  NL=LUT LUT_BITS=6   (Q3.4)
//
// ---------------------------------------------------------------------------
// Per-timestep cell (PyTorch nn.LSTM semantics, gate order i, f, g, o):
//   xin   = { x_t[0..IN-1], h_prev[0..H-1] }        // same layout as CfC
//   pre_i = mac(Wi,  xin, bi )      pre_f = mac(Wf,  xin, bf )
//   pre_g = mac(Wg,  xin, bg )      pre_o = mac(Wog, xin, bog)
//   i = SIGMOID(pre_i)   f = SIGMOID(pre_f)   g = TANH(pre_g)   o = SIGMOID(pre_o)
//   c_new = sat( round_shift( f*c_prev + i*g , F ) )   // 2 products at 2F frac
//   h_new = sat( round_shift( o * TANH(c_new) , F ) )  // 1 product at 2F frac
// Readout (top level): logit = mac(Wo, h_final, bo)
//
// Weight memory: row-major, addr = o*IN_TOT + i, IN_TOT = IN + H — identical
// to the CfC. Four [H, IN+TOT] projections, same weight storage and MAC count
// per timestep as the CfC's W1/W2/Wa/Wb; the differences are the second state
// word per unit (c), the third elementwise product, and the DEPENDENT
// nonlinearity tanh(c_new), which costs a second elementwise pass:
//   cycles/step = 4*H*(IN+H) + 2*H + 3   (CfC: 4*H*(IN+H) + H + 3)
//============================================================================
