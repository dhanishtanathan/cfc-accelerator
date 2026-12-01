//============================================================================
// cfc_cell.v  --  one per-timestep CfC cell with a first-class Δt operand.
//
// Synthesis target of the project: the MAC + gating datapath described in
// CLAUDE.md section 5. Folded single-MAC microarchitecture (weight-stationary):
// one signed multiplier is time-multiplexed across the four linear projections
// (Wa, Wb, W1, W2); nonlinearities are selectable (PWL or LUT) per design point.
//
// M1 (R5-1): the continuous-time constant enters through `ts_code`, a 5-bit
//   log-domain encoding {k[2:0], m1, m0} of Δt = m0*2^-k + m1*2^-(k+1),
//   applied to the ta projection as two arithmetic shift-adds — multiplier-
//   free. Code 5'b00001 encodes Δt = 1.0 exactly (ta >>> 0), reproducing the
//   frozen uniform-sampling behavior bit-for-bit.
// M4: the schedule runs (Wa, Wb, W1, W2), so the gate ti is known before the
//   tanh projections; a W1 row is skipped when its ti == 1 and a W2 row when
//   its ti == 0. Bit-exact by construction: with the M2 single-multiply blend
//   (ff1<<F) + ti*(ff2-ff1), a stale dead operand cancels exactly.
//
// Bit-exact to algorithm/fixedpoint.py -- see cfc_fixedpoint_spec.vh.
// Lints clean under `verilator --lint-only -Wall`.
//
// Handshake:  pulse `start` with x_in/h_in/ts_code valid; `done` pulses when
// h_out is valid. ts_code is registered at start.
//============================================================================
`default_nettype none

module cfc_cell #(
    parameter integer W        = 8,     // word bits (signed)
    parameter integer F        = 4,     // fractional bits
    parameter integer IN       = 12,    // input features
    parameter integer H        = 16,    // hidden state size
    parameter integer NL       = 1,     // 0 = PWL, 1 = LUT
    parameter integer LUT_BITS = 6,     // LUT address bits (NL==1)
    parameter WDIR   = "vectors/dp2_8b_lut"
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    input  wire [4:0]           ts_code, // log-domain Δt: {k[2:0], m1, m0}
    input  wire [IN*W-1:0]      x_in,
    input  wire [H*W-1:0]       h_in,
    output reg  [H*W-1:0]       h_out,
    output reg                  done
);
    localparam integer IN_TOT = IN + H;
    localparam integer ACC_W  = 2*W + F + 8;
    localparam integer NLUT   = (1 << LUT_BITS);
    localparam integer CIW    = $clog2(IN_TOT);
    localparam integer COW    = $clog2(H);
    localparam integer XIW    = $clog2(IN);
    localparam integer WADDR  = $clog2(H*IN_TOT);
    localparam integer SHIFT  = F + 4 - LUT_BITS;

    // ACC_W-wide signed arithmetic constants
    localparam signed [ACC_W-1:0] QMAXA   = (1 <<< (W-1)) - 1;
    localparam signed [ACC_W-1:0] QMINA   = -(1 <<< (W-1));
    localparam signed [ACC_W-1:0] ONEA    = (1 <<< F);
    localparam signed [ACC_W-1:0] NONEA   = -(1 <<< F);
    localparam signed [ACC_W-1:0] HALFA   = (1 <<< (F-1));
    localparam signed [ACC_W-1:0] ZEROA   = 0;
    localparam signed [ACC_W-1:0] INMAXA  = (1 <<< (F + 3));
    localparam signed [ACC_W-1:0] INMXM1A = (1 <<< (F + 3)) - 1;
    localparam signed [ACC_W-1:0] NINMAXA = -(1 <<< (F + 3));
    // W-wide result constants
    localparam signed [W-1:0] QMAXW = QMAXA[W-1:0];
    localparam signed [W-1:0] QMINW = QMINA[W-1:0];
    localparam signed [W-1:0] ONEW  = ONEA[W-1:0];
    localparam signed [W-1:0] NONEW = NONEA[W-1:0];
    // sized counter constants (values provably fit their declared width)
    /* verilator lint_off WIDTHTRUNC */
    localparam [CIW-1:0]   IIDX_LAST = IN_TOT-1;
    localparam [CIW-1:0]   IN_CW     = IN;
    localparam [CIW-1:0]   CI_ONE    = 1;
    localparam [COW-1:0]   OIDX_LAST = H-1;
    localparam [COW-1:0]   CO_ONE    = 1;
    localparam [WADDR-1:0] IN_TOT_UW = IN_TOT;
    /* verilator lint_on WIDTHTRUNC */

    // ---- weight / bias ROMs (baked in per design point) --------------------
    // Depth is padded to the full 2**WADDR address space and the tail is
    // zero-filled: H*IN_TOT = 448 is not a power of two, so a 448-entry array
    // read by a 9-bit address leaves the 64 unreachable entries undriven, and
    // Yosys' CHECK pass reports every bit of that read mux as "used but has no
    // driver". The padding is constant zero and folds away in synthesis
    // (verified: identical post-synthesis cell counts), but it removes the
    // spurious warnings that otherwise trip Checker.YosysSynthChecks.
    localparam integer WDEPTH = (1 << WADDR);
    reg signed [W-1:0] w1 [0:WDEPTH-1];
    reg signed [W-1:0] w2 [0:WDEPTH-1];
    reg signed [W-1:0] wa [0:WDEPTH-1];
    reg signed [W-1:0] wb [0:WDEPTH-1];
    reg signed [W-1:0] b1 [0:H-1];
    reg signed [W-1:0] b2 [0:H-1];
    reg signed [W-1:0] ba [0:H-1];
    reg signed [W-1:0] bb [0:H-1];
    reg signed [W-1:0] tanh_lut [0:NLUT-1];
    reg signed [W-1:0] sig_lut  [0:NLUT-1];

    integer wi;
    initial begin
        for (wi = H*IN_TOT; wi < WDEPTH; wi = wi + 1) begin
            w1[wi] = {W{1'b0}}; w2[wi] = {W{1'b0}};
            wa[wi] = {W{1'b0}}; wb[wi] = {W{1'b0}};
        end
        $readmemh({WDIR, "/W1.hex"}, w1);
        $readmemh({WDIR, "/W2.hex"}, w2);
        $readmemh({WDIR, "/Wa.hex"}, wa);
        $readmemh({WDIR, "/Wb.hex"}, wb);
        $readmemh({WDIR, "/b1.hex"}, b1);
        $readmemh({WDIR, "/b2.hex"}, b2);
        $readmemh({WDIR, "/ba.hex"}, ba);
        $readmemh({WDIR, "/bb.hex"}, bb);
        if (NL == 1) begin
            $readmemh({WDIR, "/tanh_lut.hex"},    tanh_lut);
            $readmemh({WDIR, "/sigmoid_lut.hex"}, sig_lut);
        end
    end

    // ---- datapath storage --------------------------------------------------
    reg signed [W-1:0] xmem [0:IN-1];
    reg signed [W-1:0] hmem [0:H-1];
    reg signed [W-1:0] pre1 [0:H-1];
    reg signed [W-1:0] pre2 [0:H-1];
    reg signed [W-1:0] prea [0:H-1];
    reg signed [W-1:0] preb [0:H-1];

    // ---- helper functions (all internal math in ACC_W) ---------------------
    function signed [ACC_W-1:0] sext;
        input signed [W-1:0] v;
        sext = {{(ACC_W-W){v[W-1]}}, v};
    endfunction

    function signed [W-1:0] sat;
        input signed [ACC_W-1:0] v;
        if (v > QMAXA)      sat = QMAXW;
        else if (v < QMINA) sat = QMINW;
        else                sat = v[W-1:0];
    endfunction

    function signed [W-1:0] requant;              // round_shift(acc,F) then saturate
        input signed [ACC_W-1:0] acc;
        requant = sat((acc + HALFA) >>> F);
    endfunction

    function signed [W-1:0] act_tanh;
        input signed [W-1:0] pre;
        reg signed [ACC_W-1:0] p;
        reg [LUT_BITS-1:0] ad;
        begin
            p = sext(pre);
            if (NL == 0) begin                    // hard-tanh: clamp to [-1,1]
                if (p > ONEA)       act_tanh = ONEW;
                else if (p < NONEA) act_tanh = NONEW;
                else                act_tanh = pre;
            end else begin
                ad = lut_addr(pre);
                act_tanh = tanh_lut[ad];
            end
        end
    endfunction

    function signed [W-1:0] act_sig;
        input signed [W-1:0] pre;
        reg signed [ACC_W-1:0] y;
        reg [LUT_BITS-1:0] ad;
        begin
            if (NL == 0) begin                    // hard-sigmoid: clamp(0.5 + x/4)
                y = HALFA + (sext(pre) >>> 2);
                if (y > ONEA) y = ONEA;
                if (y < ZEROA) y = ZEROA;
                act_sig = y[W-1:0];
            end else begin
                ad = lut_addr(pre);
                act_sig = sig_lut[ad];
            end
        end
    endfunction

    // M1: a * Δt in the log domain — two arithmetic shift-adds, no multiplier.
    // Δt = m0*2^-k + m1*2^-(k+1);  floor semantics (>>>), mirrored by numpy >>.
    function signed [ACC_W-1:0] ts_scale;
        input signed [W-1:0] a;
        input [4:0] code;
        reg signed [ACC_W-1:0] p, t0, t1;
        reg [2:0] k;
        begin
            p = sext(a);
            k = code[4:2];
            // assign shifts to signed temporaries so >>> stays arithmetic
            // (a ternary against an unsigned literal would make it logical)
            t0 = p >>> k;
            t1 = p >>> ({1'b0, k} + 4'd1);
            ts_scale = (code[0] ? t0 : ZEROA) + (code[1] ? t1 : ZEROA);
        end
    endfunction

    function [LUT_BITS-1:0] lut_addr;             // (clamp(pre)+inmax) >>> shift
        input signed [W-1:0] pre;
        reg signed [ACC_W-1:0] p;
        reg [LUT_BITS-1:0] a;
        begin
            p = sext(pre);
            if (p > INMXM1A)      p = INMXM1A;
            else if (p < NINMAXA) p = NINMAXA;
            /* verilator lint_off WIDTHTRUNC */   // clamp guarantees result < 2**LUT_BITS
            a = (p + INMAXA) >>> SHIFT;
            /* verilator lint_on WIDTHTRUNC */
            lut_addr = a;
        end
    endfunction

    // ---- FSM ---------------------------------------------------------------
    localparam [2:0] S_IDLE=3'd0, S_MAC=3'd1, S_ACT=3'd2, S_DONE=3'd3;
    reg [2:0]       state;
    reg [1:0]       proj;               // 0=Wa 1=Wb 2=W1 3=W2 (M4 order)
    reg [COW-1:0]   oidx, aidx;
    reg [CIW-1:0]   iidx;
    reg signed [ACC_W-1:0] acc;
    reg [4:0]       ts_r;               // Δt code, registered at start
    integer k;

    // MAC operand selection (sized indices; truncation commutes with subtract)
    wire [XIW-1:0]      xidx = iidx[XIW-1:0];
    wire [COW-1:0]      hidx = iidx[COW-1:0] - IN_CW[COW-1:0];
    wire signed [W-1:0] xin_i = (iidx < IN_CW) ? xmem[xidx] : hmem[hidx];
    wire [WADDR-1:0] waddr =
        ({{(WADDR-COW){1'b0}}, oidx} * IN_TOT_UW) + {{(WADDR-CIW){1'b0}}, iidx};
    reg signed [W-1:0] w_sel, b_sel;
    always @(*) begin
        case (proj)                     // M4 order: gate projections first
            2'd0:    begin w_sel = wa[waddr]; b_sel = ba[oidx]; end
            2'd1:    begin w_sel = wb[waddr]; b_sel = bb[oidx]; end
            2'd2:    begin w_sel = w1[waddr]; b_sel = b1[oidx]; end
            default: begin w_sel = w2[waddr]; b_sel = b2[oidx]; end
        endcase
    end
    wire signed [ACC_W-1:0] acc_next = acc + (sext(w_sel) * sext(xin_i));
    wire signed [W-1:0]     pre_done = requant(acc_next + (sext(b_sel) <<< F));

    // activation / blend datapath. The gate is evaluated at aidx during S_ACT
    // and at oidx during S_MAC (M4 skip decision — prea/preb are complete
    // before proj 2/3 because the gate projections run first).
    wire [COW-1:0]      gidx   = (state == S_ACT) ? aidx : oidx;
    wire signed [W-1:0] presig = sat(ts_scale(prea[gidx], ts_r)
                                     + sext(preb[gidx]));
    wire signed [W-1:0] ti     = act_sig(presig);
    wire signed [W-1:0] ff1v   = act_tanh(pre1[aidx]);
    wire signed [W-1:0] ff2v   = act_tanh(pre2[aidx]);
    // M4: a tanh projection row is dead when the gate is at a rail.
    wire skip_row = (proj == 2'd2 && ti == ONEW) ||
                    (proj == 2'd3 && ti == {W{1'b0}});
    // M2: single-multiply interpolation. Integer-identical to the two-multiply
    // form ff1*(ONE-ti) + ff2*ti, because
    //   ff1*2^F + ti*(ff2-ff1) == ff1*(2^F-ti) + ff2*ti   exactly,
    // so the pre-shift accumulator value (and hence h_new) is unchanged and the
    // existing reference vectors verify this restructuring bit-for-bit.
    wire signed [ACC_W-1:0] blend =
        (sext(ff1v) <<< F) + (sext(ti) * (sext(ff2v) - sext(ff1v)));
    wire signed [W-1:0] h_new = requant(blend);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; ts_r <= 5'b00001;  // Δt = 1.0
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (k = 0; k < IN; k = k + 1)
                            xmem[k] <= $signed(x_in[k*W +: W]);
                        for (k = 0; k < H; k = k + 1)
                            hmem[k] <= $signed(h_in[k*W +: W]);
                        ts_r <= ts_code;
                        acc <= ZEROA; proj <= 2'd0; oidx <= {COW{1'b0}};
                        iidx <= {CIW{1'b0}}; state <= S_MAC;
                    end
                end
                S_MAC: begin
                    if (proj[1] && iidx == {CIW{1'b0}} && skip_row) begin
                        // M4: dead tanh row — advance without the MAC cycles.
                        // Any value cancels exactly in the M2 blend when the
                        // gate is at a rail; write 0 so simulation stays
                        // 2-state (an uninitialized x would not cancel in sim).
                        if (proj == 2'd2) pre1[oidx] <= {W{1'b0}};
                        else              pre2[oidx] <= {W{1'b0}};
                        acc <= ZEROA;
                        if (oidx == OIDX_LAST) begin
                            oidx <= {COW{1'b0}};
                            if (proj == 2'd3) begin state <= S_ACT; aidx <= {COW{1'b0}}; end
                            else proj <= proj + 2'd1;
                        end else begin
                            oidx <= oidx + CO_ONE;
                        end
                    end else if (iidx == IIDX_LAST) begin
                        case (proj)                 // M4 order
                            2'd0:    prea[oidx] <= pre_done;
                            2'd1:    preb[oidx] <= pre_done;
                            2'd2:    pre1[oidx] <= pre_done;
                            default: pre2[oidx] <= pre_done;
                        endcase
                        acc  <= ZEROA;
                        iidx <= {CIW{1'b0}};
                        if (oidx == OIDX_LAST) begin
                            oidx <= {COW{1'b0}};
                            if (proj == 2'd3) begin state <= S_ACT; aidx <= {COW{1'b0}}; end
                            else proj <= proj + 2'd1;
                        end else begin
                            oidx <= oidx + CO_ONE;
                        end
                    end else begin
                        acc  <= acc_next;
                        iidx <= iidx + CI_ONE;
                    end
                end
                S_ACT: begin
                    hmem[aidx] <= h_new;
                    if (aidx == OIDX_LAST) state <= S_DONE;
                    else aidx <= aidx + CO_ONE;
                end
                S_DONE: begin
                    for (k = 0; k < H; k = k + 1)
                        h_out[k*W +: W] <= hmem[k];
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
