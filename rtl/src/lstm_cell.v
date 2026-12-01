//============================================================================
// lstm_cell.v  --  one per-timestep LSTM cell (R1 hardware baseline).
//
// Same folded single-MAC weight-stationary microarchitecture as cfc_cell.v:
// one signed multiplier time-multiplexed across the four gate projections
// (Wi, Wf, Wg, Wog). The elementwise phase takes TWO passes (S_CUP updates c,
// S_HUP computes h = o*tanh(c_new)) because tanh(c_new) depends on the c
// update — this dependent nonlinearity is the LSTM's structural cost vs the
// CfC's closed-form blend.
//
// Bit-exact to algorithm/fixedpoint_lstm.py -- see lstm_fixedpoint_spec.vh.
// Lints clean under `verilator --lint-only -Wall`.
//
// Handshake: pulse `start` with x_in/h_in/c_in valid; `done` pulses when
// h_out/c_out valid.
//============================================================================
`default_nettype none

module lstm_cell #(
    parameter integer W        = 8,     // word bits (signed)
    parameter integer F        = 4,     // fractional bits
    parameter integer IN       = 12,    // input features
    parameter integer H        = 16,    // hidden state size
    parameter integer NL       = 1,     // 0 = PWL, 1 = LUT
    parameter integer LUT_BITS = 6,     // LUT address bits (NL==1)
    parameter WDIR   = "vectors/lstm_8b_lut"
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    input  wire [IN*W-1:0]      x_in,
    input  wire [H*W-1:0]       h_in,
    input  wire [H*W-1:0]       c_in,
    output reg  [H*W-1:0]       h_out,
    output reg  [H*W-1:0]       c_out,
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
    // Depth padded to the full 2**WADDR space with a zero tail — see the same
    // comment in cfc_cell.v: a 448-entry array read by a 9-bit address leaves
    // undriven read-mux entries that Yosys' CHECK pass reports as errors.
    localparam integer WDEPTH = (1 << WADDR);
    reg signed [W-1:0] wi  [0:WDEPTH-1];
    reg signed [W-1:0] wf  [0:WDEPTH-1];
    reg signed [W-1:0] wg  [0:WDEPTH-1];
    reg signed [W-1:0] wog [0:WDEPTH-1];
    reg signed [W-1:0] bi  [0:H-1];
    reg signed [W-1:0] bf  [0:H-1];
    reg signed [W-1:0] bg  [0:H-1];
    reg signed [W-1:0] bog [0:H-1];
    reg signed [W-1:0] tanh_lut [0:NLUT-1];
    reg signed [W-1:0] sig_lut  [0:NLUT-1];

    integer wj;
    initial begin
        for (wj = H*IN_TOT; wj < WDEPTH; wj = wj + 1) begin
            wi[wj] = {W{1'b0}}; wf[wj] = {W{1'b0}};
            wg[wj] = {W{1'b0}}; wog[wj] = {W{1'b0}};
        end
        $readmemh({WDIR, "/Wi.hex"},  wi);
        $readmemh({WDIR, "/Wf.hex"},  wf);
        $readmemh({WDIR, "/Wg.hex"},  wg);
        $readmemh({WDIR, "/Wog.hex"}, wog);
        $readmemh({WDIR, "/bi.hex"},  bi);
        $readmemh({WDIR, "/bf.hex"},  bf);
        $readmemh({WDIR, "/bg.hex"},  bg);
        $readmemh({WDIR, "/bog.hex"}, bog);
        if (NL == 1) begin
            $readmemh({WDIR, "/tanh_lut.hex"},    tanh_lut);
            $readmemh({WDIR, "/sigmoid_lut.hex"}, sig_lut);
        end
    end

    // ---- datapath storage --------------------------------------------------
    reg signed [W-1:0] xmem [0:IN-1];
    reg signed [W-1:0] hmem [0:H-1];
    reg signed [W-1:0] cmem [0:H-1];
    reg signed [W-1:0] prei [0:H-1];
    reg signed [W-1:0] pref [0:H-1];
    reg signed [W-1:0] preg [0:H-1];
    reg signed [W-1:0] preo [0:H-1];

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
    localparam [2:0] S_IDLE=3'd0, S_MAC=3'd1, S_CUP=3'd2, S_HUP=3'd3, S_DONE=3'd4;
    reg [2:0]       state;
    reg [1:0]       proj;
    reg [COW-1:0]   oidx, aidx;
    reg [CIW-1:0]   iidx;
    reg signed [ACC_W-1:0] acc;
    integer k;

    // MAC operand selection (sized indices; truncation commutes with subtract)
    wire [XIW-1:0]      xidx = iidx[XIW-1:0];
    wire [COW-1:0]      hidx = iidx[COW-1:0] - IN_CW[COW-1:0];
    wire signed [W-1:0] xin_i = (iidx < IN_CW) ? xmem[xidx] : hmem[hidx];
    wire [WADDR-1:0] waddr =
        ({{(WADDR-COW){1'b0}}, oidx} * IN_TOT_UW) + {{(WADDR-CIW){1'b0}}, iidx};
    reg signed [W-1:0] w_sel, b_sel;
    always @(*) begin
        case (proj)
            2'd0:    begin w_sel = wi[waddr];  b_sel = bi[oidx];  end
            2'd1:    begin w_sel = wf[waddr];  b_sel = bf[oidx];  end
            2'd2:    begin w_sel = wg[waddr];  b_sel = bg[oidx];  end
            default: begin w_sel = wog[waddr]; b_sel = bog[oidx]; end
        endcase
    end
    wire signed [ACC_W-1:0] acc_next = acc + (sext(w_sel) * sext(xin_i));
    wire signed [W-1:0]     pre_done = requant(acc_next + (sext(b_sel) <<< F));

    // elementwise datapath, pass 1: c_new = requant(f*c_prev + i*g)
    wire signed [W-1:0] iv = act_sig(prei[aidx]);
    wire signed [W-1:0] fv = act_sig(pref[aidx]);
    wire signed [W-1:0] gv = act_tanh(preg[aidx]);
    wire signed [ACC_W-1:0] csum =
        (sext(fv) * sext(cmem[aidx])) + (sext(iv) * sext(gv));
    wire signed [W-1:0] c_new = requant(csum);
    // pass 2: h_new = requant(o * tanh(c_new))   (cmem holds c_new by then)
    wire signed [W-1:0] ov  = act_sig(preo[aidx]);
    wire signed [W-1:0] tcv = act_tanh(cmem[aidx]);
    wire signed [W-1:0] h_new = requant(sext(ov) * sext(tcv));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (k = 0; k < IN; k = k + 1)
                            xmem[k] <= $signed(x_in[k*W +: W]);
                        for (k = 0; k < H; k = k + 1)
                            hmem[k] <= $signed(h_in[k*W +: W]);
                        for (k = 0; k < H; k = k + 1)
                            cmem[k] <= $signed(c_in[k*W +: W]);
                        acc <= ZEROA; proj <= 2'd0; oidx <= {COW{1'b0}};
                        iidx <= {CIW{1'b0}}; state <= S_MAC;
                    end
                end
                S_MAC: begin
                    if (iidx == IIDX_LAST) begin
                        case (proj)
                            2'd0:    prei[oidx] <= pre_done;
                            2'd1:    pref[oidx] <= pre_done;
                            2'd2:    preg[oidx] <= pre_done;
                            default: preo[oidx] <= pre_done;
                        endcase
                        acc  <= ZEROA;
                        iidx <= {CIW{1'b0}};
                        if (oidx == OIDX_LAST) begin
                            oidx <= {COW{1'b0}};
                            if (proj == 2'd3) begin state <= S_CUP; aidx <= {COW{1'b0}}; end
                            else proj <= proj + 2'd1;
                        end else begin
                            oidx <= oidx + CO_ONE;
                        end
                    end else begin
                        acc  <= acc_next;
                        iidx <= iidx + CI_ONE;
                    end
                end
                S_CUP: begin
                    cmem[aidx] <= c_new;
                    if (aidx == OIDX_LAST) begin state <= S_HUP; aidx <= {COW{1'b0}}; end
                    else aidx <= aidx + CO_ONE;
                end
                S_HUP: begin
                    hmem[aidx] <= h_new;
                    if (aidx == OIDX_LAST) state <= S_DONE;
                    else aidx <= aidx + CO_ONE;
                end
                S_DONE: begin
                    for (k = 0; k < H; k = k + 1) begin
                        h_out[k*W +: W] <= hmem[k];
                        c_out[k*W +: W] <= cmem[k];
                    end
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
