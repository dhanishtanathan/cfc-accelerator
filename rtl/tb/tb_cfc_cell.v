//============================================================================
// tb_cfc_cell.v -- Phase 4: bit-exact verification of cfc_cell against the
// Phase-2 software reference vectors (rtl/tb/vectors/<design point>/).
//
// Checks, all exact-match:
//   1. N_CELL standalone single-step vectors with per-vector Δt codes
//      (cell_vectors.hex + cell_ts.hex)
//   2. N_SEQ full sequences at Δt=1, hidden state compared after EVERY
//      timestep (seq_x.hex vs seq_h.hex)
//   3. readout logit per sequence (Wo/bo MAC recomputed here) vs seq_logit.hex
//   4. N_SEQ full sequences with a NON-CONSTANT Δt stream (M1/R5-1):
//      same x data, per-step codes from seqts_ts.hex, expected hidden state
//      seqts_h.hex, logits seqts_logit.hex
//
// Parameter-driven; scripts/run_verif.sh runs it for all CfC design points.
//============================================================================
`timescale 1ns/1ps

module tb_cfc_cell;
    parameter integer W        = 8;
    parameter integer F        = 4;
    parameter integer IN       = 12;
    parameter integer H        = 16;
    parameter integer NL       = 1;
    parameter integer LUT_BITS = 6;
    parameter WDIR   = "vectors/dp2_8b_lut";
    parameter integer N_SEQ  = 16;
    parameter integer N_STEP = 48;
    parameter integer N_CELL = 64;

    localparam integer ACC_W = 2*W + F + 8;
    localparam signed [ACC_W-1:0] QMAXA = (1 <<< (W-1)) - 1;
    localparam signed [ACC_W-1:0] QMINA = -(1 <<< (W-1));

    reg clk = 0, rst_n = 0, start = 0;
    reg  [4:0]      ts_c = 5'b00001;      // log-domain Δt code (1.0)
    reg  [IN*W-1:0] x_in;
    reg  [H*W-1:0]  h_in;
    wire [H*W-1:0]  h_out;
    wire done;
    integer errors = 0;

    cfc_cell #(.W(W), .F(F), .IN(IN), .H(H), .NL(NL),
               .LUT_BITS(LUT_BITS), .WDIR(WDIR)) dut
        (.clk(clk), .rst_n(rst_n), .start(start), .ts_code(ts_c),
         .x_in(x_in), .h_in(h_in), .h_out(h_out), .done(done));

    always #5 clk = ~clk;

    // ---- reference data ----------------------------------------------------
    reg signed [W-1:0] cellv [0:N_CELL*(IN+2*H)-1];
    reg        [7:0]   cellts [0:N_CELL-1];
    reg signed [W-1:0] seqx  [0:N_SEQ*N_STEP*IN-1];
    reg signed [W-1:0] seqh  [0:N_SEQ*N_STEP*H-1];
    reg signed [W-1:0] seqlg [0:N_SEQ-1];
    reg        [7:0]   tsts  [0:N_SEQ*N_STEP-1];
    reg signed [W-1:0] tsh   [0:N_SEQ*N_STEP*H-1];
    reg signed [W-1:0] tslg  [0:N_SEQ-1];
    reg signed [W-1:0] wo    [0:H-1];
    reg signed [W-1:0] bo    [0:0];

    initial begin
        $readmemh({WDIR, "/cell_vectors.hex"}, cellv);
        $readmemh({WDIR, "/cell_ts.hex"},      cellts);
        $readmemh({WDIR, "/seq_x.hex"},        seqx);
        $readmemh({WDIR, "/seq_h.hex"},        seqh);
        $readmemh({WDIR, "/seq_logit.hex"},    seqlg);
        $readmemh({WDIR, "/seqts_ts.hex"},     tsts);
        $readmemh({WDIR, "/seqts_h.hex"},      tsh);
        $readmemh({WDIR, "/seqts_logit.hex"},  tslg);
        $readmemh({WDIR, "/Wo.hex"},           wo);
        $readmemh({WDIR, "/bo.hex"},           bo);
    end

    // readout MAC identical to fixedpoint.mac()
    function signed [W-1:0] readout;
        input [H*W-1:0] hvec;
        reg signed [ACC_W-1:0] acc;
        integer i;
        begin
            acc = 0;
            for (i = 0; i < H; i = i + 1)
                acc = acc + $signed(wo[i]) * $signed(hvec[i*W +: W]);
            acc = acc + ($signed(bo[0]) <<< F);
            acc = (acc + (1 <<< (F-1))) >>> F;
            if (acc > QMAXA) acc = QMAXA;
            if (acc < QMINA) acc = QMINA;
            readout = acc[W-1:0];
        end
    endfunction

    task run_step;   // pulse start, wait for done
        begin
            @(negedge clk); start = 1;
            @(negedge clk); start = 0;
            @(posedge done);
            @(negedge clk);
        end
    endtask

    integer n, t, i, base;
    reg [H*W-1:0] h_exp;
    reg signed [W-1:0] lg;

    initial begin
        rst_n = 0; repeat (3) @(negedge clk); rst_n = 1;

        // ---- 1: standalone single-step vectors (per-vector Δt codes) ----
        for (n = 0; n < N_CELL; n = n + 1) begin
            base = n * (IN + 2*H);
            for (i = 0; i < IN; i = i + 1) x_in[i*W +: W] = cellv[base + i];
            for (i = 0; i < H;  i = i + 1) h_in[i*W +: W] = cellv[base + IN + i];
            for (i = 0; i < H;  i = i + 1) h_exp[i*W +: W] = cellv[base + IN + H + i];
            ts_c = cellts[n][4:0];
            run_step;
            if (h_out !== h_exp) begin
                errors = errors + 1;
                $display("FAIL cell vector %0d: got %h exp %h", n, h_out, h_exp);
            end
        end
        $display("single-step vectors: %0d/%0d passed", N_CELL - errors, N_CELL);
        ts_c = 5'b00001;

        // ---- 2+3: full sequences, per-step compare + final logit ----
        for (n = 0; n < N_SEQ; n = n + 1) begin
            h_in = {H*W{1'b0}};
            for (t = 0; t < N_STEP; t = t + 1) begin
                for (i = 0; i < IN; i = i + 1)
                    x_in[i*W +: W] = seqx[(n*N_STEP + t)*IN + i];
                run_step;
                for (i = 0; i < H; i = i + 1)
                    h_exp[i*W +: W] = seqh[(n*N_STEP + t)*H + i];
                if (h_out !== h_exp) begin
                    errors = errors + 1;
                    $display("FAIL seq %0d step %0d: got %h exp %h", n, t, h_out, h_exp);
                end
                h_in = h_out;
            end
            lg = readout(h_out);
            if (lg !== seqlg[n]) begin
                errors = errors + 1;
                $display("FAIL seq %0d logit: got %h exp %h", n, lg, seqlg[n]);
            end
        end

        // ---- 4: full sequences with a NON-CONSTANT Δt stream (M1/R5-1) ----
        for (n = 0; n < N_SEQ; n = n + 1) begin
            h_in = {H*W{1'b0}};
            for (t = 0; t < N_STEP; t = t + 1) begin
                for (i = 0; i < IN; i = i + 1)
                    x_in[i*W +: W] = seqx[(n*N_STEP + t)*IN + i];
                ts_c = tsts[n*N_STEP + t][4:0];
                run_step;
                for (i = 0; i < H; i = i + 1)
                    h_exp[i*W +: W] = tsh[(n*N_STEP + t)*H + i];
                if (h_out !== h_exp) begin
                    errors = errors + 1;
                    $display("FAIL ts-seq %0d step %0d: got %h exp %h", n, t, h_out, h_exp);
                end
                h_in = h_out;
            end
            lg = readout(h_out);
            if (lg !== tslg[n]) begin
                errors = errors + 1;
                $display("FAIL ts-seq %0d logit: got %h exp %h", n, lg, tslg[n]);
            end
        end

        if (errors == 0)
            $display("PASS %s: all %0d cell vectors, %0d sequences x %0d steps (dt=1 and non-constant dt), %0d logits bit-exact",
                     WDIR, N_CELL, N_SEQ, N_STEP, 2*N_SEQ);
        else
            $display("FAIL %s: %0d mismatches", WDIR, errors);
        $finish;
    end

    initial begin                     // waveform dump only on demand: vvp ... +dump
        if ($test$plusargs("dump")) begin
            $dumpfile("cfc_cell.vcd");
            $dumpvars(0, tb_cfc_cell);
        end
    end

    initial begin
        #200_000_000;
        $display("FAIL %s: TIMEOUT", WDIR);
        $finish;
    end
endmodule
