//============================================================================
// tb_lstm_cell.v -- R1: bit-exact verification of lstm_cell against the
// software reference vectors (rtl/tb/vectors/lstm_8b_lut/).
//
// Mirror of tb_cfc_cell.v with the LSTM's second state word (c). Checks:
//   1. N_CELL standalone single-step vectors  (x, h_prev, c_prev -> h, c)
//   2. N_SEQ full sequences, h AND c compared after EVERY timestep
//   3. readout logit per sequence (Wo/bo MAC recomputed here) vs seq_logit.hex
//
// Parameter-driven; scripts/run_verif.sh runs it after the four CfC points.
//============================================================================
`timescale 1ns/1ps

module tb_lstm_cell;
    parameter integer W        = 8;
    parameter integer F        = 4;
    parameter integer IN       = 12;
    parameter integer H        = 16;
    parameter integer NL       = 1;
    parameter integer LUT_BITS = 6;
    parameter WDIR   = "vectors/lstm_8b_lut";
    parameter integer N_SEQ  = 16;
    parameter integer N_STEP = 48;
    parameter integer N_CELL = 64;

    localparam integer ACC_W = 2*W + F + 8;
    localparam signed [ACC_W-1:0] QMAXA = (1 <<< (W-1)) - 1;
    localparam signed [ACC_W-1:0] QMINA = -(1 <<< (W-1));

    reg clk = 0, rst_n = 0, start = 0;
    reg  [IN*W-1:0] x_in;
    reg  [H*W-1:0]  h_in, c_in;
    wire [H*W-1:0]  h_out, c_out;
    wire done;
    integer errors = 0;

    lstm_cell #(.W(W), .F(F), .IN(IN), .H(H), .NL(NL),
                .LUT_BITS(LUT_BITS), .WDIR(WDIR)) dut
        (.clk(clk), .rst_n(rst_n), .start(start),
         .x_in(x_in), .h_in(h_in), .c_in(c_in),
         .h_out(h_out), .c_out(c_out), .done(done));

    always #5 clk = ~clk;

    // ---- reference data ----------------------------------------------------
    reg signed [W-1:0] cellv [0:N_CELL*(IN+4*H)-1];
    reg signed [W-1:0] seqx  [0:N_SEQ*N_STEP*IN-1];
    reg signed [W-1:0] seqh  [0:N_SEQ*N_STEP*H-1];
    reg signed [W-1:0] seqc  [0:N_SEQ*N_STEP*H-1];
    reg signed [W-1:0] seqlg [0:N_SEQ-1];
    reg signed [W-1:0] wo    [0:H-1];
    reg signed [W-1:0] bo    [0:0];

    initial begin
        $readmemh({WDIR, "/cell_vectors.hex"}, cellv);
        $readmemh({WDIR, "/seq_x.hex"},        seqx);
        $readmemh({WDIR, "/seq_h.hex"},        seqh);
        $readmemh({WDIR, "/seq_c.hex"},        seqc);
        $readmemh({WDIR, "/seq_logit.hex"},    seqlg);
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
    reg [H*W-1:0] h_exp, c_exp;
    reg signed [W-1:0] lg;

    initial begin
        rst_n = 0; repeat (3) @(negedge clk); rst_n = 1;

        // ---- 1: standalone single-step vectors ----
        for (n = 0; n < N_CELL; n = n + 1) begin
            base = n * (IN + 4*H);
            for (i = 0; i < IN; i = i + 1) x_in[i*W +: W] = cellv[base + i];
            for (i = 0; i < H;  i = i + 1) h_in[i*W +: W] = cellv[base + IN + i];
            for (i = 0; i < H;  i = i + 1) c_in[i*W +: W] = cellv[base + IN + H + i];
            for (i = 0; i < H;  i = i + 1) h_exp[i*W +: W] = cellv[base + IN + 2*H + i];
            for (i = 0; i < H;  i = i + 1) c_exp[i*W +: W] = cellv[base + IN + 3*H + i];
            run_step;
            if (h_out !== h_exp || c_out !== c_exp) begin
                errors = errors + 1;
                $display("FAIL cell vector %0d: got h=%h c=%h exp h=%h c=%h",
                         n, h_out, c_out, h_exp, c_exp);
            end
        end
        $display("single-step vectors: %0d/%0d passed", N_CELL - errors, N_CELL);

        // ---- 2+3: full sequences, per-step compare + final logit ----
        for (n = 0; n < N_SEQ; n = n + 1) begin
            h_in = {H*W{1'b0}};
            c_in = {H*W{1'b0}};
            for (t = 0; t < N_STEP; t = t + 1) begin
                for (i = 0; i < IN; i = i + 1)
                    x_in[i*W +: W] = seqx[(n*N_STEP + t)*IN + i];
                run_step;
                for (i = 0; i < H; i = i + 1) begin
                    h_exp[i*W +: W] = seqh[(n*N_STEP + t)*H + i];
                    c_exp[i*W +: W] = seqc[(n*N_STEP + t)*H + i];
                end
                if (h_out !== h_exp || c_out !== c_exp) begin
                    errors = errors + 1;
                    $display("FAIL seq %0d step %0d: got h=%h c=%h exp h=%h c=%h",
                             n, t, h_out, c_out, h_exp, c_exp);
                end
                h_in = h_out;
                c_in = c_out;
            end
            lg = readout(h_out);
            if (lg !== seqlg[n]) begin
                errors = errors + 1;
                $display("FAIL seq %0d logit: got %h exp %h", n, lg, seqlg[n]);
            end
        end

        if (errors == 0)
            $display("PASS %s: all %0d cell vectors, %0d sequences x %0d steps, %0d logits bit-exact",
                     WDIR, N_CELL, N_SEQ, N_STEP, N_SEQ);
        else
            $display("FAIL %s: %0d mismatches", WDIR, errors);
        $finish;
    end

    initial begin                     // waveform dump only on demand: vvp ... +dump
        if ($test$plusargs("dump")) begin
            $dumpfile("lstm_cell.vcd");
            $dumpvars(0, tb_lstm_cell);
        end
    end

    initial begin
        #200_000_000;
        $display("FAIL %s: TIMEOUT", WDIR);
        $finish;
    end
endmodule
