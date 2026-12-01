//============================================================================
// tb_cycles.v -- measure the ACTUAL per-timestep cycle count per sequence.
//
// WHY: M4 gate-rail elision (cfc_cell.v:249-282) skips a tanh projection's MAC
// cycles when its gate is railed, so the folded schedule is no longer a fixed
// 1811 cycles/step -- it depends on the data. summarize_power_multi.py:21 and
// scrape_ppa.py:20 still assume the constant, which makes every derived
// latency, energy/step and Gop/s/mW figure a worst-case upper bound rather
// than a measurement. Gate-level simlogs prove the spread exists (0% on the
// LSTM, which has no elision; up to 6.7% on dp3) but cannot be inverted into
// an exact per-step count.
//
// This TB reproduces tb_gl_power.v's stimulus EXACTLY -- same vectors, same
// ts_code = 5'b00001 (Delta t = 1.0), same warm-up step, same h_in chaining,
// same negedge-driven `run_step` handshake -- but instantiates the behavioral
// RTL top instead of the post-layout netlist and dumps no VCD. The FSM is
// bit-exact between the two, so the schedule is identical; RTL sim costs
// seconds instead of minutes.
//
// It reports, per sequence, the simulated span of the SAME window the power
// VCD covers: from the instant tb_gl_power.v calls $dumpvars (immediately
// after the warm-up step) to the end of the 48th step. That span divided by
// N_STEP is the real latency/step that pairs with the measured watts.
//
// VALIDATION: total_ns printed for the whole run must equal the "$finish
// called at" time in the corresponding gate-level simlog. scripts/
// measure_cycles.sh checks this per design point; a mismatch means this TB has
// drifted from tb_gl_power.v and the numbers must not be used.
//
// Defines mirror tb_gl_power.v: GL_TOP GL_W GL_IN GL_H GL_PERIOD GL_WDIR
// GL_NSEQ GL_NSTEP GL_SEQ0 GL_LSTM.
//============================================================================
`timescale 1ns/1ps

`ifndef GL_SEQ0
`define GL_SEQ0 0
`endif

module tb_cycles;
    localparam integer W      = `GL_W;
    localparam integer IN     = `GL_IN;
    localparam integer H      = `GL_H;
    localparam integer N_SEQ  = `GL_NSEQ;
    localparam integer N_STEP = `GL_NSTEP;
    localparam integer SEQ0   = `GL_SEQ0;
    localparam real    PERIOD = `GL_PERIOD;

    reg clk = 1'b0, rst_n = 1'b0, start = 1'b0;
    reg  [IN*W-1:0] x_in;
    reg  [H*W-1:0]  h_in;
    wire [H*W-1:0]  h_out;
    wire done;

`ifdef GL_LSTM
    reg  [H*W-1:0]  c_in;
    wire [H*W-1:0]  c_out;
    `GL_TOP dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .x_in(x_in), .h_in(h_in), .c_in(c_in),
        .h_out(h_out), .c_out(c_out), .done(done)
    );
`else
    `GL_TOP dut (
        .clk(clk), .rst_n(rst_n), .start(start), .ts_code(5'b00001),
        .x_in(x_in), .h_in(h_in), .h_out(h_out), .done(done)
    );
`endif

    always #(PERIOD/2.0) clk = ~clk;

    reg signed [W-1:0] seqx [0:(SEQ0+N_SEQ)*N_STEP*IN-1];
    reg signed [W-1:0] seqh [0:(SEQ0+N_SEQ)*N_STEP*H-1];
`ifdef GL_LSTM
    reg signed [W-1:0] seqc [0:(SEQ0+N_SEQ)*N_STEP*H-1];
`endif

    initial begin
        $readmemh({`GL_WDIR, "/seq_x.hex"}, seqx);
        $readmemh({`GL_WDIR, "/seq_h.hex"}, seqh);
`ifdef GL_LSTM
        $readmemh({`GL_WDIR, "/seq_c.hex"}, seqc);
`endif
    end

    // identical to tb_gl_power.v's run_step
    task run_step;
        begin
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            @(posedge done);
            @(negedge clk);
        end
    endtask

    integer n, t, i;
    real seq_start, seq_end, span;

    initial begin
        rst_n = 1'b0; repeat (3) @(negedge clk); rst_n = 1'b1;

        for (n = SEQ0; n < SEQ0 + N_SEQ; n = n + 1) begin
            // warm-up step, exactly as tb_gl_power.v does before $dumpvars
            h_in = {H*W{1'b0}};
`ifdef GL_LSTM
            c_in = {H*W{1'b0}};
`endif
            for (i = 0; i < IN; i = i + 1)
                x_in[i*W +: W] = seqx[n*N_STEP*IN + i];
            run_step;

            // ---- start of the window the power VCD covers ----
            seq_start = $realtime;
            h_in = {H*W{1'b0}};
`ifdef GL_LSTM
            c_in = {H*W{1'b0}};
`endif
            for (t = 0; t < N_STEP; t = t + 1) begin
                for (i = 0; i < IN; i = i + 1)
                    x_in[i*W +: W] = seqx[(n*N_STEP + t)*IN + i];
                run_step;
`ifdef GL_LSTM
                c_in = c_out;
`endif
                h_in = h_out;
            end
            seq_end = $realtime;
            span = seq_end - seq_start;

            $display("CYCLES seq=%0d window_ns=%.3f cycles=%.3f cycles_per_step=%.4f",
                     n, span, span / PERIOD, span / (PERIOD * N_STEP));
        end

        $display("CYCLES_TOTAL_NS %.3f", $realtime);
        $finish;
    end

    initial begin
        #(PERIOD * 2000 * N_STEP * (N_SEQ + 1));
        $display("FAIL CYCLES %s: TIMEOUT", `GL_WDIR);
        $finish;
    end
endmodule
`default_nettype wire
