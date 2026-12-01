//============================================================================
// tb_gl_power.v -- gate-level simulation of the post-layout netlist for
// (a) netlist-level bit-exact re-verification against the Phase-2 reference
//     sequences, and (b) VCD switching-activity capture for activity-driven
//     power analysis (OpenSTA read_power_activities).
//
// Compile against hardware/runs/<dp>/ppa/final/nl/<top>.nl.v plus the SKY130
// functional cell models. Everything is define-driven so one TB serves all
// design points (scripts/run_gl_power*.sh set the defines):
//
//   GL_TOP     top module name, e.g. cfc_top_dp2_8b_lut
//   GL_W       word width          GL_IN  input features   GL_H  hidden size
//   GL_PERIOD  clock period in ns (the signoff CLOCK_PERIOD for this dp)
//   GL_WDIR    vector directory (rtl/tb/vectors/<dp>), quoted string
//   GL_VCD     VCD output path, quoted string
//   GL_NSEQ    sequences to run (activity workload = real PhysioNet data)
//   GL_NSTEP   timesteps per sequence
//   GL_SEQ0    first sequence index (default 0) — per-sequence power runs
//              (R3) set GL_SEQ0=k, GL_NSEQ=1 to capture sequence k alone
//   GL_LSTM    define for the R1 LSTM baseline top (adds the c_in/c_out state)
//============================================================================
`timescale 1ns/1ps

`ifndef GL_SEQ0
`define GL_SEQ0 0
`endif

module tb_gl_power;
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
    integer errors = 0;

`ifdef GL_LSTM
    reg  [H*W-1:0]  c_in;
    wire [H*W-1:0]  c_out;
    `GL_TOP dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .x_in(x_in), .h_in(h_in), .c_in(c_in),
        .h_out(h_out), .c_out(c_out), .done(done)
    );
`else
    // Δt tied to 1.0 (code 5'b00001): the power workload is the real uniform-
    // sampling benchmark inference, comparable with the frozen build.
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

    task run_step;
        begin
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;
            @(posedge done);
            @(negedge clk);
        end
    endtask

    integer n, t, i;
    reg [H*W-1:0] h_exp;
`ifdef GL_LSTM
    reg [H*W-1:0] c_exp;
`endif

    initial begin
        $dumpfile(`GL_VCD);

        rst_n = 1'b0; repeat (3) @(negedge clk); rst_n = 1'b1;

        // Warm-up step (flushes X from uninitialized flops) before dumping,
        // so the VCD contains only steady-state, data-driven activity.
        h_in = {H*W{1'b0}};
`ifdef GL_LSTM
        c_in = {H*W{1'b0}};
`endif
        for (i = 0; i < IN; i = i + 1) x_in[i*W +: W] = seqx[SEQ0*N_STEP*IN + i];
        run_step;

        $dumpvars(1, dut);   // netlist is flat: depth 1 covers every net

        for (n = SEQ0; n < SEQ0 + N_SEQ; n = n + 1) begin
            h_in = {H*W{1'b0}};
`ifdef GL_LSTM
            c_in = {H*W{1'b0}};
`endif
            for (t = 0; t < N_STEP; t = t + 1) begin
                for (i = 0; i < IN; i = i + 1)
                    x_in[i*W +: W] = seqx[(n*N_STEP + t)*IN + i];
                run_step;
                for (i = 0; i < H; i = i + 1)
                    h_exp[i*W +: W] = seqh[(n*N_STEP + t)*H + i];
`ifdef GL_LSTM
                for (i = 0; i < H; i = i + 1)
                    c_exp[i*W +: W] = seqc[(n*N_STEP + t)*H + i];
                if (h_out !== h_exp || c_out !== c_exp) begin
                    errors = errors + 1;
                    $display("FAIL GL seq %0d step %0d: got h=%h c=%h exp h=%h c=%h",
                             n, t, h_out, c_out, h_exp, c_exp);
                end
                c_in = c_out;
`else
                if (h_out !== h_exp) begin
                    errors = errors + 1;
                    $display("FAIL GL seq %0d step %0d: got %h exp %h",
                             n, t, h_out, h_exp);
                end
`endif
                h_in = h_out;
            end
        end

        if (errors == 0)
            $display("PASS GL %s: %0d sequences x %0d steps bit-exact on post-layout netlist",
                     `GL_WDIR, N_SEQ, N_STEP);
        else
            $display("FAIL GL %s: %0d mismatches", `GL_WDIR, errors);
        $finish;
    end

    initial begin
        // generous bound: (NSEQ+1 warm-up) sequences x 48 steps x 2000 cycles
        #(PERIOD * 2000 * N_STEP * (N_SEQ + 1));
        $display("FAIL GL %s: TIMEOUT", `GL_WDIR);
        $finish;
    end
endmodule
