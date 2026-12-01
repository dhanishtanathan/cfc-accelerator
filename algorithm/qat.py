"""
qat.py — R5-2: quantization-aware training (STE) for the CfC design points.

Method
------
A torch reimplementation of the backbone-free CfC cell (same equations as
cfc_common.cell_step) with straight-through-estimator fake quantization of
weights, MAC outputs, and activations at a target design point's Q(I).(F)
grid, including the word-width saturation clamp. The STE passes identity
gradients through round+clamp (the classic estimator), so training sees the
quantization error while gradients flow.

Faithfulness note: the fake-quant forward mirrors the fixed-point contract's
grid and ranges but is NOT bit-exact to the integer pipeline (LUT binning is
approximated by output quantization). Therefore every reported number below
comes from re-running the REAL integer pipeline (fixedpoint.py) on the
QAT-trained weights — i.e. "QAT" rows are exact hardware numbers, the same
evaluation used for PTQ rows.

Protocol: initialize from the frozen-seed float checkpoint, fine-tune
EPOCHS_FT epochs at LR_FT (train split only, model selection on val exactly
as the baseline), evaluate once on test. Both benchmarks; design points
dp2/dp4/dp5 (8-bit control + the two 4-bit points the claim is about).

Outputs:
    models/qat_<bench>_<dp>.npz     float weights after QAT
    results/qat_results.json        PTQ vs QAT columns, exact integer eval
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C
import har_common as HC
import fixedpoint as fx
import quantize_sweep as qs
import har_benchmark as HB

EPOCHS_FT = int(os.environ.get("QAT_EPOCHS", 30))
LR_FT = 1e-3
BATCH = {"physionet": 128, "har": 64}
QAT_POINTS = ["dp2_8b_lut", "dp4_4b_pwl", "dp5_4b_lut"]


class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, F, qmin, qmax):
        q = torch.round(x * (1 << F))
        return torch.clamp(q, qmin, qmax) / (1 << F)

    @staticmethod
    def backward(ctx, g):
        return g, None, None, None


def fq(x, cfg):
    """Fake-quantize to the design point's grid, STE identity gradient."""
    return _STE.apply(x, cfg.F, cfg.qmin, cfg.qmax)


class QATCfC(nn.Module):
    """Backbone-free CfC with fake-quant STE forward at one design point."""

    def __init__(self, Wf, cfg):
        super().__init__()
        self.cfg = cfg
        for k in ["W1", "b1", "W2", "b2", "Wa", "ba", "Wb", "bb", "Wo", "bo"]:
            self.register_parameter(
                k, nn.Parameter(torch.tensor(np.asarray(Wf[k]),
                                             dtype=torch.float32)))
        self.H = int(Wf["hidden_size"])

    def _tanh(self, z):
        if self.cfg.nonlin == "pwl":
            return torch.clamp(z, -1.0, 1.0)          # hard-tanh
        return torch.tanh(z)

    def _sig(self, z):
        if self.cfg.nonlin == "pwl":
            return torch.clamp(0.5 + z / 4.0, 0.0, 1.0)  # hard-sigmoid
        return torch.sigmoid(z)

    def forward(self, x):                             # x [B, T, IN]
        cfg = self.cfg
        Wq = {k: fq(getattr(self, k), cfg)
              for k in ["W1", "b1", "W2", "b2", "Wa", "ba", "Wb", "bb",
                        "Wo", "bo"]}
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, dtype=x.dtype, device=x.device)
        xq = fq(x, cfg)
        for t in range(T):
            xin = torch.cat([xq[:, t, :], h], dim=1)
            p1 = fq(xin @ Wq["W1"].T + Wq["b1"], cfg)     # MAC requant+sat
            p2 = fq(xin @ Wq["W2"].T + Wq["b2"], cfg)
            ta = fq(xin @ Wq["Wa"].T + Wq["ba"], cfg)
            tb = fq(xin @ Wq["Wb"].T + Wq["bb"], cfg)
            ti = fq(self._sig(fq(ta + tb, cfg)), cfg)     # ts == 1
            ff1 = fq(self._tanh(p1), cfg)
            ff2 = fq(self._tanh(p2), cfg)
            h = fq(ff1 + ti * (ff2 - ff1), cfg)           # M2 blend form
        logit = h @ Wq["Wo"].T + Wq["bo"]
        return logit.squeeze(-1) if logit.shape[-1] == 1 else logit


def _weights_from_model(m, Wf):
    out = {k: getattr(m, k).detach().numpy().astype(np.float64)
           for k in ["W1", "b1", "W2", "b2", "Wa", "ba", "Wb", "bb",
                     "Wo", "bo"]}
    out["hidden_size"] = Wf["hidden_size"]
    out["input_size"] = Wf["input_size"]
    return out


def _int_eval_physionet(Wf, cfg, ds):
    Wq = fx.quantize_weights(Wf, cfg)
    luts = fx.make_luts(cfg)
    Xf = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)
    logits = qs.brun(Wq, fx.to_fixed(Xf, cfg), cfg, luts).astype(np.float64)
    return qs.metrics(y, logits)


def _int_eval_har(Wf, cfg, ds):
    Wq = fx.quantize_weights(Wf, cfg)
    luts = fx.make_luts(cfg)
    Xf = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)
    logits = HB.brun_multi(Wq, fx.to_fixed(Xf, cfg), cfg,
                           luts).astype(np.float64)
    return HC.multiclass_metrics(y, logits)


def run_bench(bench):
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    if bench == "physionet":
        Wf = dict(np.load(os.path.join(C.MODELS_DIR,
                                       "cfc_baseline_weights.npz")))
        ds = C.load_dataset()
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(ds["pos_weight"]))
        ytr = ds["y_train"]
        int_eval, sel_key = _int_eval_physionet, "auroc"
    else:
        Wf = dict(np.load(os.path.join(C.MODELS_DIR, "har_cfc_weights.npz")))
        ds = HC.load_dataset()
        loss_fn = nn.CrossEntropyLoss()
        ytr = ds["y_train"]
        int_eval, sel_key = _int_eval_har, "balanced_accuracy"

    out = {}
    for cfg in fx.DESIGN_POINTS():
        if cfg.name not in QAT_POINTS:
            continue
        ptq = int_eval(Wf, cfg, ds)

        model = QATCfC(Wf, cfg)
        opt = torch.optim.Adam(model.parameters(), lr=LR_FT,
                               weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=EPOCHS_FT)
        xtr = ds["x_train"]
        best_sel, best_W = -1.0, None
        for ep in range(EPOCHS_FT):
            model.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(xtr), BATCH[bench]):
                idx = perm[i:i + BATCH[bench]]
                opt.zero_grad()
                loss = loss_fn(model(xtr[idx]), ytr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            # model selection on val, through the REAL integer pipeline
            Wcur = _weights_from_model(model, Wf)
            Wq = fx.quantize_weights(Wcur, cfg)
            luts = fx.make_luts(cfg)
            Xv = ds["x_val"].numpy().astype(np.float64)
            yv = ds["y_val"].numpy().astype(np.int64)
            if bench == "physionet":
                lv = qs.brun(Wq, fx.to_fixed(Xv, cfg), cfg,
                             luts).astype(np.float64)
                v = qs.metrics(yv, lv)[sel_key]
            else:
                lv = HB.brun_multi(Wq, fx.to_fixed(Xv, cfg), cfg,
                                   luts).astype(np.float64)
                v = HC.multiclass_metrics(yv, lv)[sel_key]
            if v > best_sel:
                best_sel, best_W = v, Wcur
        qat = int_eval(best_W, cfg, ds)
        np.savez(os.path.join(C.MODELS_DIR, f"qat_{bench}_{cfg.name}.npz"),
                 **best_W)
        out[cfg.name] = {"ptq": {k: round(float(v), 4)
                                 for k, v in ptq.items()},
                         "qat": {k: round(float(v), 4)
                                 for k, v in qat.items()},
                         "best_val_sel": round(float(best_sel), 4)}
        print(f"[{bench}] {cfg.name}: PTQ {sel_key}={ptq[sel_key]:.4f}  "
              f"QAT {sel_key}={qat[sel_key]:.4f}")
    return out


def main():
    results = {"epochs_ft": EPOCHS_FT, "lr_ft": LR_FT,
               "protocol": ("init from frozen-seed float checkpoint; STE "
                            "fake-quant fine-tune on train split; selection "
                            "on val via exact integer pipeline; single test "
                            "eval via exact integer pipeline"),
               "benchmarks": {}}
    for bench in ["physionet", "har"]:
        results["benchmarks"][bench] = run_bench(bench)
    with open(os.path.join(C.RESULTS_DIR, "qat_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote results/qat_results.json")


if __name__ == "__main__":
    main()
