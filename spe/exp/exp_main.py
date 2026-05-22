import os
import time
import json
import numpy as np
import torch
import torch.nn as nn

from models.spe_transformer import SPETransformer
from models.baseline_transformer import BaselineTransformer
from data.data_loader import create_dataloaders
from utils.metrics import metric
from utils.tools import EarlyStopping, set_seed, save_results
from utils.plotting import plot_dynamics


class Experiment:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.result_id = f"{args.dataset}_{args.seq_len}_{args.pred_len}_{args.mode}_{args.arch_mode}_{args.ablation}"
        self.result_path = os.path.join("results", f"{self.result_id}.json")
        self.ckpt_path = os.path.join("results", "checkpoints", f"{self.result_id}.pt")

    def run(self):
        set_seed(self.args.seed)
        self._setup_gpu()

        print(f"\n{'='*70}")
        print(f"  {self.result_id}")
        print(f"  Device: {self.device}")
        print(f"{'='*70}")

        batch_size = self.args.batch_size
        enc_in = self._resolve_enc_in()
        model = self._build_model(enc_in)
        n_params = sum(p.numel() for p in model.parameters())
        arch_summary = self._architecture_summary(model, enc_in)
        param_summary = self._parameter_summary(model)
        fair_hparams = self._fair_hyperparameter_summary(enc_in, n_params)
        print(f"  Params: {n_params:,}")
        print(f"  Arch: {arch_summary}")

        if self.args.report_params_only:
            report = {
                "dataset": self.args.dataset,
                "seq_len": self.args.seq_len,
                "pred_len": self.args.pred_len,
                "mode": self.args.mode,
                "arch_mode": self.args.arch_mode,
                "ablation": self.args.ablation,
                "enc_in": enc_in,
                "batch_size": batch_size,
                "architecture": arch_summary,
                "fair_hyperparameters": fair_hparams,
                "parameter_summary": param_summary,
                "n_params": n_params,
            }
            print(json.dumps(report, indent=2))
            return report

        if os.path.exists(self.result_path) and not getattr(self.args, "force", False):
            print(f"[SKIP] {self.result_id} — already exists")
            with open(self.result_path) as f:
                return json.load(f)

        train_loader, val_loader, test_loader, _ = create_dataloaders(
            self.args.dataset, self.args.seq_len, self.args.pred_len,
            self.args.mode, batch_size, num_workers=self.args.num_workers,
        )
        print(f"  enc_in={enc_in} | train={len(train_loader.dataset)} "
              f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

        if self.args.ablation == "baseline":
            try:
                model = torch.compile(model, mode="reduce-overhead")
                print("  torch.compile: enabled")
            except Exception as e:
                print(f"  torch.compile: skipped ({e})")
        else:
            print("  torch.compile: skipped (complex FFT ops)")

        optimizer = torch.optim.AdamW(self._param_groups(model))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.args.max_epochs, eta_min=1e-6
        )
        criterion = nn.MSELoss()
        early_stop = EarlyStopping(self.args.patience, self.args.min_delta, self.ckpt_path)

        history = {
            "train_loss_history": [], "val_loss_history": [],
            "n1_filter_norms_history": [], "n2_band_importance_history": [],
            "n3_alpha_history": [], "n3_gate_history": [],
        }

        t_start = time.time()

        for epoch in range(1, self.args.max_epochs + 1):
            t0 = time.time()

            train_loss = self._train_epoch(model, train_loader, criterion, optimizer)
            val_loss = self._eval_epoch(model, val_loader, criterion)
            scheduler.step()

            diag = model.get_diagnostics()
            self._record(history, train_loss, val_loss, diag)

            elapsed = time.time() - t0
            if epoch <= 3 or epoch % max(1, self.args.max_epochs // 10) == 0:
                print(f"  Epoch {epoch:3d}/{self.args.max_epochs} | "
                      f"train={train_loss:.6f} val={val_loss:.6f} | {elapsed:.1f}s")

            early_stop(val_loss, model)
            if early_stop.early_stop:
                print(f"  Early stopping at epoch {epoch}")
                break

        training_time = time.time() - t_start
        early_stop.load_best(model)
        mae, mse, rmse, mape, mspe = self._test(model, test_loader)
        print(f"  RESULT: MAE={mae:.6f} MSE={mse:.6f} RMSE={rmse:.6f} "
              f"MAPE={mape:.6f} MSPE={mspe:.6f} time={training_time:.0f}s")

        result = {
            "dataset": self.args.dataset,
            "seq_len": self.args.seq_len,
            "pred_len": self.args.pred_len,
            "mode": self.args.mode,
            "arch_mode": self.args.arch_mode,
            "ablation": self.args.ablation,
            "variant": {"full": "Full", "no_n1": "w/o N1",
                        "no_n2": "w/o N2", "no_n3": "w/o N3",
                        "baseline": "Baseline"}[self.args.ablation],
            "test_mae": mae,
            "test_mse": mse,
            "test_rmse": rmse,
            "test_mape": mape,
            "test_mspe": mspe,
            "best_epoch": len(history["train_loss_history"]) - early_stop.counter,
            "total_epochs": len(history["train_loss_history"]),
            "training_time_seconds": training_time,
            "n_params": n_params,
            "batch_size": batch_size,
            "architecture": arch_summary,
            "fair_hyperparameters": fair_hparams,
            "parameter_summary": param_summary,
        }
        result.update(history)

        save_results(result, self.result_path)

        try:
            plot_dynamics(result, os.path.join("results",
                          f"{self.result_id}_dynamics.png"))
        except Exception as e:
            print(f"  Plot failed: {e}")

        return result

    def _build_model(self, enc_in):
        if self.args.ablation == "baseline":
            use_cross_variate_control = self.args.arch_mode == "fair" and self.args.mode == "M" and enc_in > 1
            return BaselineTransformer(
                seq_len=self.args.seq_len, pred_len=self.args.pred_len,
                enc_in=enc_in, d_model=self.args.d_model, d_ff=self.args.d_ff,
                n_layers=self.args.n_layers, n_heads=self.args.n_heads,
                dropout=self.args.dropout,
                use_cross_variate_control=use_cross_variate_control,
                arch_mode=self.args.arch_mode,
            ).to(self.device)
        return SPETransformer(
            seq_len=self.args.seq_len, pred_len=self.args.pred_len,
            enc_in=enc_in, d_model=self.args.d_model, d_ff=self.args.d_ff,
            n_layers=self.args.n_layers, n_heads=self.args.n_heads,
            n_filter_scales=self.args.n_filter_scales,
            n_freq_bands=self.args.n_freq_bands, dropout=self.args.dropout,
            ablation=self.args.ablation, arch_mode=self.args.arch_mode,
        ).to(self.device)

    def _resolve_enc_in(self):
        mapping = {
            "ETTh1": 7,
            "ETTm1": 7,
            "Electricity": 321,
            "Weather": 21,
        }
        return 1 if self.args.mode == "S" else mapping[self.args.dataset]

    def _architecture_summary(self, model, enc_in):
        if hasattr(model, "get_architecture_summary"):
            return model.get_architecture_summary()
        return {
            "arch_mode": self.args.arch_mode,
            "n1_type": "linear_embedding",
            "n2_type": "temporal_self_attention",
            "n3_type": "vanilla_cross_variate" if self.args.arch_mode == "fair" and self.args.mode == "M" and enc_in > 1 else "none",
        }

    def _parameter_summary(self, model):
        buckets = {"revin": 0, "stem": 0, "temporal": 0, "cross_variate": 0, "head": 0, "other": 0}
        for name, p in model.named_parameters():
            n = p.numel()
            if "revin" in name:
                buckets["revin"] += n
            elif any(key in name for key in ["input_embed", "input_proj"]):
                buckets["stem"] += n
            elif any(key in name for key in ["n3_layers", "cross_variate_layers"]):
                buckets["cross_variate"] += n
            elif any(key in name for key in ["n2_layers", "layers."]):
                buckets["temporal"] += n
            elif any(key in name for key in ["final_norm", "temporal_proj", "channel_proj"]):
                buckets["head"] += n
            else:
                buckets["other"] += n
        buckets["total"] = sum(p.numel() for p in model.parameters())
        buckets["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return buckets

    def _fair_hyperparameter_summary(self, enc_in, n_params):
        summary = {
            "seq_len": self.args.seq_len,
            "pred_len": self.args.pred_len,
            "d_model": self.args.d_model,
            "d_ff": self.args.d_ff,
            "n_layers": self.args.n_layers,
            "n_heads": self.args.n_heads,
            "n_filter_scales": self.args.n_filter_scales,
            "n_freq_bands": self.args.n_freq_bands,
            "top_k_freqs": 32,
            "n_sub_bands": 4,
            "n1_kernel_size": 3,
            "n1_dilations": [1, 2, 4, 8][:self.args.n_filter_scales],
            "dropout": self.args.dropout,
            "lr": self.args.lr,
            "weight_decay": self.args.weight_decay,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "scheduler_eta_min": 1e-6,
            "loss": "MSE",
            "gate_lr": 1e-3,
            "gate_weight_decay": 1e-3,
            "filter_weight_decay": 0.0,
            "max_epochs": self.args.max_epochs,
            "patience": self.args.patience,
            "grad_clip": self.args.grad_clip,
            "seed": self.args.seed,
            "batch_size": self.args.batch_size,
            "enc_in": enc_in,
            "n_params": n_params,
            "fft_precision": "float32",
            "mixed_precision": "bfloat16",
            "num_workers": self.args.num_workers,
            "pin_memory": True,
            "persistent_workers": True,
            "alpha_raw_init": 0.0,
            "gate_raw_init": 0.0,
            "n2_amp_init": 1.0,
            "n2_phase_init": 0.0,
            "matched_capacity_note": "Fair report keeps shared scaffold and stronger control modules; if stricter budget matching is needed, tune d_model after comparing realized parameter counts.",
        }
        if self.args.arch_mode == "fair":
            summary["fair_definition"] = {
                "baseline_s": "LinearEmbedding + temporal MHSA + shared head",
                "baseline_m": "LinearEmbedding + temporal MHSA + vanilla cross-variate attention + shared head",
                "full": "N1 + N2 + N3",
                "no_n1": "LinearEmbedding + N2 + N3",
                "no_n2": "N1 + temporal self-attention + N3",
                "no_n3": "N1 + N2 + vanilla cross-variate attention",
            }
            summary["matched_capacity_suggestion"] = self._matched_capacity_suggestion(enc_in, n_params)
        return summary

    def _matched_capacity_suggestion(self, enc_in, target_params):
        candidate_dims = [d for d in range(16, 257, 8) if d % self.args.n_heads == 0 and d % self.args.n_filter_scales == 0]
        best = None
        original_d_model = self.args.d_model
        original_d_ff = self.args.d_ff
        for d_model in candidate_dims:
            d_ff = d_model * 2
            if self.args.ablation == "baseline":
                use_cross_variate_control = self.args.arch_mode == "fair" and self.args.mode == "M" and enc_in > 1
                candidate = BaselineTransformer(
                    seq_len=self.args.seq_len,
                    pred_len=self.args.pred_len,
                    enc_in=enc_in,
                    d_model=d_model,
                    d_ff=d_ff,
                    n_layers=self.args.n_layers,
                    n_heads=self.args.n_heads,
                    dropout=self.args.dropout,
                    use_cross_variate_control=use_cross_variate_control,
                    arch_mode=self.args.arch_mode,
                )
            else:
                candidate = SPETransformer(
                    seq_len=self.args.seq_len,
                    pred_len=self.args.pred_len,
                    enc_in=enc_in,
                    d_model=d_model,
                    d_ff=d_ff,
                    n_layers=self.args.n_layers,
                    n_heads=self.args.n_heads,
                    n_filter_scales=self.args.n_filter_scales,
                    n_freq_bands=self.args.n_freq_bands,
                    dropout=self.args.dropout,
                    ablation=self.args.ablation,
                    arch_mode=self.args.arch_mode,
                )
            params = sum(p.numel() for p in candidate.parameters())
            delta = abs(params - target_params)
            record = {
                "d_model": d_model,
                "d_ff": d_ff,
                "n_params": params,
                "delta_from_target": delta,
            }
            if best is None or record["delta_from_target"] < best["delta_from_target"]:
                best = record
        self.args.d_model = original_d_model
        self.args.d_ff = original_d_ff
        return best

    def _setup_gpu(self):
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("medium")

    def _param_groups(self, model):
        filter_p, gate_p, main_p = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "input_embed" in name and "conv" in name:
                filter_p.append(p)
            elif any(kw in name for kw in [
                "band_importance_logits", "alpha_raw", "gate_raw",
                "band_weights", "band_projections",
            ]):
                gate_p.append(p)
            else:
                main_p.append(p)
        groups = [
            {"params": main_p, "lr": self.args.lr, "weight_decay": self.args.weight_decay},
        ]
        if filter_p:
            groups.append({"params": filter_p, "lr": self.args.lr, "weight_decay": 0.0})
        if gate_p:
            groups.append({"params": gate_p, "lr": 1e-3, "weight_decay": 1e-3})
        return groups

    def _record(self, history, train_loss, val_loss, diag):
        history["train_loss_history"].append(train_loss)
        history["val_loss_history"].append(val_loss)
        n1 = diag.get("n1_filter_norms", [])
        history["n1_filter_norms_history"].append(n1 if n1 else [])
        bi_all = []
        for k, v in sorted(diag.items()):
            if "band_importance" in k:
                bi_all = v
                break
        history["n2_band_importance_history"].append(bi_all if bi_all else [])
        alpha = None
        gate = None
        for k, v in diag.items():
            if "alpha" in k:
                alpha = v
            if "gate" in k:
                gate = v
        history["n3_alpha_history"].append(alpha)
        history["n3_gate_history"].append(gate)

    def _train_epoch(self, model, loader, criterion, optimizer):
        model.train()
        total, n = 0.0, 0
        for bx, by in loader:
            bx = bx.to(self.device, non_blocking=True)
            by = by.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                pred = model(bx)
                loss = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
            optimizer.step()
            total += loss.item()
            n += 1
        return total / max(n, 1)

    @torch.no_grad()
    def _eval_epoch(self, model, loader, criterion):
        model.eval()
        total, n = 0.0, 0
        for bx, by in loader:
            bx = bx.to(self.device, non_blocking=True)
            by = by.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                pred = model(bx)
                loss = criterion(pred, by)
            total += loss.item()
            n += 1
        return total / max(n, 1)

    @torch.no_grad()
    def _test(self, model, loader):
        model.eval()
        preds, trues = [], []
        for bx, by in loader:
            bx = bx.to(self.device, non_blocking=True)
            by = by.to(self.device, non_blocking=True)
            pred = model(bx)
            preds.append(pred.float().cpu().numpy())
            trues.append(by.float().cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        return metric(preds, trues)
