"""Optuna hyperparameter sweep: lambda_consistency × sdf_occ_consistency_weight.

Runs proxy training trials from the ep500 checkpoint on a manifold+occdeadzone config.

Objective (default): val_loss_near_p99 — the 99th-percentile of per-point |SDF error|
on near-surface queries. Correlation analysis (analysis/correlate_val_vs_sdf_chamfer.py)
shows this is the strongest proxy for SDF Chamfer median among all training-time stats
(within-run Spearman ρ ≈ 0.67, final-epoch ρ = 1.0 over available runs). It is computed
every val epoch with no extra overhead, unlike mc_cd_subset which requires marching cubes.

Study is persisted to SQLite — safe to kill and resume.

Usage:
    python sweep_optuna.py [options]

Options:
    --config        Base config yaml (default: chairs_both_dcgan_manifold_occdeadzone500_wt0.5.yaml)
    --proxy-epochs  Epochs per trial, counting from resume checkpoint epoch (default: 150)
    --n-trials      Total Optuna trials to run (default: 24)
    --study-name    Optuna study name (default: sweep_manifold_deadzone)
    --storage       SQLite path for study persistence (default: output/ae/sweeps/study.db)
    --objective     val metric to minimise: loss_near_p99 | sdf_sign_err | loss_near | composite
                    (default: loss_near_p99)
    --no-prune      Disable early pruning (run all proxy-epochs per trial)
    --dry-run       Print the first trial config and exit without training

Notes:
    - Each trial outputs to output/ae/sweeps/trial_<n>/
    - Checkpoints are suppressed during the sweep (only the final epoch is saved).
    - composite objective = loss_near_p99/median + 0.1 * sdf_sign_err/median across trials.
"""

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import optuna
import optuna.exceptions
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from train import main as train_main


# ── Running medians for composite normalisation ───────────────────────────────
_p99_history      = []
_sign_err_history = []


def _composite(p99: float, sign_err: float) -> float:
    _p99_history.append(p99)
    _sign_err_history.append(sign_err)
    import statistics
    p99_med = statistics.median(_p99_history)    if len(_p99_history)      > 1 else 1.0
    se_med  = statistics.median(_sign_err_history) if len(_sign_err_history) > 1 else 1.0
    return p99 / max(p99_med, 1e-8) + 0.1 * sign_err / max(se_med, 1e-8)


# ── Objective ─────────────────────────────────────────────────────────────────

def make_objective(base_cfg, proxy_epochs: int, objective_mode: str, no_prune: bool):
    def objective(trial: optuna.Trial) -> float:
        lambda_cons = trial.suggest_float('lambda_consistency',         0.05, 2.0, log=True)
        sdf_occ_wt  = trial.suggest_float('sdf_occ_consistency_weight', 0.05, 2.0, log=True)

        cfg = deepcopy(base_cfg)
        OmegaConf.update(cfg, 'decoder.lambda_consistency',           lambda_cons)
        OmegaConf.update(cfg, 'decoder.sdf_occ_consistency_weight',   sdf_occ_wt)

        trial_dir = f'output/ae/sweeps/trial_{trial.number:03d}'
        OmegaConf.update(cfg, 'output_dir', trial_dir)
        OmegaConf.update(cfg, 'log_dir',    trial_dir)
        Path(trial_dir).mkdir(parents=True, exist_ok=True)

        # Proxy run: infer resume epoch from checkpoint filename, then train for proxy_epochs more.
        import re as _re
        _m = _re.search(r'checkpoint-(\d+)', str(cfg.resume))
        resume_epoch = int(_m.group(1)) if _m else 0
        OmegaConf.update(cfg, 'train.epochs', resume_epoch + proxy_epochs)

        # Suppress intermediate checkpoints; only save at the final epoch
        OmegaConf.update(cfg, 'train.save_every', proxy_epochs + 1)
        OmegaConf.update(cfg, 'train.save_best',  False)

        print(f'\n[Trial {trial.number}] λ_cons={lambda_cons:.4f}  '
              f'sdf_occ_wt={sdf_occ_wt:.4f}  '
              f'epochs={resume_epoch}→{resume_epoch + proxy_epochs}  '
              f'dir={trial_dir}')

        last_p99       = float('inf')
        last_sign_err  = float('inf')
        last_loss_near = float('inf')

        def epoch_cb(epoch: int, val_stats: dict):
            nonlocal last_p99, last_sign_err, last_loss_near
            last_p99       = val_stats.get('loss_near_p99', last_p99)
            last_sign_err  = val_stats.get('sdf_sign_err',  last_sign_err)
            last_loss_near = val_stats.get('loss_near',     last_loss_near)

            if objective_mode == 'loss_near_p99':
                score = last_p99
            elif objective_mode == 'sdf_sign_err':
                score = last_sign_err
            elif objective_mode == 'loss_near':
                score = last_loss_near
            else:
                score = _composite(last_p99, last_sign_err)

            trial.report(score, step=epoch)

            if not no_prune and trial.should_prune():
                raise optuna.exceptions.TrialPruned(
                    f'Pruned at epoch {epoch}: score={score:.5f}')

        try:
            train_main(cfg, epoch_callback=epoch_cb)
        except optuna.exceptions.TrialPruned:
            raise

        if objective_mode == 'loss_near_p99':
            final = last_p99
        elif objective_mode == 'sdf_sign_err':
            final = last_sign_err
        elif objective_mode == 'loss_near':
            final = last_loss_near
        else:
            final = _composite(last_p99, last_sign_err)

        trial.set_user_attr('final_loss_near_p99', last_p99)
        trial.set_user_attr('final_sdf_sign_err',  last_sign_err)
        trial.set_user_attr('final_loss_near',      last_loss_near)
        trial.set_user_attr('trial_dir',            trial_dir)

        print(f'[Trial {trial.number}] DONE  loss_near_p99={last_p99:.5f}  '
              f'sdf_sign_err={last_sign_err:.5f}  objective={final:.5f}')
        return final

    return objective


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=
        'configs/chairs_both_dcgan_manifold_occdeadzone500_wt0.5.yaml')
    parser.add_argument('--proxy-epochs', type=int, default=150)
    parser.add_argument('--n-trials',     type=int, default=24)
    parser.add_argument('--study-name',   default='sweep_manifold_deadzone')
    parser.add_argument('--storage',      default='output/ae/sweeps/study.db')
    parser.add_argument('--objective',    default='loss_near_p99',
                        choices=['loss_near_p99', 'sdf_sign_err', 'loss_near', 'composite'])
    parser.add_argument('--no-prune',     action='store_true')
    parser.add_argument('--dry-run',      action='store_true')
    args = parser.parse_args()

    base_cfg = load_config(args.config)

    if args.dry_run:
        print('[dry-run] Base config:')
        print(OmegaConf.to_yaml(base_cfg))
        print(f'proxy_epochs={args.proxy_epochs}  n_trials={args.n_trials}  '
              f'objective={args.objective}')
        sys.exit(0)

    pruner = (optuna.pruners.NopPruner() if args.no_prune else
              optuna.pruners.MedianPruner(n_startup_trials=5,
                                          n_warmup_steps=20,
                                          interval_steps=5))

    storage_url = f'sqlite:///{args.storage}'
    Path(args.storage).parent.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_url,
        load_if_exists=True,
        direction='minimize',
        pruner=pruner,
    )

    print(f'Study: {args.study_name}  storage: {storage_url}')
    print(f'Existing trials: {len(study.trials)}')
    print(f'Config: {args.config}  proxy_epochs={args.proxy_epochs}  '
          f'n_trials={args.n_trials}  objective={args.objective}')

    objective_fn = make_objective(
        base_cfg, args.proxy_epochs, args.objective, args.no_prune)

    study.optimize(objective_fn, n_trials=args.n_trials)

    # ── Summary ───────────────────────────────────────────────────────────────
    print('\n' + '='*60)
    print('SWEEP COMPLETE')
    print(f'Best trial: {study.best_trial.number}')
    print(f'  lambda_consistency:         {study.best_trial.params["lambda_consistency"]:.4f}')
    print(f'  sdf_occ_consistency_weight: {study.best_trial.params["sdf_occ_consistency_weight"]:.4f}')
    print(f'  objective value:            {study.best_trial.value:.5f}')
    print(f'  final_loss_near_p99:        {study.best_trial.user_attrs.get("final_loss_near_p99", "?")}')
    print(f'  final_sdf_sign_err:         {study.best_trial.user_attrs.get("final_sdf_sign_err", "?")}')

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value)
    print(f'\nAll completed trials ({len(completed)}/{len(study.trials)}) sorted by objective:')
    print(f'{"Trial":>6}  {"λ_cons":>8}  {"sdf_occ_wt":>10}  {"objective":>10}  '
          f'{"p99":>8}  {"sign_err":>9}')
    for t in completed:
        print(f'{t.number:>6}  '
              f'{t.params["lambda_consistency"]:>8.4f}  '
              f'{t.params["sdf_occ_consistency_weight"]:>10.4f}  '
              f'{t.value:>10.5f}  '
              f'{t.user_attrs.get("final_loss_near_p99", float("nan")):>8.5f}  '
              f'{t.user_attrs.get("final_sdf_sign_err", float("nan")):>9.5f}')

    best = study.best_trial.params
    print(f'\nSuggested full-run overrides:')
    print(f'  decoder.lambda_consistency={best["lambda_consistency"]:.4f}  '
          f'decoder.sdf_occ_consistency_weight={best["sdf_occ_consistency_weight"]:.4f}')


if __name__ == '__main__':
    main()
