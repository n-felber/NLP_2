import argparse

import optuna
from optuna.trial import TrialState

from src.data import ROOT
from src.train import train_model


def suggest_params(trial):
    return {
        "lr": trial.suggest_categorical("lr", [1e-6, 1e-5, 1e-4, 1e-3]),
        "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 0.001, 0.01, 0.1]),
        "hidden_dropout": trial.suggest_float("hidden_dropout", 0.0, 0.3),
        "classifier_dropout": trial.suggest_float("classifier_dropout", 0.0, 0.5),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.0, 0.05, 0.1, 0.2]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--full", action="store_true", help="Retrain the top subset configurations")
    parser.add_argument("--top-k", type=int, default=3, help="Number of distinct full-data configurations")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    name = "pretrained" if args.pretrained else "random"
    stage = "full" if args.full else "subset30"
    directory = ROOT / "studies"
    directory.mkdir(exist_ok=True)
    storage = f"sqlite:///{directory / 'hpo.sqlite3'}"
    study = optuna.create_study(
        study_name=f"{name}-{stage}", storage=storage, load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=3),
        pruner=optuna.pruners.NopPruner(),
    )

    def objective(trial):
        params = suggest_params(trial)
        try:
            accuracy, checkpoint = train_model(
                args.pretrained, **params, subset=not args.full,
                run_name=f"{name}-{stage}-trial{trial.number}",
            )
        except FloatingPointError as error:
            raise optuna.TrialPruned(str(error)) from error
        trial.set_user_attr("checkpoint", checkpoint)
        return accuracy

    n_trials = args.trials
    if args.full:
        subset_study = optuna.load_study(study_name=f"{name}-subset30", storage=storage)
        ranked = sorted(subset_study.get_trials(states=(TrialState.COMPLETE,)),
                        key=lambda trial: trial.value, reverse=True)
        configs = []
        for trial in ranked:
            if trial.params not in configs:
                configs.append(trial.params)
            if len(configs) == args.top_k:
                break
        if len(configs) < args.top_k:
            raise ValueError(f"Need {args.top_k} distinct completed subset configurations")
        for params in configs:
            study.enqueue_trial(params, skip_if_exists=True)
        n_trials = len(study.get_trials(states=(TrialState.WAITING,)))

    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
    if study.get_trials(states=(TrialState.COMPLETE,)):
        print(f"Best validation accuracy: {study.best_value:.4f}")
        print(f"Best parameters: {study.best_params}")
        print(f"Checkpoint: {study.best_trial.user_attrs['checkpoint']}")


if __name__ == "__main__":
    main()
