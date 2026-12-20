"""Replay a short in-memory Optuna study from numeric validation scores."""

import sys

import optuna


def suggest(seed, scores):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=991 + seed, n_startup_trials=5)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({"m1": 1.0, "m2": 1.0, "m3": 1.0})
    for i in range(len(scores) + 1):
        trial = study.ask()
        factors = [trial.suggest_float(k, 0.04, 4.0, log=True) for k in ("m1", "m2", "m3")]
        if i == len(scores):
            return factors
        study.tell(trial, scores[i])


if __name__ == "__main__":
    print(" ".join("%.17g" % m for m in suggest(int(sys.argv[1]), list(map(float, sys.argv[2:])))))
