"""Compare four MLP structures and sensor sets, select weak L2, and test by year."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from nox_project.data import FEATURES, TARGET, load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

YEARS = tuple(range(2011, 2016))
SEEDS = (276, 277, 278)
WIDTHS = ((8,), (32,), (64,), (64, 32))
OMISSIONS = ((), ("AFDP",), ("CDP",), ("AFDP", "CDP"))
PENALTIES = (0, .0001, .0005, .001, .003, .005, .01, .03, .05, .1)
BASE_ALPHA = .01


def load_splits(root):
    data = load_years(root, YEARS)
    history = data.loc[data.year.lt(2015)]
    last = data.loc[data.year.eq(2015)]
    early, late = last.iloc[:len(last)//2], last.iloc[len(last)//2:]
    splits = {
        "validation": (history, early),
        "late2015": (pd.concat([history, early]), late),
    }
    for year in YEARS:
        held = data.year.eq(year)
        splits[str(year)] = (data.loc[~held], data.loc[held])
    return splits


def evaluate(task):
    root, out, split, widths, omitted, alpha, seed = task
    key = sha256(json.dumps(task[2:]).encode()).hexdigest()[:20]
    checkpoint = Path(out) / "fits" / f"{key}.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text())
    train, held = load_splits(root)[split]
    features = [feature for feature in FEATURES if feature not in omitted]
    model = build_model("mlp", {"hidden_layer_sizes": widths, "alpha": alpha}, seed)
    model.fit(train[features], train[TARGET])
    row = {
        "split": split, "widths": "-".join(map(str, widths)),
        "omitted": "+".join(omitted) or "none", "alpha": alpha, "seed": seed,
        "train_rows": len(train), "holdout_rows": len(held),
        "train_rmse": regression_metrics(train[TARGET], model.predict(train[features]))["rmse"],
        **regression_metrics(held[TARGET], model.predict(held[features])),
    }
    temp = checkpoint.with_suffix(".tmp")
    temp.write_text(json.dumps(row))
    temp.replace(checkpoint)
    print(row, flush=True)
    return row


def run(root, out, workers):
    (out / "fits").mkdir(parents=True, exist_ok=True)

    def tasks(split, combinations, seeds=(276,)):
        return [(str(root), str(out), split, widths, omitted, alpha, seed)
                for widths, omitted, alpha in combinations for seed in seeds]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        grid = [(w, o, BASE_ALPHA) for w in WIDTHS for o in OMISSIONS]
        # 选结构、输入和 L2 只看前半 2015 验证分数。后半段另外报告各组合的表现。
        validation = list(pool.map(evaluate, tasks("validation", grid)))
        cutoff = min(validation, key=lambda row: row["rmse"])
        widths = tuple(map(int, cutoff["widths"].split("-")))
        omitted = () if cutoff["omitted"] == "none" else tuple(cutoff["omitted"].split("+"))
        sweep = [(widths, omitted, alpha) for alpha in PENALTIES]
        penalties = list(pool.map(evaluate, tasks("validation", sweep)))
        selected = min((row for row in penalties if row["alpha"] > 0), key=lambda row: row["rmse"])
        selected_alpha = selected["alpha"]
        zero = next(row for row in penalties if row["alpha"] == 0)
        (out / "selection.json").write_text(json.dumps({
            "grid_best": cutoff, "selected_positive": selected, "zero_control": zero,
            "overall_l2_best": min(penalties, key=lambda row: row["rmse"]),
        }, indent=2))
        test = list(pool.map(evaluate, tasks("late2015", grid)))
        test_penalties = list(pool.map(evaluate, tasks("late2015", sweep)))
        # 每次留一整年，按固定结构、输入和非零惩罚独立重训三个种子。
        folds = [task for year in YEARS for task in tasks(str(year), [(widths, omitted, selected_alpha)], SEEDS)]
        cross = list(pool.map(evaluate, folds))

    for name, rows in (("sensor-grid", validation + test), ("l2-sweep", penalties + test_penalties),
                       ("cross-year", cross)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve(), args.workers)
