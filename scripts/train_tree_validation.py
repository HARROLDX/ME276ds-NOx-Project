import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from sklearn.model_selection import ParameterGrid
from nox_project.data import FEATURES,TARGET,load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

def evaluate(case):
    family,params=case
    data=load_years('.',range(2011,2016))
    train=data.loc[data.year<2015]
    val=data.loc[data.year==2015].iloc[:3692]
    model=build_model(family,params,276).fit(train[FEATURES],train[TARGET])
    return dict(family=family,params=json.dumps(params,sort_keys=True),
                train_rmse=regression_metrics(train[TARGET],model.predict(train[FEATURES]))['rmse'],
                **regression_metrics(val[TARGET],model.predict(val[FEATURES])))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description="Score the tree model settings on early 2015.")
    parser.add_argument("--out", required=True, type=Path)
    args=parser.parse_args()
    grids = {
        "random_forest":{"n_estimators":[200],"max_depth":[None,12],"min_samples_leaf":[1,5]},
        "gradient_boosting":{"n_estimators":[100,300],"learning_rate":[.05,.1],"max_depth":[2,3]}
    }
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(evaluate,[(family,params) for family in grids for params in ParameterGrid(grids[family])]))
    pd.DataFrame(rows).to_csv(args.out,index=False)
