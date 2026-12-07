import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y, prediction):
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite predictions")
    # MAE 是平均绝对偏差；RMSE 对少数大偏差更敏感；R² 的比较基准是该评估集的均值。
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(root_mean_squared_error(y, prediction)),
        "r2": float(r2_score(y, prediction)),
    }
