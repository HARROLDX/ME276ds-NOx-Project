"""Course models with preprocessing enclosed in each estimator."""

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(name, params, seed):
    options = dict(params)
    if name == "ols":
        # OLS 学习截距和每项读数的系数，使训练残差平方和最小。
        estimator = LinearRegression(**options)
    elif name == "ridge":
        estimator = Ridge(**options)
    elif name == "lasso":
        estimator = Lasso(max_iter=20000, **options)
    elif name == "random_forest":
        # n_estimators 指树的棵数，max_depth 限制深度。每棵树按有放回抽样建树，预测取平均。
        return RandomForestRegressor(random_state=seed, n_jobs=1, **options)
    elif name == "gradient_boosting":
        # 依次加树拟合前一轮的残差；learning_rate 控制每棵树对最终预测的贡献。
        return GradientBoostingRegressor(random_state=seed, **options)
    elif name == "mlp":
        if "hidden_layer_sizes" in options:
            options["hidden_layer_sizes"] = tuple(options["hidden_layer_sizes"])
        # hidden_layer_sizes 决定各隐藏层宽度。alpha 惩罚大权重；种子控制初始化和样本打乱。
        # max_iter 是训练轮数上限；early_stopping=False 不从训练数据另切内部验证集。
        estimator = MLPRegressor(random_state=seed, early_stopping=False, max_iter=500, **options)
    else:
        raise ValueError(f"Unknown model: {name}")
    # 每次调用 fit 才用该训练窗口拟合输入均值与标准差。测试时直接用训练所得的参数。
    pipeline = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    if name == "mlp":
        # MLP 同时标准化目标以利于优化；predict 自动反变换，误差仍按 mg/m³ 计算。
        return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
    return pipeline
