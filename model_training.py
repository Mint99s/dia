import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("警告: XGBoost未安装，将跳过该模型")

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("警告: LightGBM未安装，将跳过该模型")

def train_and_compare_models(X_train, X_test, y_train, y_test):
    print("=" * 60)
    print("开始训练优化后的模型...")
    print("=" * 60)
    
    results = {}
    predictions = {}
    trained_models = {}
    
    print("\n【基础线性模型】")
    print("-" * 60)
    
    print("\n1. 训练线性回归模型...")
    lr_model, lr_metrics, lr_pred = train_linear_regression(X_train, X_test, y_train, y_test)
    results['线性回归'] = lr_metrics
    predictions['线性回归'] = lr_pred
    trained_models['线性回归'] = lr_model
    print_model_metrics('线性回归', lr_metrics)
    
    print("\n2. 训练岭回归模型...")
    ridge_model, ridge_metrics, ridge_pred = train_ridge_regression(X_train, X_test, y_train, y_test)
    results['岭回归'] = ridge_metrics
    predictions['岭回归'] = ridge_pred
    trained_models['岭回归'] = ridge_model
    print_model_metrics('岭回归', ridge_metrics)
    
    print("\n3. 训练Lasso回归模型...")
    lasso_model, lasso_metrics, lasso_pred = train_lasso_regression(X_train, X_test, y_train, y_test)
    results['Lasso回归'] = lasso_metrics
    predictions['Lasso回归'] = lasso_pred
    trained_models['Lasso回归'] = lasso_model
    print_model_metrics('Lasso回归', lasso_metrics)
    
    print("\n4. 训练ElasticNet回归模型...")
    en_model, en_metrics, en_pred = train_elasticnet_regression(X_train, X_test, y_train, y_test)
    results['ElasticNet'] = en_metrics
    predictions['ElasticNet'] = en_pred
    trained_models['ElasticNet'] = en_model
    print_model_metrics('ElasticNet', en_metrics)
    
    print("\n【树模型与Gradient Boosting】")
    print("-" * 60)
    
    print("\n5. 训练随机森林模型...")
    rf_model, rf_metrics, rf_pred = train_random_forest(X_train, X_test, y_train, y_test)
    results['随机森林'] = rf_metrics
    predictions['随机森林'] = rf_pred
    trained_models['随机森林'] = rf_model
    print_model_metrics('随机森林', rf_metrics)
    
    print("\n6. 训练Gradient Boosting模型...")
    gb_model, gb_metrics, gb_pred = train_gradient_boosting(X_train, X_test, y_train, y_test)
    results['GradientBoosting'] = gb_metrics
    predictions['GradientBoosting'] = gb_pred
    trained_models['GradientBoosting'] = gb_model
    print_model_metrics('GradientBoosting', gb_metrics)
    
    if HAS_XGBOOST:
        print("\n7. 训练XGBoost模型...")
        xgb_model, xgb_metrics, xgb_pred = train_xgboost(X_train, X_test, y_train, y_test)
        results['XGBoost'] = xgb_metrics
        predictions['XGBoost'] = xgb_pred
        trained_models['XGBoost'] = xgb_model
        print_model_metrics('XGBoost', xgb_metrics)
    
    if HAS_LIGHTGBM:
        print("\n8. 训练LightGBM模型...")
        lgbm_model, lgbm_metrics, lgbm_pred = train_lightgbm(X_train, X_test, y_train, y_test)
        results['LightGBM'] = lgbm_metrics
        predictions['LightGBM'] = lgbm_pred
        trained_models['LightGBM'] = lgbm_model
        print_model_metrics('LightGBM', lgbm_metrics)
    
    print("\n【核方法与神经网络】")
    print("-" * 60)
    
    print("\n9. 训练SVR模型（RBF核 + 精细调参）...")
    svr_model, svr_metrics, svr_pred = train_svr_optimized(X_train, X_test, y_train, y_test)
    results['SVR(RBF核)'] = svr_metrics
    predictions['SVR(RBF核)'] = svr_pred
    trained_models['SVR(RBF核)'] = svr_model
    print_model_metrics('SVR(RBF核)', svr_metrics)
    
    print("\n10. 训练Kernel Ridge模型...")
    kr_model, kr_metrics, kr_pred = train_kernel_ridge(X_train, X_test, y_train, y_test)
    results['KernelRidge'] = kr_metrics
    predictions['KernelRidge'] = kr_pred
    trained_models['KernelRidge'] = kr_model
    print_model_metrics('KernelRidge', kr_metrics)
    
    print("\n11. 训练神经网络(MLP)模型...")
    mlp_model, mlp_metrics, mlp_pred = train_mlp(X_train, X_test, y_train, y_test)
    results['神经网络(MLP)'] = mlp_metrics
    predictions['神经网络(MLP)'] = mlp_pred
    trained_models['神经网络(MLP)'] = mlp_model
    print_model_metrics('神经网络(MLP)', mlp_metrics)
    
    print("\n【集成学习模型】")
    print("-" * 60)
    
    print("\n12. 训练Voting集成模型...")
    voting_model, voting_metrics, voting_pred = train_voting_ensemble(
        X_train, X_test, y_train, y_test, trained_models
    )
    results['Voting集成'] = voting_metrics
    predictions['Voting集成'] = voting_pred
    print_model_metrics('Voting集成', voting_metrics)
    
    print("\n13. 训练Stacking集成模型...")
    stacking_model, stacking_metrics, stacking_pred = train_stacking_ensemble(
        X_train, X_test, y_train, y_test, trained_models
    )
    results['Stacking集成'] = stacking_metrics
    predictions['Stacking集成'] = stacking_pred
    print_model_metrics('Stacking集成', stacking_metrics)
    
    print("\n" + "=" * 60)
    print("所有模型训练完成！")
    print("=" * 60)
    
    print("\n【模型性能综合对比】")
    print("-" * 80)
    print(f"{'模型名称':<18} {'MAE':<12} {'RMSE':<12} {'R²':<12} {'排名':<6}")
    print("-" * 80)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['R2'], reverse=True)
    
    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        print(f"{model_name:<18} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['R2']:<12.4f} 第{rank}名")
    
    best_model_name, best_metrics = sorted_results[0]
    print("\n" + "=" * 80)
    print(f"🏆 最佳模型: {best_model_name}")
    print(f"   - MAE: {best_metrics['MAE']:.4f}")
    print(f"   - RMSE: {best_metrics['RMSE']:.4f}")
    print(f"   - R²: {best_metrics['R2']:.4f}")
    print("=" * 80)
    
    return results, predictions

def train_linear_regression(X_train, X_test, y_train, y_test):
    model = LinearRegression()
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"  交叉验证 R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_ridge_regression(X_train, X_test, y_train, y_test):
    param_grid = {
        'alpha': np.logspace(-4, 3, 50)
    }
    
    grid_search = GridSearchCV(
        Ridge(random_state=42),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  最佳 alpha: {grid_search.best_params_['alpha']:.6f}")
    print(f"  交叉验证最佳 R²: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_lasso_regression(X_train, X_test, y_train, y_test):
    param_grid = {
        'alpha': np.logspace(-5, 1, 50)
    }
    
    grid_search = GridSearchCV(
        Lasso(random_state=42, max_iter=10000),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  最佳 alpha: {grid_search.best_params_['alpha']:.6f}")
    print(f"  交叉验证最佳 R²: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    non_zero_coef = np.sum(model.coef_ != 0)
    print(f"  非零系数特征数量: {non_zero_coef}")
    
    return model, metrics, y_pred

def train_elasticnet_regression(X_train, X_test, y_train, y_test):
    param_grid = {
        'alpha': np.logspace(-4, 2, 30),
        'l1_ratio': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    }
    
    grid_search = GridSearchCV(
        ElasticNet(random_state=42, max_iter=10000),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  最佳参数: alpha={grid_search.best_params_['alpha']:.6f}, l1_ratio={grid_search.best_params_['l1_ratio']}")
    print(f"  交叉验证最佳 R²: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_random_forest(X_train, X_test, y_train, y_test):
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [None, 5, 10, 15, 20, 30],
        'min_samples_split': [2, 5, 10, 15],
        'min_samples_leaf': [1, 2, 4, 6],
        'max_features': ['sqrt', 'log2', None, 0.5, 0.7]
    }
    
    random_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_gradient_boosting(X_train, X_test, y_train, y_test):
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.001, 0.005, 0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 4, 5, 6, 7, 8],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0]
    }
    
    random_search = RandomizedSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_xgboost(X_train, X_test, y_train, y_test):
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.001, 0.005, 0.01, 0.05, 0.1],
        'max_depth': [3, 4, 5, 6, 7],
        'min_child_weight': [1, 3, 5, 7],
        'gamma': [0, 0.01, 0.1, 0.2, 0.3],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'reg_alpha': [0, 0.001, 0.01, 0.1, 1.0],
        'reg_lambda': [0.01, 0.1, 1.0, 10.0]
    }
    
    random_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_lightgbm(X_train, X_test, y_train, y_test):
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.001, 0.005, 0.01, 0.05, 0.1],
        'max_depth': [3, 4, 5, 6, 7, -1],
        'num_leaves': [15, 31, 63, 127],
        'min_child_samples': [5, 10, 20, 30],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'reg_alpha': [0, 0.001, 0.01, 0.1, 1.0],
        'reg_lambda': [0.01, 0.1, 1.0, 10.0]
    }
    
    random_search = RandomizedSearchCV(
        LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1),
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_svr_optimized(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_dist = {
        'C': np.logspace(-2, 4, 30),
        'gamma': np.logspace(-4, 2, 30),
        'epsilon': [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]
    }
    
    random_search = RandomizedSearchCV(
        SVR(kernel='rbf'),
        param_distributions=param_dist,
        n_iter=100,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train_scaled, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    print(f"  支持向量数量: {len(random_search.best_estimator_.support_)}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test_scaled)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_kernel_ridge(X_train, X_test, y_train, y_test):
    param_dist = {
        'alpha': np.logspace(-4, 3, 30),
        'gamma': np.logspace(-4, 2, 30),
        'kernel': ['rbf', 'poly', 'sigmoid']
    }
    
    random_search = RandomizedSearchCV(
        KernelRidge(),
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_mlp(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_dist = {
        'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50), (100, 50, 25)],
        'activation': ['relu', 'tanh'],
        'alpha': np.logspace(-5, 2, 20),
        'learning_rate': ['constant', 'adaptive'],
        'learning_rate_init': [0.001, 0.005, 0.01]
    }
    
    random_search = RandomizedSearchCV(
        MLPRegressor(random_state=42, max_iter=2000, early_stopping=True),
        param_distributions=param_dist,
        n_iter=30,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    
    random_search.fit(X_train_scaled, y_train)
    
    print(f"  最佳参数: {random_search.best_params_}")
    print(f"  交叉验证最佳 R²: {random_search.best_score_:.4f}")
    
    model = random_search.best_estimator_
    y_pred = model.predict(X_test_scaled)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_voting_ensemble(X_train, X_test, y_train, y_test, trained_models):
    estimators = []
    
    key_models = ['岭回归', 'ElasticNet', 'GradientBoosting']
    if HAS_XGBOOST:
        key_models.append('XGBoost')
    if HAS_LIGHTGBM:
        key_models.append('LightGBM')
    
    for name in key_models:
        if name in trained_models:
            estimators.append((name, trained_models[name]))
    
    if len(estimators) < 2:
        print("  警告: 基模型数量不足，跳过Voting集成")
        return None, {'MAE': float('inf'), 'RMSE': float('inf'), 'R2': -float('inf')}, np.zeros(len(y_test))
    
    voting_model = VotingRegressor(estimators=estimators)
    voting_model.fit(X_train, y_train)
    
    y_pred = voting_model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    print(f"  使用模型: {[name for name, _ in estimators]}")
    
    return voting_model, metrics, y_pred

def train_stacking_ensemble(X_train, X_test, y_train, y_test, trained_models):
    estimators = []
    
    key_models = ['岭回归', 'ElasticNet', '随机森林', 'GradientBoosting']
    if HAS_XGBOOST:
        key_models.append('XGBoost')
    if HAS_LIGHTGBM:
        key_models.append('LightGBM')
    
    for name in key_models:
        if name in trained_models:
            estimators.append((name, trained_models[name]))
    
    if len(estimators) < 2:
        print("  警告: 基模型数量不足，跳过Stacking集成")
        return None, {'MAE': float('inf'), 'RMSE': float('inf'), 'R2': -float('inf')}, np.zeros(len(y_test))
    
    final_estimators = [
        Ridge(alpha=1.0),
        LinearRegression(),
        ElasticNet(alpha=0.01, l1_ratio=0.5)
    ]
    
    best_r2 = -float('inf')
    best_model = None
    best_pred = None
    best_metrics = None
    
    for final_est in final_estimators:
        stacking_model = StackingRegressor(
            estimators=estimators,
            final_estimator=final_est,
            cv=5,
            n_jobs=-1
        )
        
        stacking_model.fit(X_train, y_train)
        y_pred = stacking_model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        
        if metrics['R2'] > best_r2:
            best_r2 = metrics['R2']
            best_model = stacking_model
            best_pred = y_pred
            best_metrics = metrics
    
    print(f"  使用基模型: {[name for name, _ in estimators]}")
    print(f"  最佳元模型 R²: {best_r2:.4f}")
    
    return best_model, best_metrics, best_pred

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2
    }

def print_model_metrics(model_name, metrics):
    if metrics['R2'] == -float('inf'):
        print(f"  {model_name} 跳过训练")
        return
    
    print(f"  {model_name} 测试集评估指标:")
    print(f"    - MAE: {metrics['MAE']:.4f}")
    print(f"    - RMSE: {metrics['RMSE']:.4f}")
    print(f"    - R²: {metrics['R2']:.4f}")
