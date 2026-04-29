import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings('ignore')

def train_and_compare_models(X_train, X_test, y_train, y_test):
    print("=" * 60)
    print("开始训练优化后的模型...")
    print("=" * 60)
    
    results = {}
    predictions = {}
    trained_models = {}
    
    print("\n【基础模型】")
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
    
    print("\n【树模型与集成模型】")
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
    
    print("\n7. 训练XGBoost模型...")
    xgb_model, xgb_metrics, xgb_pred = train_xgboost(X_train, X_test, y_train, y_test)
    results['XGBoost'] = xgb_metrics
    predictions['XGBoost'] = xgb_pred
    trained_models['XGBoost'] = xgb_model
    print_model_metrics('XGBoost', xgb_metrics)
    
    print("\n8. 训练LightGBM模型...")
    lgbm_model, lgbm_metrics, lgbm_pred = train_lightgbm(X_train, X_test, y_train, y_test)
    results['LightGBM'] = lgbm_metrics
    predictions['LightGBM'] = lgbm_pred
    trained_models['LightGBM'] = lgbm_model
    print_model_metrics('LightGBM', lgbm_metrics)
    
    print("\n【核方法与高级模型】")
    print("-" * 60)
    
    print("\n9. 训练SVR模型（RBF核 + 优化调参）...")
    svr_model, svr_metrics, svr_pred = train_svr_optimized(X_train, X_test, y_train, y_test)
    results['SVR(RBF核)'] = svr_metrics
    predictions['SVR(RBF核)'] = svr_pred
    trained_models['SVR(RBF核)'] = svr_model
    print_model_metrics('SVR(RBF核)', svr_metrics)
    
    print("\n10. 训练多项式回归模型...")
    poly_model, poly_metrics, poly_pred = train_polynomial_regression(X_train, X_test, y_train, y_test)
    results['多项式回归'] = poly_metrics
    predictions['多项式回归'] = poly_pred
    trained_models['多项式回归'] = poly_model
    print_model_metrics('多项式回归', poly_metrics)
    
    print("\n【集成学习模型】")
    print("-" * 60)
    
    print("\n11. 训练Voting集成模型...")
    voting_model, voting_metrics, voting_pred = train_voting_ensemble(
        X_train, X_test, y_train, y_test, trained_models
    )
    results['Voting集成'] = voting_metrics
    predictions['Voting集成'] = voting_pred
    print_model_metrics('Voting集成', voting_metrics)
    
    print("\n12. 训练Stacking集成模型...")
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
    print(f"  交叉验证 R² 分数: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_ridge_regression(X_train, X_test, y_train, y_test):
    param_grid = {
        'alpha': [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    }
    
    grid_search = GridSearchCV(
        Ridge(random_state=42),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  最佳 alpha: {grid_search.best_params_['alpha']}")
    print(f"  交叉验证最佳 R²: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train_lasso_regression(X_train, X_test, y_train, y_test):
    param_grid = {
        'alpha': [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
    }
    
    grid_search = GridSearchCV(
        Lasso(random_state=42, max_iter=10000),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  最佳 alpha: {grid_search.best_params_['alpha']}")
    print(f"  交叉验证最佳 R²: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    non_zero_coef = np.sum(model.coef_ != 0)
    print(f"  非零系数特征数量: {non_zero_coef}")
    
    return model, metrics, y_pred

def train_elasticnet_regression(X_train, X_test, y_train, y_test):
    param_grid = {
        'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0],
        'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
    }
    
    grid_search = GridSearchCV(
        ElasticNet(random_state=42, max_iter=10000),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  最佳参数: alpha={grid_search.best_params_['alpha']}, l1_ratio={grid_search.best_params_['l1_ratio']}")
    print(f"  交叉验证最佳 R²: {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    return model, metrics, y_pred

def train