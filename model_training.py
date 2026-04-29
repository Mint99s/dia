import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV

def train_and_compare_models(X_train, X_test, y_train, y_test):
    print("开始训练模型...")
    
    results = {}
    predictions = {}
    
    print("\n1. 训练线性回归模型...")
    lr_model, lr_metrics, lr_pred = train_linear_regression(X_train, X_test, y_train, y_test)
    results['线性回归'] = lr_metrics
    predictions['线性回归'] = lr_pred
    print_model_metrics('线性回归', lr_metrics)
    
    print("\n2. 训练岭回归模型...")
    ridge_model, ridge_metrics, ridge_pred = train_ridge_regression(X_train, X_test, y_train, y_test)
    results['岭回归'] = ridge_metrics
    predictions['岭回归'] = ridge_pred
    print_model_metrics('岭回归', ridge_metrics)
    
    print("\n3. 训练随机森林模型...")
    rf_model, rf_metrics, rf_pred = train_random_forest(X_train, X_test, y_train, y_test)
    results['随机森林'] = rf_metrics
    predictions['随机森林'] = rf_pred
    print_model_metrics('随机森林', rf_metrics)
    
    print("\n模型训练完成！")
    
    print("\n模型性能对比:")
    print("-" * 60)
    print(f"{'模型名称':<12} {'MAE':<12} {'RMSE':<12} {'R²':<12}")
    print("-" * 60)
    for model_name, metrics in results.items():
        print(f"{model_name:<12} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['R2']:<12.4f}")
    
    return results, predictions

def train_linear_regression(X_train, X_test, y_train, y_test):
    model = LinearRegression()
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"  交叉验证 R² 分数: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred)
    
    print(f"  模型系数: {model.coef_}")
    print(f"  截距: {model.intercept_:.4f}")
    
    return model, metrics, y_pred

def train_ridge_regression(X_train, X_test, y_train, y_test):
    param_grid = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    
    grid_search = GridSearchCV(
        Ridge(random_state=42),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    best_alpha = grid_search.best_params_['alpha']
    print(f"  最佳正则化参数 alpha: {best_alpha}")
    print(f"  交叉验证最佳 R² 分数: {grid_search.best_score_:.4f}")
    
    model = Ridge(alpha=best_alpha, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred)
    
    print(f"  模型系数: {model.coef_}")
    print(f"  截距: {model.intercept_:.4f}")
    
    return model, metrics, y_pred

def train_random_forest(X_train, X_test, y_train, y_test):
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    base_model = RandomForestRegressor(random_state=42)
    
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    print(f"  最佳参数: {best_params}")
    print(f"  交叉验证最佳 R² 分数: {grid_search.best_score_:.4f}")
    
    model = RandomForestRegressor(**best_params, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred)
    
    feature_importance = model.feature_importances_
    print(f"  特征重要性: {feature_importance}")
    
    return model, metrics, y_pred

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
    print(f"  {model_name} 测试集评估指标:")
    print(f"    - MAE (平均绝对误差): {metrics['MAE']:.4f}")
    print(f"    - RMSE (均方根误差): {metrics['RMSE']:.4f}")
    print(f"    - R² (决定系数): {metrics['R2']:.4f}")
