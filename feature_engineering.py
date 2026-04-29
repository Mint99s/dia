import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def create_polynomial_features(X, degree=2, include_bias=False, interaction_only=False):
    print(f"  生成{degree}阶多项式特征...")
    poly = PolynomialFeatures(
        degree=degree,
        include_bias=include_bias,
        interaction_only=interaction_only
    )
    X_poly = poly.fit_transform(X)
    
    print(f"  原始特征数量: {X.shape[1]}")
    print(f"  多项式特征数量: {X_poly.shape[1]}")
    
    return X_poly, poly

def create_interaction_features(X, feature_names):
    print("  生成基于领域知识的交互特征...")
    
    X_df = pd.DataFrame(X, columns=feature_names)
    X_new = X_df.copy()
    
    important_features = ['bmi', 'bp', 's5', 's4', 's3', 's6']
    
    for i in range(len(important_features)):
        for j in range(i + 1, len(important_features)):
            feat1, feat2 = important_features[i], important_features[j]
            X_new[f'{feat1}_x_{feat2}'] = X_df[feat1] * X_df[feat2]
    
    X_new['bmi_squared'] = X_df['bmi'] ** 2
    X_new['bp_squared'] = X_df['bp'] ** 2
    X_new['s5_squared'] = X_df['s5'] ** 2
    
    print(f"  新增交互特征数量: {X_new.shape[1] - X.shape[1]}")
    print(f"  总特征数量: {X_new.shape[1]}")
    
    return X_new.values, list(X_new.columns)

def select_best_features(X, y, k='all', method='f_regression'):
    print(f"  使用{method}进行特征选择...")
    print(f"  特征选择前数量: {X.shape[1]}")
    
    if method == 'f_regression':
        selector = SelectKBest(score_func=f_regression, k=k)
        X_selected = selector.fit_transform(X, y)
        selected_indices = selector.get_support(indices=True)
        scores = selector.scores_
        
    elif method == 'rfe':
        estimator = LinearRegression()
        if k == 'all':
            k = min(20, X.shape[1])
        selector = RFE(estimator=estimator, n_features_to_select=k, step=1)
        X_selected = selector.fit_transform(X, y)
        selected_indices = selector.get_support(indices=True)
        scores = selector.ranking_
    
    elif method == 'random_forest':
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)
        importances = rf.feature_importances_
        
        if k == 'all':
            k = min(20, X.shape[1])
        
        top_k_indices = np.argsort(importances)[-k:]
        selected_indices = np.sort(top_k_indices)
        X_selected = X[:, selected_indices]
        scores = importances
    
    else:
        print(f"  未知的特征选择方法: {method}，使用原始特征")
        return X, np.arange(X.shape[1]), np.ones(X.shape[1])
    
    print(f"  特征选择后数量: {X_selected.shape[1]}")
    
    return X_selected, selected_indices, scores

def apply_feature_engineering(X_train, X_test, y_train, feature_names, 
                               use_polynomial=True, poly_degree=2,
                               use_interaction=True,
                               use_feature_selection=True, 
                               selection_method='f_regression',
                               k_features=20):
    print("\n【特征工程】")
    print("=" * 60)
    
    X_train_processed = X_train.copy()
    X_test_processed = X_test.copy()
    new_feature_names = feature_names.copy()
    
    if use_interaction:
        print("\n步骤1: 生成交互特征")
        print("-" * 60)
        X_train_interact, new_names = create_interaction_features(X_train_processed, new_feature_names)
        X_test_interact, _ = create_interaction_features(X_test_processed, new_feature_names)
        X_train_processed = X_train_interact
        X_test_processed = X_test_interact
        new_feature_names = new_names
    
    if use_polynomial:
        print("\n步骤2: 生成多项式特征")
        print("-" * 60)
        X_train_poly, poly = create_polynomial_features(
            X_train_processed, 
            degree=poly_degree,
            include_bias=False
        )
        X_test_poly = poly.transform(X_test_processed)
        X_train_processed = X_train_poly
        X_test_processed = X_test_poly
    
    if use_feature_selection and X_train_processed.shape[1] > k_features:
        print("\n步骤3: 特征选择")
        print("-" * 60)
        X_train_selected, selected_indices, scores = select_best_features(
            X_train_processed, y_train, 
            k=k_features,
            method=selection_method
        )
        X_test_selected = X_test_processed[:, selected_indices]
        X_train_processed = X_train_selected
        X_test_processed = X_test_selected
        
        if len(new_feature_names) >= len(selected_indices):
            new_feature_names = [new_feature_names[i] for i in selected_indices if i < len(new_feature_names)]
    
    print("\n特征工程完成！")
    print(f"  最终训练集形状: {X_train_processed.shape}")
    print(f"  最终测试集形状: {X_test_processed.shape}")
    
    return X_train_processed, X_test_processed, new_feature_names

def get_feature_engineering_configs():
    configs = [
        {
            'name': '原始特征',
            'use_polynomial': False,
            'use_interaction': False,
            'use_feature_selection': False
        },
        {
            'name': '交互特征',
            'use_polynomial': False,
            'use_interaction': True,
            'use_feature_selection': False
        },
        {
            'name': '多项式特征(2阶)',
            'use_polynomial': True,
            'poly_degree': 2,
            'use_interaction': False,
            'use_feature_selection': False
        },
        {
            'name': '交互+多项式+特征选择',
            'use_polynomial': True,
            'poly_degree': 2,
            'use_interaction': True,
            'use_feature_selection': True,
            'selection_method': 'f_regression',
            'k_features': 25
        }
    ]
    return configs
