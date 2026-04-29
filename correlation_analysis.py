import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

def analyze_correlations(X, y, feature_names):
    X_df = pd.DataFrame(X, columns=feature_names)
    X_df['target'] = y
    
    print("计算相关性矩阵...")
    corr_matrix = X_df.corr()
    
    print("\n特征与目标变量的相关性（按绝对值排序）:")
    target_corr = corr_matrix['target'].drop('target').sort_values(key=abs, ascending=False)
    
    for feature, corr_value in target_corr.items():
        significance = get_correlation_significance(corr_value)
        p_value = calculate_p_value(X_df[feature], X_df['target'])
        print(f"  - {feature}: 相关系数 = {corr_value:.4f} (p值 = {p_value:.4f}) {significance}")
    
    print("\n特征之间的强相关性（|r| > 0.5）:")
    strong_correlations = []
    for i in range(len(feature_names)):
        for j in range(i + 1, len(feature_names)):
            feat1, feat2 = feature_names[i], feature_names[j]
            corr_value = corr_matrix.loc[feat1, feat2]
            if abs(corr_value) > 0.5:
                strong_correlations.append((feat1, feat2, corr_value))
    
    if strong_correlations:
        for feat1, feat2, corr_value in sorted(strong_correlations, key=lambda x: abs(x[2]), reverse=True):
            print(f"  - {feat1} 与 {feat2}: 相关系数 = {corr_value:.4f}")
    else:
        print("  - 未发现特征之间的强相关性")
    
    print("\n绘制相关性热图...")
    plot_correlation_heatmap(corr_matrix, feature_names)
    
    print("\n绘制特征与目标变量的散点图...")
    plot_feature_target_scatter(X, y, feature_names, target_corr)
    
    print("相关性分析完成！")

def get_correlation_significance(corr_value):
    abs_corr = abs(corr_value)
    if abs_corr >= 0.7:
        return "【强相关】"
    elif abs_corr >= 0.4:
        return "【中等相关】"
    elif abs_corr >= 0.2:
        return "【弱相关】"
    else:
        return "【极弱相关】"

def calculate_p_value(x, y):
    corr, p_value = pearsonr(x, y)
    return p_value

def plot_correlation_heatmap(corr_matrix, feature_names):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(12, 10))
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap=cmap,
        vmax=1.0,
        vmin=-1.0,
        center=0,
        square=True,
        linewidths=0.5,
        annot=True,
        fmt='.3f',
        cbar_kws={'shrink': 0.7, 'label': '相关系数'},
        annot_kws={'size': 9}
    )
    
    plt.title('特征与目标变量相关性热图', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    print("  - 相关性热图已保存为: correlation_heatmap.png")
    plt.close()

def plot_feature_target_scatter(X, y, feature_names, target_corr):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    n_features = len(feature_names)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten()
    
    X_df = pd.DataFrame(X, columns=feature_names)
    
    for idx, feature in enumerate(target_corr.index):
        ax = axes[idx]
        
        corr_value = target_corr[feature]
        
        sns.regplot(
            x=X_df[feature], 
            y=y,
            ax=ax,
            scatter_kws={'alpha': 0.6, 'color': 'steelblue', 'edgecolor': 'white'},
            line_kws={'color': 'red', 'linewidth': 2}
        )
        
        ax.set_title(f'{feature} 与目标变量\n相关系数: {corr_value:.4f}', fontsize=10)
        ax.set_xlabel(feature, fontsize=8)
        ax.set_ylabel('糖尿病进展指标', fontsize=8)
        ax.tick_params(axis='both', labelsize=7)
        ax.grid(True, alpha=0.3)
    
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    fig.tight_layout()
    plt.savefig('feature_target_scatter.png', dpi=150, bbox_inches='tight')
    print("  - 特征与目标变量散点图已保存为: feature_target_scatter.png")
    plt.close()
