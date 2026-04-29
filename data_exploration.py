import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def explore_data(X, y, feature_names):
    n_samples, n_features = X.shape
    
    print(f"数据集基本信息:")
    print(f"  - 样本数量: {n_samples}")
    print(f"  - 特征数量: {n_features}")
    print(f"  - 特征名称: {', '.join(feature_names)}")
    
    print("\n目标变量（糖尿病进展指标）统计信息:")
    y_stats = pd.Series(y).describe()
    for stat_name, stat_value in y_stats.items():
        print(f"  - {stat_name}: {stat_value:.4f}")
    
    print("\n特征数据统计信息:")
    X_df = pd.DataFrame(X, columns=feature_names)
    X_stats = X_df.describe()
    print(X_stats)
    
    print("\n检查缺失值:")
    missing_values = np.isnan(X).sum() + np.isnan(y).sum()
    if missing_values == 0:
        print("  - 数据集中无缺失值")
    else:
        print(f"  - 发现 {missing_values} 个缺失值")
    
    print("\n绘制数据分布图...")
    plot_distributions(X, y, feature_names)
    
    print("数据探索完成！")

def plot_distributions(X, y, feature_names):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes = axes.flatten()
    
    X_df = pd.DataFrame(X, columns=feature_names)
    
    for idx, feature in enumerate(feature_names):
        ax = axes[idx]
        sns.histplot(X_df[feature], kde=True, ax=ax, color='skyblue', edgecolor='black')
        ax.set_title(f'{feature} 分布', fontsize=10)
        ax.set_xlabel('值', fontsize=8)
        ax.set_ylabel('频数', fontsize=8)
        ax.tick_params(axis='both', labelsize=7)
    
    for idx in range(len(feature_names), len(axes)):
        axes[idx].axis('off')
    
    axes[-1].axis('off')
    fig.tight_layout()
    plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
    print("  - 特征分布图已保存为: feature_distributions.png")
    
    plt.figure(figsize=(10, 6))
    sns.histplot(y, kde=True, color='coral', edgecolor='black', bins=20)
    plt.title('目标变量（糖尿病进展指标）分布')
    plt.xlabel('糖尿病进展指标值')
    plt.ylabel('频数')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('target_distribution.png', dpi=150, bbox_inches='tight')
    print("  - 目标变量分布图已保存为: target_distribution.png")
    
    plt.figure(figsize=(12, 6))
    boxplot_data = pd.DataFrame(X, columns=feature_names)
    sns.boxplot(data=boxplot_data, palette='Set2')
    plt.title('特征箱线图（检测异常值）')
    plt.xticks(rotation=45)
    plt.ylabel('标准化值')
    plt.tight_layout()
    plt.savefig('feature_boxplots.png', dpi=150, bbox_inches='tight')
    print("  - 特征箱线图已保存为: feature_boxplots.png")
    
    plt.close('all')
