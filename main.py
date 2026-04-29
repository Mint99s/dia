import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from data_exploration import explore_data
from correlation_analysis import analyze_correlations
from model_training import train_and_compare_models

def main():
    print("=" * 60)
    print("糖尿病进展预测项目")
    print("=" * 60)
    
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    feature_names = diabetes.feature_names
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\n【步骤1】数据探索")
    print("-" * 60)
    explore_data(X, y, feature_names)
    
    print("\n【步骤2】相关性分析")
    print("-" * 60)
    analyze_correlations(X, y, feature_names)
    
    print("\n【步骤3】模型训练与比较")
    print("-" * 60)
    results, predictions = train_and_compare_models(X_train, X_test, y_train, y_test)
    
    print("\n【步骤4】模型评估结果")
    print("=" * 60)
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"  MAE (平均绝对误差): {metrics['MAE']:.4f}")
        print(f"  RMSE (均方根误差): {metrics['RMSE']:.4f}")
        print(f"  R² (决定系数): {metrics['R2']:.4f}")
    
    print("\n【步骤5】绘制预测曲线")
    print("-" * 60)
    plot_predictions(y_test, predictions)
    
    print("\n" + "=" * 60)
    print("项目完成！")
    print("=" * 60)

def plot_predictions(y_test, predictions):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    sample_indices = np.arange(len(y_test))
    
    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        ax = axes[idx]
        
        sorted_indices = np.argsort(y_test)
        y_test_sorted = y_test[sorted_indices]
        y_pred_sorted = y_pred[sorted_indices]
        
        ax.plot(sample_indices, y_test_sorted, 'b-', label='实际值', linewidth=2, alpha=0.7)
        ax.plot(sample_indices, y_pred_sorted, 'r--', label='预测值', linewidth=2, alpha=0.7)
        
        ax.fill_between(sample_indices, y_test_sorted, y_pred_sorted, 
                       alpha=0.2, color='purple', label='误差区域')
        
        ax.set_xlabel('样本索引（按实际值排序）')
        ax.set_ylabel('糖尿病进展指标')
        ax.set_title(f'{model_name} - 预测值 vs 实际值')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    plt.savefig('predictions_comparison.png', dpi=150, bbox_inches='tight')
    print("预测曲线已保存为: predictions_comparison.png")
    
    plt.figure(figsize=(10, 6))
    colors = ['blue', 'green', 'red', 'purple']
    
    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        sorted_indices = np.argsort(y_test)
        ax = plt.gca()
        ax.scatter(y_test[sorted_indices], y_pred[sorted_indices], 
                  alpha=0.6, label=model_name, color=colors[idx])
    
    min_val = min(y_test.min(), min([y_pred.min() for y_pred in predictions.values()]))
    max_val = max(y_test.max(), max([y_pred.max() for y_pred in predictions.values()]))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='理想预测线')
    
    plt.xlabel('实际值')
    plt.ylabel('预测值')
    plt.title('所有模型 - 预测值 vs 实际值散点图')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_scatter.png', dpi=150, bbox_inches='tight')
    print("散点图已保存为: predictions_scatter.png")
    plt.show()

if __name__ == "__main__":
    main()
