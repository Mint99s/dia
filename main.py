import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from data_exploration import explore_data
from correlation_analysis import analyze_correlations
from model_training import train_and_compare_models
from feature_engineering import apply_feature_engineering, get_feature_engineering_configs

def main():
    print("=" * 70)
    print("糖尿病进展预测项目 - 优化版")
    print("=" * 70)
    
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    feature_names = diabetes.feature_names
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\n【步骤1】数据探索")
    print("-" * 70)
    explore_data(X, y, feature_names)
    
    print("\n【步骤2】相关性分析")
    print("-" * 70)
    analyze_correlations(X, y, feature_names)
    
    print("\n【步骤3】特征工程对比实验")
    print("-" * 70)
    
    best_config = None
    best_r2 = -float('inf')
    best_X_train = X_train
    best_X_test = X_test
    best_feature_names = feature_names
    
    configs = get_feature_engineering_configs()
    
    for config in configs:
        print(f"\n测试配置: {config['name']}")
        print("-" * 50)
        
        try:
            X_train_fe, X_test_fe, new_names = apply_feature_engineering(
                X_train, X_test, y_train, feature_names,
                **{k: v for k, v in config.items() if k != 'name'}
            )
            
            from sklearn.linear_model import Ridge
            from sklearn.model_selection import cross_val_score
            
            model = Ridge(alpha=1.0, random_state=42)
            cv_scores = cross_val_score(model, X_train_fe, y_train, cv=5, scoring='r2')
            avg_r2 = cv_scores.mean()
            
            print(f"  交叉验证 R²: {avg_r2:.4f} (±{cv_scores.std():.4f})")
            print(f"  特征数量: {X_train_fe.shape[1]}")
            
            if avg_r2 > best_r2:
                best_r2 = avg_r2
                best_config = config
                best_X_train = X_train_fe
                best_X_test = X_test_fe
                best_feature_names = new_names
                
        except Exception as e:
            print(f"  配置测试失败: {e}")
    
    print("\n" + "=" * 70)
    print(f"最佳特征工程配置: {best_config['name']}")
    print(f"最佳交叉验证 R²: {best_r2:.4f}")
    print(f"最终特征数量: {best_X_train.shape[1]}")
    print("=" * 70)
    
    print("\n【步骤4】模型训练与比较（使用最佳特征工程配置）")
    print("-" * 70)
    
    results, predictions = train_and_compare_models(best_X_train, best_X_test, y_train, y_test)
    
    print("\n【步骤5】模型评估结果汇总")
    print("=" * 70)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['R2'], reverse=True)
    
    print("\n所有模型性能排名:")
    print("-" * 80)
    print(f"{'排名':<6} {'模型名称':<20} {'MAE':<12} {'RMSE':<12} {'R²':<12}")
    print("-" * 80)
    
    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        mark = "🏆" if rank == 1 else "  "
        print(f"{mark} 第{rank}名 {model_name:<20} {metrics['MAE']:<12.4f} {metrics['RMSE']:<12.4f} {metrics['R2']:<12.4f}")
    
    print("\n" + "=" * 80)
    best_model_name, best_metrics = sorted_results[0]
    print(f"🎉 最终最佳模型: {best_model_name}")
    print(f"   - MAE (平均绝对误差): {best_metrics['MAE']:.4f}")
    print(f"   - RMSE (均方根误差): {best_metrics['RMSE']:.4f}")
    print(f"   - R² (决定系数): {best_metrics['R2']:.4f}")
    print("=" * 80)
    
    print("\n【步骤6】绘制预测曲线")
    print("-" * 70)
    plot_predictions_improved(y_test, predictions, results)
    
    print("\n" + "=" * 70)
    print("项目完成！")
    print("=" * 70)

def plot_predictions_improved(y_test, predictions, results):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    sorted_items = sorted(predictions.items(), key=lambda x: results[x[0]]['R2'], reverse=True)
    top_predictions = dict(sorted_items[:6])
    
    n_models = len(top_predictions)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    if n_models > 0:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        sample_indices = np.arange(len(y_test))
        colors = plt.cm.tab10(np.linspace(0, 1, n_models))
        
        for idx, (model_name, y_pred) in enumerate(top_predictions.items()):
            ax = axes[idx]
            
            sorted_indices = np.argsort(y_test)
            y_test_sorted = y_test[sorted_indices]
            y_pred_sorted = y_pred[sorted_indices]
            
            metrics = results[model_name]
            ax.plot(sample_indices, y_test_sorted, 'b-', label='实际值', linewidth=2, alpha=0.7)
            ax.plot(sample_indices, y_pred_sorted, 'r--', label='预测值', linewidth=2, alpha=0.7)
            
            ax.fill_between(sample_indices, y_test_sorted, y_pred_sorted, 
                           alpha=0.2, color='purple', label='误差区域')
            
            ax.set_xlabel('样本索引（按实际值排序）', fontsize=9)
            ax.set_ylabel('糖尿病进展指标', fontsize=9)
            ax.set_title(f'{model_name}\nR²={metrics["R2"]:.4f}, RMSE={metrics["RMSE"]:.2f}', fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='both', labelsize=7)
        
        for idx in range(n_models, len(axes)):
            axes[idx].axis('off')
        
        fig.tight_layout()
        plt.savefig('predictions_comparison_improved.png', dpi=150, bbox_inches='tight')
        print("预测曲线对比图已保存为: predictions_comparison_improved.png")
    
    plt.figure(figsize=(12, 8))
    
    sorted_items = sorted(results.items(), key=lambda x: x[1]['R2'], reverse=True)
    model_names = [name for name, _ in sorted_items]
    r2_scores = [metrics['R2'] for _, metrics in sorted_items]
    rmse_scores = [metrics['RMSE'] for _, metrics in sorted_items]
    mae_scores = [metrics['MAE'] for _, metrics in sorted_items]
    
    x_pos = np.arange(len(model_names))
    colors = plt.cm.RdYlGn(np.linspace(0, 1, len(model_names)))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    ax1 = axes[0]
    bars1 = ax1.barh(x_pos, r2_scores, color=colors)
    ax1.set_yticks(x_pos)
    ax1.set_yticklabels(model_names, fontsize=9)
    ax1.set_xlabel('R² Score', fontsize=11)
    ax1.set_title('模型 R² 得分对比', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()
    ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    for i, (bar, score) in enumerate(zip(bars1, r2_scores)):
        ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{score:.4f}', va='center', fontsize=9)
    
    ax2 = axes[1]
    bars2 = ax2.barh(x_pos, rmse_scores, color=colors)
    ax2.set_yticks(x_pos)
    ax2.set_yticklabels(model_names, fontsize=9)
    ax2.set_xlabel('RMSE', fontsize=11)
    ax2.set_title('模型 RMSE 对比', fontsize=12, fontweight='bold')
    ax2.invert_yaxis()
    for i, (bar, score) in enumerate(zip(bars2, rmse_scores)):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                f'{score:.2f}', va='center', fontsize=9)
    
    ax3 = axes[2]
    bars3 = ax3.barh(x_pos, mae_scores, color=colors)
    ax3.set_yticks(x_pos)
    ax3.set_yticklabels(model_names, fontsize=9)
    ax3.set_xlabel('MAE', fontsize=11)
    ax3.set_title('模型 MAE 对比', fontsize=12, fontweight='bold')
    ax3.invert_yaxis()
    for i, (bar, score) in enumerate(zip(bars3, mae_scores)):
        ax3.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                f'{score:.2f}', va='center', fontsize=9)
    
    fig.tight_layout()
    plt.savefig('model_performance_comparison.png', dpi=150, bbox_inches='tight')
    print("模型性能对比柱状图已保存为: model_performance_comparison.png")
    
    plt.figure(figsize=(10, 8))
    top_6 = dict(sorted(predictions.items(), key=lambda x: results[x[0]]['R2'], reverse=True)[:6])
    colors_list = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for idx, (model_name, y_pred) in enumerate(top_6.items()):
        sorted_indices = np.argsort(y_test)
        plt.scatter(y_test[sorted_indices], y_pred[sorted_indices], 
                   alpha=0.6, label=f'{model_name} (R²={results[model_name]["R2"]:.4f})', 
                   color=colors_list[idx % len(colors_list)], s=30)
    
    min_val = min(y_test.min(), min([y_pred.min() for y_pred in predictions.values()]))
    max_val = max(y_test.max(), max([y_pred.max() for y_pred in predictions.values()]))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, linewidth=2, label='理想预测线')
    
    plt.xlabel('实际值', fontsize=12)
    plt.ylabel('预测值', fontsize=12)
    plt.title('Top 6 模型 - 预测值 vs 实际值散点图', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_scatter_improved.png', dpi=150, bbox_inches='tight')
    print("预测散点图已保存为: predictions_scatter_improved.png")
    
    print("\n所有图表已生成完成！")
    plt.close('all')

if __name__ == "__main__":
    main()
