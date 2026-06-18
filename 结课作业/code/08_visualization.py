# -*- coding: utf-8 -*-
"""
步骤8：结果可视化（汇总）
- 数据分布图
- 情感分析结果对比
- 主题模型结果汇总
- 聚类结果汇总
"""
import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    CACHE_DIR, MODELS_DIR, FIGURES_DIR, RANDOM_SEED,
    set_seed, setup_matplotlib
)

setup_matplotlib()


def plot_data_distribution(weibo_df, zhihu_df, output_path: str):
    """绘制数据分布综合图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 微博标签分布
    label_counts = weibo_df['label'].value_counts()
    axes[0, 0].bar(['负面(0)', '正面(1)'],
                    [label_counts.get(0, 0), label_counts.get(1, 0)],
                    color=['#ff6b6b', '#51cf66'], alpha=0.85)
    axes[0, 0].set_title('微博情感标签分布', fontsize=13, fontweight='bold')
    axes[0, 0].set_ylabel('数量')
    for i, v in enumerate([label_counts.get(0, 0), label_counts.get(1, 0)]):
        axes[0, 0].text(i, v + 500, str(v), ha='center', fontsize=11)

    # 微博文本长度分布
    weibo_df['text_len'] = weibo_df['clean_text'].str.len()
    axes[0, 1].hist(weibo_df[weibo_df['label'] == 1]['text_len'],
                     bins=30, alpha=0.6, color='#51cf66', label='正面', density=True)
    axes[0, 1].hist(weibo_df[weibo_df['label'] == 0]['text_len'],
                     bins=30, alpha=0.6, color='#ff6b6b', label='负面', density=True)
    axes[0, 1].set_title('微博文本长度分布', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('文本长度(字符)')
    axes[0, 1].legend()

    # 知乎性别分布
    gender_map = {'0': '男', '1': '女', '-1': '匿名'}
    gender_counts = zhihu_df['gender'].map(gender_map).value_counts()
    axes[1, 0].pie(gender_counts.values,
                    labels=gender_counts.index,
                    autopct='%1.1f%%',
                    colors=['#74b9ff', '#fd79a8', '#b2bec3'],
                    startangle=90)
    axes[1, 0].set_title('知乎性别分布', fontsize=13, fontweight='bold')

    # 知乎文本长度分布
    zhihu_df['text_len'] = zhihu_df['clean_text'].str.len()
    axes[1, 1].hist(zhihu_df['text_len'], bins=30, color='#a29bfe', alpha=0.75)
    axes[1, 1].set_title('知乎文本长度分布', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('文本长度(字符)')

    fig.suptitle('数据集分布概览', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  数据分布图已保存: {output_path}")


def plot_sentiment_comparison(sentiment_results, output_path: str):
    """绘制情感分析模型对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. 准确率对比
    models = ['朴素贝叶斯', 'SVM']
    accs = [sentiment_results['nb_accuracy'], sentiment_results['svm_accuracy']]
    aucs = [sentiment_results['nb_auc'], sentiment_results['svm_auc']]

    x = np.arange(len(models))
    width = 0.35
    axes[0].bar(x - width / 2, accs, width, label='准确率', color='#74b9ff', alpha=0.85)
    axes[0].bar(x + width / 2, aucs, width, label='AUC', color='#a29bfe', alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title('模型性能对比', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    for i, (a, u) in enumerate(zip(accs, aucs)):
        axes[0].text(i - width / 2, a + 0.01, f'{a:.3f}', ha='center', fontsize=10)
        axes[0].text(i + width / 2, u + 0.01, f'{u:.3f}', ha='center', fontsize=10)

    # 2. NB混淆矩阵
    from sklearn.metrics import confusion_matrix
    cm_nb = confusion_matrix(sentiment_results['y_test'], sentiment_results['nb_y_pred'])
    sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues',
                xticklabels=['负面', '正面'], yticklabels=['负面', '正面'],
                ax=axes[1])
    axes[1].set_title('朴素贝叶斯 混淆矩阵', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('预测')
    axes[1].set_ylabel('真实')

    # 3. SVM混淆矩阵
    cm_svm = confusion_matrix(sentiment_results['y_test'], sentiment_results['svm_y_pred'])
    sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['负面', '正面'], yticklabels=['负面', '正面'],
                ax=axes[2])
    axes[2].set_title('SVM 混淆矩阵', fontsize=13, fontweight='bold')
    axes[2].set_xlabel('预测')
    axes[2].set_ylabel('真实')

    fig.suptitle('情感分析结果汇总', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  情感分析对比图已保存: {output_path}")


def plot_optimization_summary(optim_results, output_path: str):
    """绘制模型优化汇总"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # NB alpha
    nb_alpha = optim_results['nb']['alpha']
    axes[0].barh(['alpha'], [nb_alpha], color='#00b894', height=0.5)
    axes[0].set_title(f'NB最优 alpha={nb_alpha}', fontsize=13, fontweight='bold')
    axes[0].set_xlim(0, max(nb_alpha * 2, 5))

    # SVM C
    svm_c = optim_results['svm']['C']
    axes[1].barh(['C'], [svm_c], color='#0984e3', height=0.5)
    axes[1].set_title(f'SVM最优 C={svm_c}', fontsize=13, fontweight='bold')
    axes[1].set_xlim(0, max(svm_c * 2, 15))

    # K-Means K
    kmeans_res = optim_results['kmeans']['results']
    ks = sorted(kmeans_res.keys())
    sils = [kmeans_res[k]['silhouette'] for k in ks]
    best_k = optim_results['kmeans']['optimal_k']
    axes[2].plot(ks, sils, 'ro-', linewidth=2, markersize=8)
    axes[2].axvline(x=best_k, color='green', linestyle='--', alpha=0.7)
    axes[2].set_xlabel('K')
    axes[2].set_ylabel('轮廓系数')
    axes[2].set_title(f'K-Means最优 K={best_k}', fontsize=13, fontweight='bold')
    axes[2].grid(alpha=0.3)

    fig.suptitle('模型优化结果汇总', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  优化汇总图已保存: {output_path}")


def plot_clustering_summary(cluster_results, output_path: str):
    """绘制聚类结果汇总"""
    cluster_info = cluster_results['cluster_info']
    cross_tab = cluster_results['cross_tab']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 聚类关键词热力图
    n_clusters = len(cluster_info)
    n_words = 6
    keyword_matrix = np.zeros((n_clusters, n_words))
    keyword_labels_y = []
    keyword_labels_x = None

    for c in sorted(cluster_info.keys()):
        kws = cluster_info[c]['keywords'][:n_words]
        if keyword_labels_x is None:
            keyword_labels_x = [w for w, _ in kws]
        for j, (w, s) in enumerate(kws):
            if j < n_words:
                keyword_matrix[c, j] = s

    sns.heatmap(keyword_matrix, annot=False, cmap='YlOrRd',
                xticklabels=keyword_labels_x if keyword_labels_x else [],
                yticklabels=[f'聚类{i + 1}' for i in range(n_clusters)],
                ax=axes[0])
    axes[0].set_title('聚类关键词TF-IDF强度', fontsize=13, fontweight='bold')

    # 性别聚类分布
    cross_tab.plot(kind='bar', ax=axes[1], width=0.7, alpha=0.85)
    axes[1].set_title('不同性别的聚类分布', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('性别')
    axes[1].set_ylabel('占比(%)')
    axes[1].legend(title='聚类')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

    fig.suptitle('聚类分析结果汇总', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  聚类汇总图已保存: {output_path}")


def main():
    """生成所有汇总可视化"""
    set_seed(RANDOM_SEED)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤8: 结果可视化汇总")
    print("=" * 60)

    # 加载数据
    weibo_df = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl'), 'rb'))
    zhihu_df = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl'), 'rb'))

    # 1. 数据分布
    print("\n--- 数据分布图 ---")
    plot_data_distribution(
        weibo_df, zhihu_df,
        os.path.join(FIGURES_DIR, 'data_distribution.png')
    )

    # 2. 情感分析结果
    print("\n--- 情感分析汇总 ---")
    sentiment_results = pickle.load(open(os.path.join(CACHE_DIR, 'sentiment_results.pkl'), 'rb'))
    plot_sentiment_comparison(
        sentiment_results,
        os.path.join(FIGURES_DIR, 'sentiment_comparison.png')
    )

    # 3. 模型优化汇总
    print("\n--- 模型优化汇总 ---")
    optim_results = pickle.load(open(os.path.join(CACHE_DIR, 'optimization_results.pkl'), 'rb'))
    plot_optimization_summary(
        optim_results,
        os.path.join(FIGURES_DIR, 'optimization_summary.png')
    )

    # 4. 聚类汇总
    print("\n--- 聚类结果汇总 ---")
    cluster_path = os.path.join(CACHE_DIR, 'clustering_results.pkl')
    if os.path.exists(cluster_path):
        cluster_results = pickle.load(open(cluster_path, 'rb'))
        plot_clustering_summary(
            cluster_results,
            os.path.join(FIGURES_DIR, 'clustering_summary.png')
        )
    else:
        print("  [跳过] clustering_results.pkl 不存在，请先运行步骤6")

    # 统计生成的图片
    figures = [f for f in os.listdir(FIGURES_DIR) if f.endswith('.png')]
    print(f"\n  共生成 {len(figures)} 张图片:")
    for f in sorted(figures):
        size = os.path.getsize(os.path.join(FIGURES_DIR, f))
        print(f"    {f} ({size / 1024:.0f} KB)")

    print("\n  可视化汇总完成!")


if __name__ == '__main__':
    main()
