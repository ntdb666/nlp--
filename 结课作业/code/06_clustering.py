# -*- coding: utf-8 -*-
"""
步骤6：聚类分析（知乎择偶观）
- K-Means聚类
- 肘部法则 + 轮廓系数选K
- 聚类关键词分析
- 性别聚类分布分析
"""
import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    CACHE_DIR, MODELS_DIR, FIGURES_DIR, RANDOM_SEED,
    set_seed, setup_matplotlib
)

setup_matplotlib()


def find_optimal_k(X_sparse, k_range=None):
    """
    肘部法则 + 轮廓系数寻找最优K
    返回: (optimal_k, results_dict)
    """
    if k_range is None:
        k_range = range(2, 9)  # 缩减搜索范围加速

    inertias = []
    silhouettes = []
    k_values = list(k_range)

    print("  计算不同K值的指标...")
    for k in k_values:
        kmeans = KMeans(
            n_clusters=k, random_state=RANDOM_SEED,
            n_init=5, max_iter=200  # 搜索阶段减少迭代加速
        )
        labels = kmeans.fit_predict(X_sparse)
        inertias.append(kmeans.inertia_)

        if k >= 2:
            sil = silhouette_score(X_sparse, labels, sample_size=5000,
                                   random_state=RANDOM_SEED)
            silhouettes.append(sil)
            print(f"    K={k}: 惯性={kmeans.inertia_:.0f}, 轮廓系数={sil:.4f}")
        else:
            silhouettes.append(0)

    # 选K：轮廓系数最高的
    valid_sil = [(k, s) for k, s in zip(k_values, silhouettes) if k >= 2]
    optimal_k = max(valid_sil, key=lambda x: x[1])[0]
    print(f"  最优K值: {optimal_k}")

    return optimal_k, {
        'k_values': k_values,
        'inertias': inertias,
        'silhouettes': silhouettes
    }


def plot_elbow_silhouette(results: dict, output_path: str, optimal_k: int = None):
    """绘制肘部法则和轮廓系数图"""
    k_values = results['k_values']
    inertias = results['inertias']
    silhouettes = results['silhouettes']

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 肘部法则
    color1 = 'tab:blue'
    ax1.set_xlabel('K值', fontsize=12)
    ax1.set_ylabel('惯性 (Inertia)', color=color1, fontsize=12)
    ax1.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8, label='惯性')
    ax1.tick_params(axis='y', labelcolor=color1)

    # 轮廓系数（右轴）
    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel('轮廓系数', color=color2, fontsize=12)
    ax2.plot(k_values, silhouettes, 'rs-', linewidth=2, markersize=8, label='轮廓系数')
    ax2.tick_params(axis='y', labelcolor=color2)

    # 标注最优K
    if optimal_k:
        idx = k_values.index(optimal_k)
        ax1.axvline(x=optimal_k, color='green', linestyle='--', alpha=0.7, linewidth=2)
        ax1.annotate(f'最优K={optimal_k}',
                     xy=(optimal_k, inertias[idx]),
                     xytext=(optimal_k + 1, inertias[idx] * 0.95),
                     arrowprops=dict(arrowstyle='->', color='green'),
                     fontsize=11, color='green', fontweight='bold')

    fig.suptitle('K-Means 肘部法则与轮廓系数', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  肘部/轮廓图已保存: {output_path}")


def analyze_clusters(token_lists, labels, feature_names,
                     tfidf_matrix, n_top_words: int = 15):
    """
    分析每个聚类的关键词和特征
    返回: {cluster_id: {'keywords': [...], 'count': int, 'examples': [...]}}
    """
    cluster_info = {}
    unique_labels = sorted(set(labels))

    # 将稀疏矩阵转为密集以计算聚类中心
    if hasattr(tfidf_matrix, 'toarray'):
        X_dense = tfidf_matrix.toarray()
    else:
        X_dense = tfidf_matrix

    for cluster_id in unique_labels:
        mask = labels == cluster_id
        count = mask.sum()

        # 聚类中心的平均TF-IDF值
        centroid = X_dense[mask].mean(axis=0)

        # 取top关键词
        top_indices = centroid.argsort()[-n_top_words:][::-1]
        keywords = [(feature_names[i], centroid[i]) for i in top_indices
                     if centroid[i] > 0]

        # 示例文档（取TF-IDF总量最高的）
        doc_sums = X_dense[mask].sum(axis=1)
        example_indices = np.where(mask)[0][doc_sums.argsort()[-3:][::-1]]

        cluster_info[cluster_id] = {
            'keywords': keywords,
            'count': int(count),
            'percentage': count / len(labels) * 100,
            'example_indices': example_indices.tolist()
        }

    return cluster_info


def plot_cluster_distribution(cluster_info: dict, output_path: str):
    """绘制聚类分布图"""
    cluster_ids = sorted(cluster_info.keys())
    counts = [cluster_info[c]['count'] for c in cluster_ids]
    percentages = [cluster_info[c]['percentage'] for c in cluster_ids]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 数量分布
    colors = plt.cm.Set3(np.linspace(0, 1, len(cluster_ids)))
    axes[0].bar(range(len(cluster_ids)), counts, color=colors)
    axes[0].set_xticks(range(len(cluster_ids)))
    axes[0].set_xticklabels([f'聚类{c + 1}' for c in cluster_ids])
    axes[0].set_ylabel('文档数量', fontsize=12)
    axes[0].set_title('各聚类文档数量', fontsize=13, fontweight='bold')

    # 饼图
    axes[1].pie(counts, labels=[f'聚类{c + 1}' for c in cluster_ids],
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[1].set_title('各聚类占比', fontsize=13, fontweight='bold')

    fig.suptitle('聚类分布分析', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  聚类分布图已保存: {output_path}")


def plot_tsne(X_sparse, labels, title: str, output_path: str,
              perplexity: int = 30, sample_size: int = 5000):
    """t-SNE降维可视化"""
    print(f"  正在计算t-SNE (样本数: {min(sample_size, X_sparse.shape[0])})...")

    # 子采样
    if X_sparse.shape[0] > sample_size:
        indices = np.random.RandomState(RANDOM_SEED).choice(
            X_sparse.shape[0], sample_size, replace=False
        )
        X_sample = X_sparse[indices]
        labels_sample = labels[indices]
    else:
        X_sample = X_sparse
        labels_sample = labels

    # 先SVD降维到50维
    svd = TruncatedSVD(n_components=50, random_state=RANDOM_SEED)
    X_50d = svd.fit_transform(X_sample)

    # t-SNE降到2维
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=RANDOM_SEED,
                max_iter=1000, learning_rate='auto', init='pca')
    X_2d = tsne.fit_transform(X_50d)

    # 绘图
    unique_labels = sorted(set(labels_sample))
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels_sample == label
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=[colors[i]], label=f'聚类{label + 1}',
                   alpha=0.6, s=20)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlabel('t-SNE维度1', fontsize=11)
    ax.set_ylabel('t-SNE维度2', fontsize=11)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  t-SNE图已保存: {output_path}")


def gender_cluster_analysis(zhihu_df, labels) -> dict:
    """分析不同性别的聚类分布"""
    import pandas as pd
    zhihu_df = zhihu_df.copy()
    zhihu_df['cluster'] = labels

    # 只分析男性和女性
    gender_df = zhihu_df[zhihu_df['gender'].isin(['0', '1'])].copy()
    gender_df['gender_label'] = gender_df['gender'].map({'0': '男', '1': '女'})

    cross_tab = pd.crosstab(gender_df['gender_label'], gender_df['cluster'],
                            normalize='index') * 100

    print("\n  性别聚类分布 (%):")
    print(cross_tab.to_string())

    return cross_tab


def plot_gender_cluster(cross_tab, output_path: str):
    """绘制性别聚类分布图"""
    fig, ax = plt.subplots(figsize=(10, 6))

    cross_tab.plot(kind='bar', ax=ax, width=0.7, alpha=0.85)

    ax.set_xlabel('性别', fontsize=12)
    ax.set_ylabel('占比 (%)', fontsize=12)
    ax.set_title('不同性别的聚类分布', fontsize=14, fontweight='bold')
    ax.legend(title='聚类', fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  性别聚类分布图已保存: {output_path}")


def main():
    """执行聚类分析"""
    set_seed(RANDOM_SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤6: 聚类分析 (知乎择偶观)")
    print("=" * 60)

    # 加载数据
    zhihu_df = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl'), 'rb'))
    zhihu_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_tfidf_sklearn.pkl'), 'rb'))

    X = zhihu_tfidf['matrix']
    features = zhihu_tfidf['features']
    print(f"\n  数据维度: {X.shape}")

    # ============================================================
    # 肘部法则 + 轮廓系数
    # ============================================================
    print("\n--- 寻找最优K ---")
    optimal_k, k_results = find_optimal_k(X, k_range=range(2, 9))
    plot_elbow_silhouette(
        k_results,
        os.path.join(FIGURES_DIR, 'elbow_silhouette.png'),
        optimal_k=optimal_k
    )

    # ============================================================
    # K-Means聚类
    # ============================================================
    print(f"\n--- K-Means聚类 (K={optimal_k}) ---")
    kmeans = KMeans(
        n_clusters=optimal_k, random_state=RANDOM_SEED,
        n_init=10, max_iter=300
    )
    labels = kmeans.fit_predict(X)
    print(f"  聚类完成, 各簇数量:")
    for c in range(optimal_k):
        print(f"    聚类{c + 1}: {(labels == c).sum()} 篇")

    # ============================================================
    # 聚类关键词分析
    # ============================================================
    print("\n--- 聚类关键词分析 ---")
    cluster_info = analyze_clusters(
        zhihu_df['tokens'].tolist(), labels, features, X
    )
    for c in sorted(cluster_info.keys()):
        info = cluster_info[c]
        print(f"\n  聚类{c + 1} ({info['count']}篇, {info['percentage']:.1f}%):")
        print(f"    关键词: {' | '.join([f'{w}({s:.3f})' for w, s in info['keywords'][:8]])}")

    plot_cluster_distribution(
        cluster_info,
        os.path.join(FIGURES_DIR, 'cluster_distribution.png')
    )

    # ============================================================
    # t-SNE可视化
    # ============================================================
    print("\n--- t-SNE可视化 ---")
    plot_tsne(X, labels,
              f'知乎择偶观 K-Means聚类 (K={optimal_k})',
              os.path.join(FIGURES_DIR, 'tsne_clusters.png'))

    # ============================================================
    # 性别聚类分析
    # ============================================================
    print("\n--- 性别聚类分析 ---")
    cross_tab = gender_cluster_analysis(zhihu_df, labels)
    plot_gender_cluster(
        cross_tab,
        os.path.join(FIGURES_DIR, 'gender_cluster_distribution.png')
    )

    # 保存结果
    import joblib
    joblib.dump(kmeans, os.path.join(MODELS_DIR, 'kmeans_model.joblib'))
    pickle.dump({
        'labels': labels,
        'optimal_k': optimal_k,
        'cluster_info': cluster_info,
        'cross_tab': cross_tab,
        'k_results': k_results
    }, open(os.path.join(CACHE_DIR, 'clustering_results.pkl'), 'wb'))

    print("\n  聚类分析完成!")


if __name__ == '__main__':
    main()
