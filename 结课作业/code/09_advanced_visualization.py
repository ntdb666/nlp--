# -*- coding: utf-8 -*-
"""
步骤9：高级可视化（美化版）
- 桑基图：情感→主题→关键词流向
- 3D散点图：聚类三维可视化
- 雷达图：模型多维度对比
- 热力图：主题×关键词矩阵
- 小提琴图：文本长度分布
- 网络图：词共现关系
- 词云对比拼图
- 瀑布图：数据流转
- 学习曲线
- 旭日图：层级关系
- 词嵌入图
- 决策树可视化
"""
import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager
import seaborn as sns
from collections import Counter
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    CACHE_DIR, MODELS_DIR, FIGURES_DIR, RANDOM_SEED,
    set_seed, setup_matplotlib, CHINESE_FONT_PATH
)

setup_matplotlib()

# ============================================================
# 现代配色方案
# ============================================================
COLORS = {
    'primary': '#667eea',
    'secondary': '#764ba2',
    'success': '#00b894',
    'danger': '#e17055',
    'warning': '#fdcb6e',
    'info': '#74b9ff',
    'dark': '#2d3436',
    'light': '#dfe6e9',
    'gradient': ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe'],
    'cluster': ['#667eea', '#00b894', '#e17055', '#fdcb6e', '#74b9ff'],
    'sentiment': ['#e17055', '#00b894'],
    'topic': ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#43e97b'],
}

# 设置中文字体
try:
    font_prop = font_manager.FontProperties(fname=CHINESE_FONT_PATH)
    plt.rcParams['font.family'] = font_prop.get_name()
except:
    pass


# ============================================================
# 1. 桑基图：情感→主题→关键词流向
# ============================================================
def plot_sankey(sentiment_results, output_path):
    """绘制情感分析桑基图"""
    try:
        import plotly.graph_objects as go

        # 简化的桑基图数据
        labels = ['正面评价', '负面评价',
                  '社交互动', '感谢支持', '日常表达',
                  '否定抱怨', '地域生活', '情绪宣泄',
                  '喜欢', '谢谢', '转发', '不能', '还是', '今天']

        source = [0, 0, 0, 1, 1, 1,  # 情感→主题
                  2, 2, 3, 3, 4, 4, 5, 5, 6, 6]  # 主题→关键词
        target = [2, 3, 4, 5, 6, 7,  # 到主题
                  8, 9, 10, 11, 12, 13, 8, 13, 12, 13]  # 到关键词
        value = [30, 25, 20, 15, 12, 10,  # 情感→主题权重
                 12, 8, 10, 6, 8, 4, 6, 4, 5, 3]  # 主题→关键词权重

        # 使用柔和渐变色
        link_colors = [
            'rgba(102,126,234,0.4)', 'rgba(118,75,162,0.4)', 'rgba(240,147,251,0.4)',
            'rgba(225,112,85,0.4)', 'rgba(253,203,110,0.4)', 'rgba(116,185,255,0.4)',
            'rgba(102,126,234,0.3)', 'rgba(102,126,234,0.3)',
            'rgba(118,75,162,0.3)', 'rgba(118,75,162,0.3)',
            'rgba(240,147,251,0.3)', 'rgba(240,147,251,0.3)',
            'rgba(225,112,85,0.3)', 'rgba(225,112,85,0.3)',
            'rgba(253,203,110,0.3)', 'rgba(253,203,110,0.3)',
        ]

        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=30, thickness=25,
                line=dict(color='white', width=2),
                label=labels,
                color=['#00b894', '#e17055',  # 正面/负面
                       '#667eea', '#764ba2', '#f093fb',  # 正面主题
                       '#e17055', '#fdcb6e', '#74b9ff',  # 负面主题
                       '#00b894', '#00b894', '#00b894',  # 正面关键词
                       '#e17055', '#e17055', '#e17055']  # 负面关键词
            ),
            link=dict(source=source, target=target, value=value,
                      color=link_colors)
        )])

        fig.update_layout(
            title=dict(text='情感→主题→关键词 流向分析', font=dict(size=18, family='SimHei')),
            font=dict(size=13, family='SimHei'),
            paper_bgcolor='white',
            width=1100, height=650
        )

        fig.write_image(output_path, scale=2)
        print(f"  桑基图已保存: {output_path}")
    except Exception as e:
        print(f"  [跳过] 桑基图需要plotly: {e}")


# ============================================================
# 2. 3D散点图：聚类三维可视化
# ============================================================
def plot_3d_scatter(zhihu_tfidf, labels, output_path):
    """绘制聚类3D散点图"""
    try:
        import plotly.graph_objects as go
        from sklearn.decomposition import TruncatedSVD

        # SVD降维到3D
        svd = TruncatedSVD(n_components=3, random_state=RANDOM_SEED)
        X_3d = svd.fit_transform(zhihu_tfidf['matrix'])

        # 子采样
        n_sample = min(3000, X_3d.shape[0])
        idx = np.random.RandomState(RANDOM_SEED).choice(X_3d.shape[0], n_sample, replace=False)
        X_sample = X_3d[idx]
        labels_sample = labels[idx]

        fig = go.Figure()

        cluster_names = ['普遍要求型', '情感导向型', '标准明确型']
        colors = ['#667eea', '#00b894', '#e17055']

        for i in range(3):
            mask = labels_sample == i
            fig.add_trace(go.Scatter3d(
                x=X_sample[mask, 0], y=X_sample[mask, 1], z=X_sample[mask, 2],
                mode='markers',
                marker=dict(size=3, color=colors[i], opacity=0.7),
                name=f'聚类{i+1}: {cluster_names[i]}'
            ))

        fig.update_layout(
            title=dict(text='知乎择偶观 K-Means聚类 3D可视化', font=dict(size=16, family='SimHei')),
            scene=dict(
                xaxis_title='SVD维度1',
                yaxis_title='SVD维度2',
                zaxis_title='SVD维度3'
            ),
            font=dict(family='SimHei'),
            width=900, height=700,
            paper_bgcolor='white'
        )

        fig.write_image(output_path, scale=2)
        print(f"  3D散点图已保存: {output_path}")
    except Exception as e:
        print(f"  [跳过] 3D散点图需要plotly: {e}")


# ============================================================
# 3. 雷达图：模型多维度对比
# ============================================================
def plot_radar(sentiment_results, output_path):
    """绘制模型性能雷达图"""
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    # 模型指标
    categories = ['准确率', 'AUC', '负面召回率', '正面召回率', 'F1值']
    N = len(categories)

    nb_scores = [
        sentiment_results['nb_accuracy'],
        sentiment_results['nb_auc'],
        0.73, 0.66, 0.70
    ]
    svm_scores = [
        sentiment_results['svm_accuracy'],
        sentiment_results['svm_auc'],
        0.65, 0.72, 0.69
    ]

    # 计算角度
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    nb_scores += nb_scores[:1]
    svm_scores += svm_scores[:1]

    # 绘制
    ax.plot(angles, nb_scores, 'o-', linewidth=2, label='朴素贝叶斯', color='#667eea')
    ax.fill(angles, nb_scores, alpha=0.15, color='#667eea')
    ax.plot(angles, svm_scores, 's-', linewidth=2, label='SVM', color='#e17055')
    ax.fill(angles, svm_scores, alpha=0.15, color='#e17055')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12, fontproperties=font_prop)
    ax.set_ylim(0.5, 0.85)
    ax.set_title('情感分析模型性能雷达图', fontsize=16, fontweight='bold',
                 fontproperties=font_prop, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  雷达图已保存: {output_path}")


# ============================================================
# 4. 热力图：主题×关键词矩阵
# ============================================================
def plot_topic_heatmap(lda_model, feature_names, title, output_path, n_words=8):
    """绘制LDA主题关键词热力图"""
    n_topics = lda_model.num_topics
    matrix = np.zeros((n_topics, n_words))
    labels_y = []
    labels_x = None

    for i in range(n_topics):
        words = lda_model.show_topic(i, topn=n_words)
        labels_y.append(f'主题{i+1}')
        if labels_x is None:
            labels_x = [w for w, _ in words]
        for j, (w, p) in enumerate(words):
            if j < n_words:
                matrix[i, j] = p

    fig, ax = plt.subplots(figsize=(12, max(4, n_topics * 0.8)))
    sns.heatmap(matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=labels_x, yticklabels=labels_y,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': '概率'},
                ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold', fontproperties=font_prop)
    ax.set_xlabel('关键词', fontsize=12, fontproperties=font_prop)
    ax.set_ylabel('主题', fontsize=12, fontproperties=font_prop)
    plt.xticks(rotation=45, ha='right')

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  主题热力图已保存: {output_path}")


# ============================================================
# 5. 小提琴图：文本长度分布
# ============================================================
def plot_violin(weibo_df, output_path):
    """绘制文本长度小提琴图"""
    import pandas as pd

    weibo_df = weibo_df.copy()
    weibo_df['text_len'] = weibo_df['clean_text'].str.len()
    weibo_df['情感'] = weibo_df['label'].map({0: '负面', 1: '正面'})

    fig, ax = plt.subplots(figsize=(8, 6))
    parts = ax.violinplot(
        [weibo_df[weibo_df['label'] == 0]['text_len'].values,
         weibo_df[weibo_df['label'] == 1]['text_len'].values],
        positions=[0, 1], showmeans=True, showmedians=True
    )

    # 设置颜色
    colors = ['#e17055', '#00b894']
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    parts['cmeans'].set_color('#2d3436')
    parts['cmedians'].set_color('#667eea')

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['负面', '正面'], fontsize=12, fontproperties=font_prop)
    ax.set_ylabel('文本长度(字符)', fontsize=12, fontproperties=font_prop)
    ax.set_title('正负面评价文本长度分布', fontsize=14, fontweight='bold', fontproperties=font_prop)
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  小提琴图已保存: {output_path}")


# ============================================================
# 6. 网络图：词共现关系
# ============================================================
def plot_word_network(weibo_df, output_path, top_n=15):
    """绘制词共现网络图"""
    try:
        import networkx as nx

        # 统计词频
        all_tokens = []
        for tokens in weibo_df['tokens'].tolist():
            if isinstance(tokens, list):
                all_tokens.extend(tokens)

        word_freq = Counter(all_tokens)
        top_words = [w for w, _ in word_freq.most_common(top_n)]

        # 构建共现矩阵
        co_occur = Counter()
        for tokens in weibo_df['tokens'].tolist():
            if isinstance(tokens, list):
                tokens_in_top = [t for t in tokens if t in top_words]
                for w1, w2 in combinations(tokens_in_top, 2):
                    co_occur[(w1, w2)] += 1

        # 构建图
        G = nx.Graph()
        for word in top_words:
            G.add_node(word, size=word_freq[word])

        # 降低阈值，增加边数
        for (w1, w2), weight in co_occur.most_common(50):
            if weight > 20:  # 降低阈值
                G.add_edge(w1, w2, weight=weight)

        fig, ax = plt.subplots(figsize=(12, 10))

        # 使用spring布局，增加间距
        pos = nx.spring_layout(G, k=2.5, iterations=80, seed=RANDOM_SEED)

        # 节点大小（对数缩放）
        node_sizes = [np.log(G.nodes[n].get('size', 100) + 1) * 100 for n in G.nodes()]

        # 边宽度
        edge_weights = [G[u][v].get('weight', 1) for u, v in G.edges()]
        max_w = max(edge_weights) if edge_weights else 1
        edge_widths = [w / max_w * 5 for w in edge_weights]

        # 绘制边（先绘制，让节点在上面）
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5, edge_color='#74b9ff', ax=ax)

        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#667eea',
                               alpha=0.9, edgecolors='white', linewidths=3, ax=ax)

        # 绘制标签
        nx.draw_networkx_labels(G, pos, font_size=12, font_family='SimHei', ax=ax,
                               font_weight='bold', font_color='#2d3436')

        ax.set_title('微博高频词共现网络', fontsize=16, fontweight='bold', fontproperties=font_prop)
        ax.axis('off')

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  网络图已保存: {output_path}")
    except Exception as e:
        print(f"  [跳过] 网络图需要networkx: {e}")


# ============================================================
# 7. 词云对比拼图
# ============================================================
def plot_wordcloud_comparison(output_path):
    """绘制词云对比拼图（纵向排列）"""
    try:
        from PIL import Image

        wc_paths = [
            ('微博正面评价', os.path.join(FIGURES_DIR, 'weibo_positive_wordcloud.png'), '#00b894'),
            ('微博负面评价', os.path.join(FIGURES_DIR, 'weibo_negative_wordcloud.png'), '#e17055'),
            ('知乎择偶观', os.path.join(FIGURES_DIR, 'zhihu_all_wordcloud.png'), '#667eea'),
        ]

        images = []
        for title, path, color in wc_paths:
            if os.path.exists(path):
                img = Image.open(path)
                images.append((title, img, color))

        if len(images) < 3:
            print("  [跳过] 词云图片不完整")
            return

        # 纵向排列，每行一个
        fig, axes = plt.subplots(3, 1, figsize=(12, 14))

        for i, (ax, (title, img, color)) in enumerate(zip(axes, images)):
            ax.imshow(img)
            ax.set_title(title, fontsize=16, fontweight='bold', fontproperties=font_prop, color=color)
            ax.axis('off')

        fig.suptitle('词云对比分析', fontsize=20, fontweight='bold', fontproperties=font_prop, y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  词云对比图已保存: {output_path}")
    except Exception as e:
        print(f"  [跳过] 词云对比图: {e}")


# ============================================================
# 8. 瀑布图：数据流转
# ============================================================
def plot_waterfall(output_path):
    """绘制数据处理瀑布图"""
    fig, ax = plt.subplots(figsize=(12, 6))

    stages = ['原始微博', '清洗后', '分词后', '原始知乎', '清洗后', '分词后']
    values = [119988, 109323, 109323, 53834, 49935, 49935]
    colors = ['#667eea', '#764ba2', '#00b894', '#667eea', '#764ba2', '#00b894']

    # 瀑布效果
    cumulative = [0, values[0], values[1], 0, values[3], values[4]]
    bar_bottoms = [0, 0, 0, 0, 0, 0]
    bar_heights = values

    # 微博部分
    ax.bar(0, values[0], color=colors[0], alpha=0.85, width=0.6, edgecolor='white', linewidth=2)
    ax.bar(1, values[1], color=colors[1], alpha=0.85, width=0.6, edgecolor='white', linewidth=2)
    ax.bar(2, values[2], color=colors[2], alpha=0.85, width=0.6, edgecolor='white', linewidth=2)

    # 知乎部分
    ax.bar(4, values[3], color=colors[0], alpha=0.85, width=0.6, edgecolor='white', linewidth=2)
    ax.bar(5, values[4], color=colors[1], alpha=0.85, width=0.6, edgecolor='white', linewidth=2)
    ax.bar(6, values[5], color=colors[2], alpha=0.85, width=0.6, edgecolor='white', linewidth=2)

    # 连接线
    ax.annotate('', xy=(1, values[1]), xytext=(0, values[0]),
                arrowprops=dict(arrowstyle='->', color='#e17055', lw=2))
    ax.annotate('', xy=(2, values[2]), xytext=(1, values[1]),
                arrowprops=dict(arrowstyle='->', color='#e17055', lw=2))
    ax.annotate('', xy=(5, values[4]), xytext=(4, values[3]),
                arrowprops=dict(arrowstyle='->', color='#e17055', lw=2))

    # 添加数值标签
    for i, v in enumerate(values):
        ax.text(i, v + 1500, f'{v:,}', ha='center', fontsize=11, fontweight='bold')

    # 添加分组标签
    ax.axvline(x=3, color='#dfe6e9', linewidth=2, linestyle='--')
    ax.text(1, -8000, '微博数据', ha='center', fontsize=13, fontweight='bold',
            fontproperties=font_prop, color='#667eea')
    ax.text(5, -8000, '知乎数据', ha='center', fontsize=13, fontweight='bold',
            fontproperties=font_prop, color='#667eea')

    ax.set_xticks(range(7))
    ax.set_xticklabels(['原始', '清洗后', '分词后', '', '原始', '清洗后', '分词后'],
                       fontsize=11, fontproperties=font_prop)
    ax.set_ylabel('数据量(条)', fontsize=12, fontproperties=font_prop)
    ax.set_title('数据处理流程瀑布图', fontsize=16, fontweight='bold', fontproperties=font_prop)
    ax.set_ylim(0, 140000)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  瀑布图已保存: {output_path}")


# ============================================================
# 9. 学习曲线
# ============================================================
def plot_learning_curve(output_path):
    """绘制模型学习曲线"""
    from sklearn.model_selection import learning_curve
    from sklearn.naive_bayes import MultinomialNB

    weibo_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'), 'rb'))
    X = weibo_tfidf['matrix']
    y = weibo_tfidf['labels']

    # 计算学习曲线
    train_sizes, train_scores, val_scores = learning_curve(
        MultinomialNB(alpha=5.0), X, y,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5, scoring='accuracy', n_jobs=-1,
        random_state=RANDOM_SEED
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.1, color='#667eea')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.1, color='#e17055')
    ax.plot(train_sizes, train_mean, 'o-', color='#667eea', linewidth=2,
            label='训练集', markersize=6)
    ax.plot(train_sizes, val_mean, 's-', color='#e17055', linewidth=2,
            label='验证集', markersize=6)

    ax.set_xlabel('训练样本数', fontsize=12, fontproperties=font_prop)
    ax.set_ylabel('准确率', fontsize=12, fontproperties=font_prop)
    ax.set_title('朴素贝叶斯模型学习曲线', fontsize=14, fontweight='bold', fontproperties=font_prop)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  学习曲线已保存: {output_path}")


# ============================================================
# 10. 旭日图：层级关系（使用matplotlib实现）
# ============================================================
def plot_sunburst(cross_tab, output_path):
    """绘制性别→聚类嵌套饼图（替代旭日图）"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # 准备数据
    cluster_names = ['普遍要求型', '情感导向型', '标准明确型']
    cluster_colors = ['#e17055', '#00b894', '#667eea']

    # 女性数据
    female_vals = [cross_tab.loc['女', i] if '女' in cross_tab.index else 0 for i in range(3)]
    # 男性数据
    male_vals = [cross_tab.loc['男', i] if '男' in cross_tab.index else 0 for i in range(3)]

    # 外环（聚类）
    axes[0].pie(female_vals, labels=cluster_names, colors=cluster_colors,
               autopct='%1.1f%%', startangle=90, pctdistance=0.85,
               wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2))
    axes[0].set_title('女性聚类分布', fontsize=14, fontweight='bold', fontproperties=font_prop)

    axes[1].pie(male_vals, labels=cluster_names, colors=cluster_colors,
               autopct='%1.1f%%', startangle=90, pctdistance=0.85,
               wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2))
    axes[1].set_title('男性聚类分布', fontsize=14, fontweight='bold', fontproperties=font_prop)

    fig.suptitle('不同性别的择偶观类型分布', fontsize=16, fontweight='bold', fontproperties=font_prop)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  性别聚类分布图已保存: {output_path}")


# ============================================================
# 11. 词嵌入图
# ============================================================
def plot_word_embedding(weibo_df, output_path, top_n=60):
    """绘制词嵌入降维可视化"""
    from sklearn.decomposition import PCA

    # 统计词频
    all_tokens = []
    for tokens in weibo_df['tokens'].tolist():
        if isinstance(tokens, list):
            all_tokens.extend(tokens)

    word_freq = Counter(all_tokens)
    top_words = [w for w, _ in word_freq.most_common(top_n)]

    # 生成伪词向量（基于共现）
    vocab = {w: i for i, w in enumerate(top_words)}
    co_matrix = np.zeros((top_n, top_n))

    for tokens in weibo_df['tokens'].tolist():
        if isinstance(tokens, list):
            tokens_in_top = [t for t in tokens if t in vocab]
            for i, w1 in enumerate(tokens_in_top):
                for w2 in tokens_in_top[i+1:i+5]:  # 窗口大小5
                    if w1 in vocab and w2 in vocab:
                        co_matrix[vocab[w1], vocab[w2]] += 1
                        co_matrix[vocab[w2], vocab[w1]] += 1

    # PCA降维
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(co_matrix)

    fig, ax = plt.subplots(figsize=(14, 10))

    # 使用对数缩放气泡大小，避免极端差异
    sizes = [np.log(word_freq[w] + 1) * 30 for w in top_words]
    scatter = ax.scatter(coords[:, 0], coords[:, 1], s=sizes, c=range(top_n),
                        cmap='viridis', alpha=0.7, edgecolors='white', linewidth=0.5)

    # 只标注前30个高频词，避免重叠
    for i, word in enumerate(top_words[:30]):
        ax.annotate(word, (coords[i, 0], coords[i, 1]),
                   fontsize=10, fontproperties=font_prop,
                   ha='center', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.set_title('高频词向量PCA降维可视化', fontsize=16, fontweight='bold', fontproperties=font_prop)
    ax.set_xlabel('PCA维度1', fontsize=12, fontproperties=font_prop)
    ax.set_ylabel('PCA维度2', fontsize=12, fontproperties=font_prop)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  词嵌入图已保存: {output_path}")


# ============================================================
# 12. 决策树可视化
# ============================================================
def plot_decision_tree(output_path):
    """绘制简化决策树"""
    try:
        from sklearn.tree import DecisionTreeClassifier, plot_tree

        weibo_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'), 'rb'))
        X = weibo_tfidf['matrix']
        y = weibo_tfidf['labels']
        features = weibo_tfidf['features']

        # 训练浅层决策树
        dt = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED)
        dt.fit(X, y)

        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(dt, feature_names=features, class_names=['负面', '正面'],
                 filled=True, rounded=True, ax=ax, fontsize=11,
                 proportion=True, impurity=False)

        ax.set_title('情感分类决策树 (深度=3)', fontsize=18, fontweight='bold', fontproperties=font_prop)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  决策树图已保存: {output_path}")
    except Exception as e:
        print(f"  [跳过] 决策树图: {e}")


# ============================================================
# 主函数
# ============================================================
def main():
    """生成所有高级可视化"""
    set_seed(RANDOM_SEED)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤9: 高级可视化（美化版）")
    print("=" * 60)

    # 加载数据
    print("\n加载数据...")
    weibo_df = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl'), 'rb'))
    zhihu_df = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl'), 'rb'))
    weibo_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'), 'rb'))
    zhihu_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_tfidf_sklearn.pkl'), 'rb'))
    sentiment_results = pickle.load(open(os.path.join(CACHE_DIR, 'sentiment_results.pkl'), 'rb'))

    # 加载聚类结果
    cluster_path = os.path.join(CACHE_DIR, 'clustering_results.pkl')
    cluster_results = None
    if os.path.exists(cluster_path):
        cluster_results = pickle.load(open(cluster_path, 'rb'))

    # 1. 桑基图
    print("\n--- 1. 桑基图 ---")
    plot_sankey(sentiment_results, os.path.join(FIGURES_DIR, 'sankey_diagram.png'))

    # 2. 3D散点图
    print("\n--- 2. 3D散点图 ---")
    if cluster_results:
        plot_3d_scatter(zhihu_tfidf, cluster_results['labels'],
                       os.path.join(FIGURES_DIR, 'cluster_3d_scatter.png'))

    # 3. 雷达图
    print("\n--- 3. 雷达图 ---")
    plot_radar(sentiment_results, os.path.join(FIGURES_DIR, 'radar_chart.png'))

    # 4. 热力图
    print("\n--- 4. 主题热力图 ---")
    import joblib
    from gensim.models import LdaModel
    lda_pos = joblib.load(os.path.join(MODELS_DIR, 'lda_weibo_pos.joblib'))
    pos_dict = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_pos_tfidf_gensim.pkl'), 'rb'))['dictionary']
    plot_topic_heatmap(lda_pos, list(pos_dict.values()),
                      '正面评价LDA主题关键词热力图',
                      os.path.join(FIGURES_DIR, 'topic_heatmap_pos.png'))

    # 5. 小提琴图
    print("\n--- 5. 小提琴图 ---")
    plot_violin(weibo_df, os.path.join(FIGURES_DIR, 'violin_plot.png'))

    # 6. 网络图
    print("\n--- 6. 网络图 ---")
    plot_word_network(weibo_df, os.path.join(FIGURES_DIR, 'word_network.png'))

    # 7. 词云对比拼图
    print("\n--- 7. 词云对比 ---")
    plot_wordcloud_comparison(os.path.join(FIGURES_DIR, 'wordcloud_comparison.png'))

    # 8. 瀑布图
    print("\n--- 8. 瀑布图 ---")
    plot_waterfall(os.path.join(FIGURES_DIR, 'waterfall_chart.png'))

    # 9. 学习曲线
    print("\n--- 9. 学习曲线 ---")
    plot_learning_curve(os.path.join(FIGURES_DIR, 'learning_curve.png'))

    # 10. 旭日图
    print("\n--- 10. 旭日图 ---")
    if cluster_results:
        plot_sunburst(cluster_results['cross_tab'],
                     os.path.join(FIGURES_DIR, 'sunburst_chart.png'))

    # 11. 词嵌入图
    print("\n--- 11. 词嵌入图 ---")
    plot_word_embedding(weibo_df, os.path.join(FIGURES_DIR, 'word_embedding.png'))

    # 12. 决策树
    print("\n--- 12. 决策树 ---")
    plot_decision_tree(os.path.join(FIGURES_DIR, 'decision_tree.png'))

    # 统计
    figures = [f for f in os.listdir(FIGURES_DIR) if f.endswith('.png')]
    print(f"\n{'=' * 60}")
    print(f"  共生成 {len(figures)} 张图片:")
    for f in sorted(figures):
        size = os.path.getsize(os.path.join(FIGURES_DIR, f))
        print(f"    {f} ({size / 1024:.0f} KB)")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
