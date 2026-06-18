# -*- coding: utf-8 -*-
"""
步骤4：LDA主题模型
- 正面评价主题模型
- 负面评价主题模型
- 知乎择偶观主题模型
- 一致性得分选最优主题数
"""
import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    CACHE_DIR, MODELS_DIR, FIGURES_DIR, RANDOM_SEED,
    set_seed, setup_matplotlib
)
from utils.text_utils import get_stopwords

setup_matplotlib()

# 子采样数量（加速一致性搜索）
SUBSAMPLE_SIZE = 2000


def find_optimal_topics(dictionary, corpus, texts,
                        topic_range=None, coherence='c_v',
                        sample_size: int = SUBSAMPLE_SIZE):
    """
    通过一致性得分寻找最优主题数
    返回: (best_k, scores_dict)
    """
    from gensim.models import LdaModel
    from gensim.models.coherencemodel import CoherenceModel

    if topic_range is None:
        topic_range = range(3, 13)

    # 子采样加速
    if len(texts) > sample_size:
        indices = np.random.RandomState(RANDOM_SEED).choice(
            len(texts), sample_size, replace=False
        )
        sample_texts = [texts[i] for i in indices]
        sample_corpus = [corpus[i] for i in indices]
    else:
        sample_texts = texts
        sample_corpus = corpus

    scores = {}
    for k in topic_range:
        print(f"    尝试主题数 k={k}...")
        model = LdaModel(
            corpus=sample_corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=RANDOM_SEED,
            chunksize=1000,
            passes=2,           # 搜索阶段减少passes加速
            iterations=20,      # 搜索阶段减少iterations加速
            alpha='auto',
            eta='auto'
        )

        cm = CoherenceModel(
            model=model,
            texts=sample_texts,
            dictionary=dictionary,
            coherence=coherence
        )
        score = cm.get_coherence()
        scores[k] = score
        print(f"      一致性得分: {score:.4f}")

    best_k = max(scores, key=scores.get)
    print(f"    最优主题数: {best_k} (得分: {scores[best_k]:.4f})")
    return best_k, scores


def plot_coherence_scores(scores: dict, title: str, output_path: str):
    """绘制一致性得分曲线"""
    ks = sorted(scores.keys())
    vals = [scores[k] for k in ks]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, vals, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('主题数 (K)', fontsize=12)
    ax.set_ylabel('一致性得分 (C_v)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.3)

    # 标注最高点
    best_k = ks[np.argmax(vals)]
    best_score = max(vals)
    ax.annotate(f'最优K={best_k}\n得分={best_score:.4f}',
                xy=(best_k, best_score),
                xytext=(best_k + 1, best_score - 0.02),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10, color='red')

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  一致性曲线已保存: {output_path}")


def train_lda(corpus, dictionary, num_topics: int = 8,
              chunksize: int = 2000, passes: int = 10,
              iterations: int = 50):
    """训练LDA模型"""
    from gensim.models import LdaModel

    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=RANDOM_SEED,
        chunksize=chunksize,
        passes=passes,
        iterations=iterations,
        alpha='auto',
        eta='auto'
    )
    return model


def extract_topics(model, num_words: int = 10):
    """提取主题关键词"""
    topics = []
    for idx in range(model.num_topics):
        topic_words = model.show_topic(idx, topn=num_words)
        topics.append(topic_words)
    return topics


def print_topics(topics: list, title: str = ""):
    """打印主题关键词"""
    print(f"\n  {title}")
    print("  " + "-" * 50)
    for i, words in enumerate(topics):
        word_str = " | ".join([f"{w}({p:.3f})" for w, p in words])
        print(f"  主题{i + 1}: {word_str}")


def plot_topic_keywords(topics: list, title: str, output_path: str,
                        n_words: int = 8):
    """绘制主题关键词条形图"""
    n_topics = len(topics)
    fig, axes = plt.subplots(n_topics, 1, figsize=(12, 3 * n_topics))
    if n_topics == 1:
        axes = [axes]

    colors = plt.cm.Set3(np.linspace(0, 1, n_topics))

    for i, (words, ax) in enumerate(zip(topics, axes)):
        words_subset = words[:n_words]
        labels = [w for w, _ in words_subset]
        values = [p for _, p in words_subset]

        y_pos = np.arange(len(labels))
        ax.barh(y_pos, values, color=colors[i], alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel('概率', fontsize=10)
        ax.set_title(f'主题 {i + 1}', fontsize=12, fontweight='bold')
        ax.invert_yaxis()

    fig.suptitle(title, fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  主题关键词图已保存: {output_path}")


def assign_dominant_topic(model, corpus):
    """为每篇文档分配主导主题"""
    topic_assignments = []
    for bow in corpus:
        topic_dist = model.get_document_topics(bow, minimum_probability=0.0)
        if topic_dist:
            dominant = max(topic_dist, key=lambda x: x[1])
            topic_assignments.append(dominant[0])
        else:
            topic_assignments.append(-1)
    return topic_assignments


def main():
    """执行LDA主题建模"""
    set_seed(RANDOM_SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤4: LDA主题模型")
    print("=" * 60)

    stopwords = get_stopwords()

    # ============================================================
    # 微博正面评价主题模型
    # ============================================================
    print("\n--- 微博正面评价主题模型 ---")
    pos_data = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_pos_tfidf_gensim.pkl'), 'rb'))
    weibo_df = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl'), 'rb'))
    pos_texts = weibo_df[weibo_df['label'] == 1]['tokens'].tolist()

    print("  寻找最优主题数...")
    best_k_pos, pos_scores = find_optimal_topics(
        pos_data['dictionary'], pos_data['corpus'], pos_texts,
        topic_range=range(3, 6)  # 缩减搜索范围加速
    )
    plot_coherence_scores(
        pos_scores, '正面评价 - LDA一致性得分',
        os.path.join(FIGURES_DIR, 'coherence_weibo_pos.png')
    )

    print(f"\n  使用 K={best_k_pos} 训练正面LDA模型...")
    lda_pos = train_lda(pos_data['corpus'], pos_data['dictionary'], num_topics=best_k_pos)
    topics_pos = extract_topics(lda_pos)
    print_topics(topics_pos, f"正面评价主题 (K={best_k_pos})")
    plot_topic_keywords(
        topics_pos, f'正面评价主题关键词 (K={best_k_pos})',
        os.path.join(FIGURES_DIR, 'topic_keywords_weibo_pos.png')
    )
    joblib.dump(lda_pos, os.path.join(MODELS_DIR, 'lda_weibo_pos.joblib'))

    # ============================================================
    # 微博负面评价主题模型
    # ============================================================
    print("\n--- 微博负面评价主题模型 ---")
    neg_data = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_neg_tfidf_gensim.pkl'), 'rb'))
    neg_texts = weibo_df[weibo_df['label'] == 0]['tokens'].tolist()

    print("  寻找最优主题数...")
    best_k_neg, neg_scores = find_optimal_topics(
        neg_data['dictionary'], neg_data['corpus'], neg_texts,
        topic_range=range(3, 6)  # 缩减搜索范围加速
    )
    plot_coherence_scores(
        neg_scores, '负面评价 - LDA一致性得分',
        os.path.join(FIGURES_DIR, 'coherence_weibo_neg.png')
    )

    print(f"\n  使用 K={best_k_neg} 训练负面LDA模型...")
    lda_neg = train_lda(neg_data['corpus'], neg_data['dictionary'], num_topics=best_k_neg)
    topics_neg = extract_topics(lda_neg)
    print_topics(topics_neg, f"负面评价主题 (K={best_k_neg})")
    plot_topic_keywords(
        topics_neg, f'负面评价主题关键词 (K={best_k_neg})',
        os.path.join(FIGURES_DIR, 'topic_keywords_weibo_neg.png')
    )
    joblib.dump(lda_neg, os.path.join(MODELS_DIR, 'lda_weibo_neg.joblib'))

    # ============================================================
    # 知乎择偶观主题模型
    # ============================================================
    print("\n--- 知乎择偶观主题模型 ---")
    zh_data = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_tfidf_gensim.pkl'), 'rb'))
    zhihu_df = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl'), 'rb'))
    zh_texts = zhihu_df['tokens'].tolist()

    print("  寻找最优主题数...")
    best_k_zh, zh_scores = find_optimal_topics(
        zh_data['dictionary'], zh_data['corpus'], zh_texts,
        topic_range=range(3, 6), sample_size=2000  # 缩减搜索范围加速
    )
    plot_coherence_scores(
        zh_scores, '知乎择偶观 - LDA一致性得分',
        os.path.join(FIGURES_DIR, 'coherence_zhihu.png')
    )

    print(f"\n  使用 K={best_k_zh} 训练知乎LDA模型...")
    lda_zh = train_lda(zh_data['corpus'], zh_data['dictionary'], num_topics=best_k_zh)
    topics_zh = extract_topics(lda_zh)
    print_topics(topics_zh, f"知乎择偶观主题 (K={best_k_zh})")
    plot_topic_keywords(
        topics_zh, f'知乎择偶观主题关键词 (K={best_k_zh})',
        os.path.join(FIGURES_DIR, 'topic_keywords_zhihu.png')
    )
    joblib.dump(lda_zh, os.path.join(MODELS_DIR, 'lda_zhihu.joblib'))

    # 主题分布分析
    dominant_topics = assign_dominant_topic(lda_zh, zh_data['corpus'])
    zhihu_df['dominant_topic'] = dominant_topics
    print(f"\n  知乎主题分布:")
    for t in sorted(set(dominant_topics)):
        if t == -1:
            continue
        count = dominant_topics.count(t)
        print(f"    主题{t + 1}: {count} 篇 ({count / len(dominant_topics) * 100:.1f}%)")

    # 保存主题分布
    pickle.dump({
        'dominant_topics': dominant_topics,
        'lda_model': lda_zh
    }, open(os.path.join(CACHE_DIR, 'zhihu_topic_results.pkl'), 'wb'))

    print("\n  LDA主题模型完成!")


if __name__ == '__main__':
    main()
