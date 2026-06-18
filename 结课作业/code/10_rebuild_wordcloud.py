# -*- coding: utf-8 -*-
"""
重新生成词云（使用新的停用词）
1. 重新预处理微博数据
2. 重新生成词云图
"""
import os
import sys
import pickle
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    CACHE_DIR, FIGURES_DIR, WC_FONT_PATH, WEIBO_CSV,
    setup_matplotlib, set_seed, RANDOM_SEED
)
from utils.text_utils import get_stopwords, clean_weibo_text, tokenize_text
from utils.data_loader import load_weibo_data

setup_matplotlib()
set_seed(RANDOM_SEED)


def freq_from_tokens(token_lists: list) -> dict:
    """将分词结果列表转换为词频字典"""
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    return dict(counter.most_common(300))


def generate_single_wordcloud(word_freq: dict, title: str, output_path: str,
                               colormap: str = 'viridis',
                               width: int = 1200, height: int = 600):
    """生成单张词云并保存"""
    if not word_freq:
        print(f"  跳过空词频: {title}")
        return

    wc = WordCloud(
        font_path=WC_FONT_PATH,
        width=width,
        height=height,
        max_words=150,
        background_color='white',
        colormap=colormap,
        max_font_size=100,
        min_font_size=10,
        random_state=42
    )
    wc.generate_from_frequencies(word_freq)

    fig, ax = plt.subplots(1, 1, figsize=(14, 7))
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  已保存: {output_path}")


def main():
    """重新生成词云"""
    print("\n" + "=" * 60)
    print("  重新生成词云（使用增强停用词）")
    print("=" * 60)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ============================================================
    # 1. 加载停用词（包含微博专用停用词）
    # ============================================================
    print("\n--- 加载停用词 ---")
    stopwords = get_stopwords(add_weibo_stopwords=True)
    print(f"  停用词数量: {len(stopwords)}")
    print(f"  包含微博专用停用词: 是")

    # ============================================================
    # 2. 重新预处理微博数据
    # ============================================================
    print("\n--- 重新预处理微博数据 ---")
    weibo_df = load_weibo_data(WEIBO_CSV)

    # 清洗
    print("  正在清洗文本...")
    weibo_df['clean_text'] = weibo_df['review'].apply(clean_weibo_text)
    weibo_df = weibo_df[weibo_df['clean_text'].str.len() > 0].reset_index(drop=True)

    # 分词（使用增强停用词）
    print("  正在分词（使用增强停用词）...")
    from utils.text_utils import tokenize_corpus
    weibo_df['tokens'] = tokenize_corpus(weibo_df['clean_text'].tolist(), stopwords)
    weibo_df = weibo_df[weibo_df['tokens'].apply(len) > 0].reset_index(drop=True)
    print(f"  分词完成: {len(weibo_df)} 条有效数据")

    # ============================================================
    # 3. 生成词云
    # ============================================================
    print("\n--- 生成微博词云 ---")

    # 正面
    pos_tokens = weibo_df[weibo_df['label'] == 1]['tokens'].tolist()
    pos_freq = freq_from_tokens(pos_tokens)
    generate_single_wordcloud(
        pos_freq, '微博正面评价词云',
        os.path.join(FIGURES_DIR, 'weibo_positive_wordcloud.png'),
        colormap='Greens'
    )

    # 负面
    neg_tokens = weibo_df[weibo_df['label'] == 0]['tokens'].tolist()
    neg_freq = freq_from_tokens(neg_tokens)
    generate_single_wordcloud(
        neg_freq, '微博负面评价词云',
        os.path.join(FIGURES_DIR, 'weibo_negative_wordcloud.png'),
        colormap='Reds'
    )

    # 词云对比图
    print("\n--- 生成词云对比图 ---")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 正面词云
    wc_pos = WordCloud(
        font_path=WC_FONT_PATH,
        width=800, height=400,
        max_words=100,
        background_color='white',
        colormap='Greens',
        max_font_size=80,
        random_state=42
    )
    wc_pos.generate_from_frequencies(pos_freq)
    axes[0].imshow(wc_pos, interpolation='bilinear')
    axes[0].set_title('正面评价词云', fontsize=16, fontweight='bold', color='#00b894')
    axes[0].axis('off')

    # 负面词云
    wc_neg = WordCloud(
        font_path=WC_FONT_PATH,
        width=800, height=400,
        max_words=100,
        background_color='white',
        colormap='Reds',
        max_font_size=80,
        random_state=42
    )
    wc_neg.generate_from_frequencies(neg_freq)
    axes[1].imshow(wc_neg, interpolation='bilinear')
    axes[1].set_title('负面评价词云', fontsize=16, fontweight='bold', color='#e17055')
    axes[1].axis('off')

    fig.suptitle('微博正负面评价词云对比', fontsize=18, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, 'wordcloud_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  对比图已保存: {os.path.join(FIGURES_DIR, 'wordcloud_comparison.png')}")

    # ============================================================
    # 4. 显示词频统计
    # ============================================================
    print("\n--- 正面评价高频词 (前30) ---")
    for i, (word, freq) in enumerate(list(pos_freq.items())[:30]):
        print(f"  {i+1}. {word}: {freq}")

    print("\n--- 负面评价高频词 (前30) ---")
    for i, (word, freq) in enumerate(list(neg_freq.items())[:30]):
        print(f"  {i+1}. {word}: {freq}")

    print("\n  词云重新生成完成!")


if __name__ == '__main__':
    main()
