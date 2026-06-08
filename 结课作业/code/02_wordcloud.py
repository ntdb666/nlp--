# -*- coding: utf-8 -*-
"""
步骤2：词云生成
- 生成微博正负面词云
- 生成知乎按性别词云
- 生成对比图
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
    CACHE_DIR, FIGURES_DIR, WC_FONT_PATH, setup_matplotlib
)
from utils.text_utils import get_stopwords


setup_matplotlib()


def freq_from_tokens(token_lists: list) -> dict:
    """将分词结果列表转换为词频字典"""
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    return dict(counter.most_common(500))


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
        max_words=200,
        background_color='white',
        colormap=colormap,
        max_font_size=120,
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


def generate_comparison(wordclouds: list, titles: list, output_path: str,
                        rows: int = 2, cols: int = 3):
    """生成多张词云的对比子图"""
    fig, axes = plt.subplots(rows, cols, figsize=(20, 12))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i, (wc_data, title) in enumerate(zip(wordclouds, titles)):
        if i >= len(axes):
            break
        if not wc_data:
            axes[i].text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=16)
            axes[i].set_title(title, fontsize=14)
            axes[i].axis('off')
            continue

        wc = WordCloud(
            font_path=WC_FONT_PATH,
            width=800, height=400,
            max_words=150,
            background_color='white',
            max_font_size=80,
            random_state=42
        )
        wc.generate_from_frequencies(wc_data)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(title, fontsize=14, fontweight='bold')
        axes[i].axis('off')

    # 隐藏多余子图
    for i in range(len(wordclouds), len(axes)):
        axes[i].axis('off')

    fig.suptitle('词云对比分析', fontsize=20, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  对比图已保存: {output_path}")


def main():
    """生成所有词云"""
    print("\n" + "=" * 60)
    print("  步骤2: 词云生成")
    print("=" * 60)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ============================================================
    # 微博词云
    # ============================================================
    print("\n--- 微博词云 ---")
    weibo_cache = os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl')
    weibo_df = pickle.load(open(weibo_cache, 'rb'))

    # 全部
    all_freq = freq_from_tokens(weibo_df['tokens'].tolist())
    generate_single_wordcloud(
        all_freq, '微博全部评论词云',
        os.path.join(FIGURES_DIR, 'weibo_all_wordcloud.png'),
        colormap='Blues'
    )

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

    # ============================================================
    # 知乎词云
    # ============================================================
    print("\n--- 知乎词云 ---")
    zhihu_cache = os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl')
    zhihu_df = pickle.load(open(zhihu_cache, 'rb'))

    # 全部
    zh_all_freq = freq_from_tokens(zhihu_df['tokens'].tolist())
    generate_single_wordcloud(
        zh_all_freq, '知乎全部回答词云',
        os.path.join(FIGURES_DIR, 'zhihu_all_wordcloud.png'),
        colormap='Purples'
    )

    # 男性
    male_tokens = zhihu_df[zhihu_df['gender'] == '0']['tokens'].tolist()
    male_freq = freq_from_tokens(male_tokens)
    generate_single_wordcloud(
        male_freq, '知乎男性回答词云',
        os.path.join(FIGURES_DIR, 'zhihu_male_wordcloud.png'),
        colormap='Blues'
    )

    # 女性
    female_tokens = zhihu_df[zhihu_df['gender'] == '1']['tokens'].tolist()
    female_freq = freq_from_tokens(female_tokens)
    generate_single_wordcloud(
        female_freq, '知乎女性回答词云',
        os.path.join(FIGURES_DIR, 'zhihu_female_wordcloud.png'),
        colormap='Reds'
    )

    # ============================================================
    # 对比图
    # ============================================================
    print("\n--- 生成对比图 ---")
    wc_data = [all_freq, pos_freq, neg_freq, zh_all_freq, male_freq, female_freq]
    wc_titles = ['微博全部', '微博正面', '微博负面', '知乎全部', '知乎男性', '知乎女性']
    generate_comparison(
        wc_data, wc_titles,
        os.path.join(FIGURES_DIR, 'wordclouds_comparison.png')
    )

    print("\n  词云生成完成!")


if __name__ == '__main__':
    main()
