# -*- coding: utf-8 -*-
"""
步骤1：数据预处理
- 加载微博和知乎原始数据
- 数据清洗（去URL、@提及、表情等）
- jieba分词 + 去停用词
- 保存预处理后的数据到缓存
"""
import os
import sys
import pandas as pd
import pickle

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    WEIBO_CSV, ZHIHU_SQL_01, ZHIHU_SQL_02,
    CACHE_DIR, RANDOM_SEED, set_seed
)
from utils.data_loader import load_weibo_data, load_zhihu_data
from utils.text_utils import (
    get_stopwords, clean_weibo_text, clean_zhihu_text, tokenize_corpus
)


def preprocess_weibo(stopwords: set) -> pd.DataFrame:
    """
    预处理微博数据
    1. 加载原始数据
    2. 清洗文本
    3. 分词
    4. 过滤空文本
    """
    print("\n" + "=" * 60)
    print("【微博数据预处理】")
    print("=" * 60)

    # 加载
    df = load_weibo_data(WEIBO_CSV)

    # 清洗
    print("  正在清洗文本...")
    df['clean_text'] = df['review'].apply(clean_weibo_text)

    # 删除清洗后为空的行
    before = len(df)
    df = df[df['clean_text'].str.len() > 0].reset_index(drop=True)
    after = len(df)
    print(f"  清洗后删除 {before - after} 条空文本, 剩余 {after} 条")

    # 分词
    print("  正在jieba分词...")
    df['tokens'] = tokenize_corpus(df['clean_text'].tolist(), stopwords)

    # 再次过滤空分词
    df = df[df['tokens'].apply(len) > 0].reset_index(drop=True)
    print(f"  分词后剩余 {len(df)} 条有效数据")

    # 样本展示
    print("\n  --- 样本展示 ---")
    for i in range(min(3, len(df))):
        row = df.iloc[i]
        label_str = "正面" if row['label'] == 1 else "负面"
        try:
            print(f"  [{label_str}] 原文: {row['review'][:50]}...")
            print(f"         分词: {row['tokens'][:10]}...")
        except UnicodeEncodeError:
            print(f"  [{label_str}] (原文含特殊字符，跳过展示)")

    return df


def preprocess_zhihu(stopwords: set) -> pd.DataFrame:
    """
    预处理知乎数据
    1. 加载SQL数据
    2. 清洗文本
    3. 分词
    4. 过滤过短文本
    """
    print("\n" + "=" * 60)
    print("【知乎数据预处理】")
    print("=" * 60)

    # 加载
    df = load_zhihu_data([ZHIHU_SQL_01, ZHIHU_SQL_02])

    # 清洗
    print("  正在清洗文本...")
    df['clean_text'] = df['content'].apply(clean_zhihu_text)

    # 过滤过短文本
    before = len(df)
    df = df[df['clean_text'].str.len() >= 10].reset_index(drop=True)
    after = len(df)
    print(f"  过滤过短文本: {before} -> {after} 条")

    # 分词
    print("  正在jieba分词...")
    df['tokens'] = tokenize_corpus(df['clean_text'].tolist(), stopwords)

    # 过滤空分词
    df = df[df['tokens'].apply(len) > 0].reset_index(drop=True)
    print(f"  分词后剩余 {len(df)} 条有效数据")

    # 性别分布
    print(f"\n  性别分布:")
    for g, cnt in df['gender'].value_counts().items():
        label = {'0': '男', '1': '女', '-1': '匿名'}.get(g, g)
        print(f"    {label}: {cnt}")

    # 样本展示
    print("\n  --- 样本展示 ---")
    for i in range(min(3, len(df))):
        row = df.iloc[i]
        try:
            print(f"  [性别:{row['gender']}] 内容: {str(row['content'])[:60]}...")
            print(f"         分词: {row['tokens'][:10]}...")
        except UnicodeEncodeError:
            print(f"  [性别:{row['gender']}] (内容含特殊字符，跳过展示)")

    return df


def main():
    """主函数：执行完整的数据预处理流程"""
    set_seed(RANDOM_SEED)
    os.makedirs(CACHE_DIR, exist_ok=True)

    print("=" * 60)
    print("  步骤1: 数据预处理")
    print("=" * 60)

    # 加载停用词
    print("\n加载停用词表...")
    stopwords = get_stopwords()
    print(f"  停用词数量: {len(stopwords)}")

    # 预处理微博数据
    weibo_df = preprocess_weibo(stopwords)
    weibo_cache_path = os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl')
    weibo_df.to_pickle(weibo_cache_path)
    print(f"\n  缓存已保存: {weibo_cache_path}")

    # 预处理知乎数据
    zhihu_df = preprocess_zhihu(stopwords)
    zhihu_cache_path = os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl')
    zhihu_df.to_pickle(zhihu_cache_path)
    print(f"  缓存已保存: {zhihu_cache_path}")

    print("\n" + "=" * 60)
    print("  数据预处理完成!")
    print(f"  微博数据: {len(weibo_df)} 条")
    print(f"  知乎数据: {len(zhihu_df)} 条")
    print("=" * 60)


if __name__ == '__main__':
    main()
