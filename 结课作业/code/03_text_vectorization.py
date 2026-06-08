# -*- coding: utf-8 -*-
"""
步骤3：文本向量化（TF-IDF）
- sklearn TF-IDF（用于分类模型）
- gensim TF-IDF（用于LDA主题模型）
- 分正负面分别构建
"""
import os
import sys
import pickle
import jieba
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import CACHE_DIR, MODELS_DIR, RANDOM_SEED, set_seed
from utils.text_utils import get_stopwords


def jieba_tokenizer(text):
    """自定义jieba分词器，用于sklearn TfidfVectorizer"""
    stopwords = get_stopwords()
    words = jieba.cut(text)
    return [w.strip() for w in words
            if len(w.strip()) >= 2
            and w.strip() not in stopwords
            and not w.strip().isdigit()]


def build_tfidf_sklearn(texts: list, max_features: int = 5000,
                        ngram_range: tuple = (1, 2),
                        min_df: int = 5, max_df: float = 0.95):
    """
    使用sklearn构建TF-IDF矩阵
    返回: (tfidf_matrix, feature_names, vectorizer)
    """
    vectorizer = TfidfVectorizer(
        tokenizer=jieba_tokenizer,
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        token_pattern=None,  # 使用自定义tokenizer
        dtype=np.float32
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out().tolist()

    return tfidf_matrix, feature_names, vectorizer


def build_tfidf_gensim(token_lists: list, no_below: int = 5,
                       no_above: float = 0.95, keep_n: int = 5000):
    """
    使用gensim构建TF-IDF（用于LDA）
    返回: (corpus, dictionary, tfidf_model)
    """
    from gensim.corpora import Dictionary
    from gensim.models import TfidfModel

    # 创建词典
    dictionary = Dictionary(token_lists)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above, keep_n=keep_n)

    # 创建语料库 (bag-of-words)
    corpus = [dictionary.doc2bow(tokens) for tokens in token_lists]

    # 创建TF-IDF模型
    tfidf_model = TfidfModel(corpus)

    return corpus, dictionary, tfidf_model


def main():
    """执行文本向量化"""
    set_seed(RANDOM_SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤3: 文本向量化 (TF-IDF)")
    print("=" * 60)

    # ============================================================
    # 加载预处理数据
    # ============================================================
    weibo_df = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl'), 'rb'))
    zhihu_df = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl'), 'rb'))

    # ============================================================
    # 微博 TF-IDF (sklearn)
    # ============================================================
    print("\n--- 微博 TF-IDF (sklearn) ---")
    weibo_texts = weibo_df['clean_text'].tolist()
    print(f"  文本数量: {len(weibo_texts)}")

    weibo_tfidf_matrix, weibo_features, weibo_vectorizer = build_tfidf_sklearn(
        weibo_texts, max_features=5000, ngram_range=(1, 2)
    )
    print(f"  TF-IDF矩阵维度: {weibo_tfidf_matrix.shape}")
    print(f"  词汇表大小: {len(weibo_features)}")

    # 保存sklearn向量化器和矩阵
    joblib.dump(weibo_vectorizer, os.path.join(MODELS_DIR, 'tfidf_vectorizer_weibo.joblib'))
    pickle.dump({
        'matrix': weibo_tfidf_matrix,
        'features': weibo_features,
        'labels': weibo_df['label'].values
    }, open(os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'), 'wb'))

    # 正面/负面分别保存
    pos_mask = (weibo_df['label'] == 1).values  # 转为numpy数组
    neg_mask = (weibo_df['label'] == 0).values
    pickle.dump({
        'matrix': weibo_tfidf_matrix[pos_mask],
        'features': weibo_features
    }, open(os.path.join(CACHE_DIR, 'weibo_pos_tfidf_sklearn.pkl'), 'wb'))
    pickle.dump({
        'matrix': weibo_tfidf_matrix[neg_mask],
        'features': weibo_features
    }, open(os.path.join(CACHE_DIR, 'weibo_neg_tfidf_sklearn.pkl'), 'wb'))
    print(f"  正面样本TF-IDF: {weibo_tfidf_matrix[pos_mask].shape}")
    print(f"  负面样本TF-IDF: {weibo_tfidf_matrix[neg_mask].shape}")

    # ============================================================
    # 微博 TF-IDF (gensim) - 用于LDA
    # ============================================================
    print("\n--- 微博 TF-IDF (gensim) ---")
    weibo_tokens = weibo_df['tokens'].tolist()

    # 全部
    weibo_gensim_corpus, weibo_dictionary, weibo_gensim_tfidf = build_tfidf_gensim(
        weibo_tokens, no_below=5, no_above=0.95, keep_n=5000
    )
    pickle.dump({
        'corpus': weibo_gensim_corpus,
        'dictionary': weibo_dictionary,
        'tfidf_model': weibo_gensim_tfidf
    }, open(os.path.join(CACHE_DIR, 'weibo_tfidf_gensim.pkl'), 'wb'))
    print(f"  词典大小: {len(weibo_dictionary)}")
    print(f"  语料库大小: {len(weibo_gensim_corpus)}")

    # 正面
    pos_tokens = weibo_df[weibo_df['label'] == 1]['tokens'].tolist()
    pos_corpus, pos_dict, pos_tfidf = build_tfidf_gensim(pos_tokens)
    pickle.dump({
        'corpus': pos_corpus, 'dictionary': pos_dict, 'tfidf_model': pos_tfidf
    }, open(os.path.join(CACHE_DIR, 'weibo_pos_tfidf_gensim.pkl'), 'wb'))
    print(f"  正面词典大小: {len(pos_dict)}")

    # 负面
    neg_tokens = weibo_df[weibo_df['label'] == 0]['tokens'].tolist()
    neg_corpus, neg_dict, neg_tfidf = build_tfidf_gensim(neg_tokens)
    pickle.dump({
        'corpus': neg_corpus, 'dictionary': neg_dict, 'tfidf_model': neg_tfidf
    }, open(os.path.join(CACHE_DIR, 'weibo_neg_tfidf_gensim.pkl'), 'wb'))
    print(f"  负面词典大小: {len(neg_dict)}")

    # ============================================================
    # 知乎 TF-IDF (sklearn)
    # ============================================================
    print("\n--- 知乎 TF-IDF (sklearn) ---")
    zhihu_texts = zhihu_df['clean_text'].tolist()
    print(f"  文本数量: {len(zhihu_texts)}")

    zhihu_tfidf_matrix, zhihu_features, zhihu_vectorizer = build_tfidf_sklearn(
        zhihu_texts, max_features=3000, ngram_range=(1, 2)
    )
    print(f"  TF-IDF矩阵维度: {zhihu_tfidf_matrix.shape}")

    joblib.dump(zhihu_vectorizer, os.path.join(MODELS_DIR, 'tfidf_vectorizer_zhihu.joblib'))
    pickle.dump({
        'matrix': zhihu_tfidf_matrix,
        'features': zhihu_features
    }, open(os.path.join(CACHE_DIR, 'zhihu_tfidf_sklearn.pkl'), 'wb'))

    # ============================================================
    # 知乎 TF-IDF (gensim) - 用于LDA
    # ============================================================
    print("\n--- 知乎 TF-IDF (gensim) ---")
    zhihu_tokens = zhihu_df['tokens'].tolist()
    zh_gensim_corpus, zh_dictionary, zh_gensim_tfidf = build_tfidf_gensim(
        zhihu_tokens, no_below=3, no_above=0.9, keep_n=3000
    )
    pickle.dump({
        'corpus': zh_gensim_corpus, 'dictionary': zh_dictionary, 'tfidf_model': zh_gensim_tfidf
    }, open(os.path.join(CACHE_DIR, 'zhihu_tfidf_gensim.pkl'), 'wb'))
    print(f"  词典大小: {len(zh_dictionary)}")

    print("\n  文本向量化完成!")


if __name__ == '__main__':
    main()
