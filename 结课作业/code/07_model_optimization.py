# -*- coding: utf-8 -*-
"""
步骤7：模型优化
- TF-IDF参数优化
- 朴素贝叶斯alpha优化
- SVM C参数优化
- LDA主题数优化
- K-Means K值优化
"""
import os
import sys
import pickle
import numpy as np
import joblib
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import CACHE_DIR, MODELS_DIR, FIGURES_DIR, RANDOM_SEED, set_seed


def optimize_tfidf(X, y):
    """优化TF-IDF参数（通过组合pipeline）"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    import jieba
    from utils.text_utils import get_stopwords

    print("\n--- TF-IDF参数优化 ---")

    # 加载原始文本
    weibo_df = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl'), 'rb'))
    texts = weibo_df['clean_text'].tolist()
    labels = weibo_df['label'].values

    stopwords = get_stopwords()

    def jieba_tok(text):
        words = jieba.cut(text)
        return [w.strip() for w in words
                if len(w.strip()) >= 2 and w.strip() not in stopwords
                and not w.strip().isdigit()]

    param_grid = {
        'max_features': [3000, 5000, 10000],
        'ngram_range': [(1, 1), (1, 2)],
        'min_df': [3, 5, 10],
    }

    best_score = 0
    best_params = {}
    total = len(param_grid['max_features']) * len(param_grid['ngram_range']) * len(param_grid['min_df'])
    count = 0

    for max_f in param_grid['max_features']:
        for ngram in param_grid['ngram_range']:
            for min_df in param_grid['min_df']:
                count += 1
                vec = TfidfVectorizer(
                    tokenizer=jieba_tok, max_features=max_f,
                    ngram_range=ngram, min_df=min_df, max_df=0.95,
                    token_pattern=None, dtype=np.float32
                )
                X_tfidf = vec.fit_transform(texts)

                # 快速评估：用NB + 3折CV
                nb = MultinomialNB(alpha=1.0)
                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
                scores = []
                for train_idx, test_idx in cv.split(X_tfidf, labels):
                    nb.fit(X_tfidf[train_idx], labels[train_idx])
                    pred = nb.predict(X_tfidf[test_idx])
                    scores.append(accuracy_score(labels[test_idx], pred))
                mean_score = np.mean(scores)

                if mean_score > best_score:
                    best_score = mean_score
                    best_params = {
                        'max_features': max_f,
                        'ngram_range': ngram,
                        'min_df': min_df
                    }
                    print(f"  [{count}/{total}] 新最优: {best_params} -> {mean_score:.4f}")

    print(f"\n  最优TF-IDF参数: {best_params}")
    print(f"  最优准确率: {best_score:.4f}")
    return best_params


def optimize_nb(X, y):
    """优化朴素贝叶斯alpha参数"""
    print("\n--- 朴素贝叶斯参数优化 ---")

    param_grid = {'alpha': [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]}

    grid_search = GridSearchCV(
        MultinomialNB(), param_grid,
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED),
        scoring='accuracy', n_jobs=-1
    )
    grid_search.fit(X, y)

    print(f"  最优alpha: {grid_search.best_params_['alpha']}")
    print(f"  最优准确率: {grid_search.best_score_:.4f}")

    return grid_search.best_params_


def optimize_svm(X, y):
    """优化SVM参数"""
    print("\n--- SVM参数优化 ---")

    param_dist = {
        'estimator__C': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
    }

    base_svc = LinearSVC(max_iter=2000, random_state=RANDOM_SEED)
    calibrated = CalibratedClassifierCV(base_svc, cv=3)

    grid_search = GridSearchCV(
        calibrated, param_dist,
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED),
        scoring='accuracy', n_jobs=-1
    )
    grid_search.fit(X, y)

    best_c = grid_search.best_params_['estimator__C']
    print(f"  最优C: {best_c}")
    print(f"  最优准确率: {grid_search.best_score_:.4f}")

    return {'C': best_c}


def optimize_kmeans(X_sparse):
    """优化K-Means参数"""
    print("\n--- K-Means参数优化 ---")

    best_score = -1
    best_k = 3
    results = {}

    for k in range(3, 12):
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = kmeans.fit_predict(X_sparse)
        sil = silhouette_score(X_sparse, labels, sample_size=5000,
                               random_state=RANDOM_SEED)
        results[k] = {
            'inertia': kmeans.inertia_,
            'silhouette': sil
        }
        if sil > best_score:
            best_score = sil
            best_k = k
        print(f"  K={k}: 轮廓系数={sil:.4f}")

    print(f"\n  最优K: {best_k} (轮廓系数: {best_score:.4f})")
    return best_k, results


def main():
    """执行模型优化"""
    set_seed(RANDOM_SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤7: 模型优化")
    print("=" * 60)

    # 加载数据
    weibo_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'), 'rb'))
    X = weibo_tfidf['matrix']
    y = weibo_tfidf['labels']

    zhihu_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'zhihu_tfidf_sklearn.pkl'), 'rb'))
    X_zh = zhihu_tfidf['matrix']

    # ============================================================
    # 优化结果汇总
    # ============================================================
    optimization_results = {}

    # NB优化
    nb_params = optimize_nb(X, y)
    optimization_results['nb'] = nb_params

    # 用最优NB重训
    nb_optimized = MultinomialNB(**nb_params)
    nb_optimized.fit(X, y)
    joblib.dump(nb_optimized, os.path.join(MODELS_DIR, 'nb_model_optimized.joblib'))

    # SVM优化
    svm_params = optimize_svm(X, y)
    optimization_results['svm'] = svm_params

    # 用最优SVM重训
    svc_optimized = CalibratedClassifierCV(
        LinearSVC(C=svm_params['C'], max_iter=2000, random_state=RANDOM_SEED),
        cv=3
    )
    svc_optimized.fit(X, y)
    joblib.dump(svc_optimized, os.path.join(MODELS_DIR, 'svm_model_optimized.joblib'))

    # K-Means优化
    best_k, kmeans_results = optimize_kmeans(X_zh)
    optimization_results['kmeans'] = {'optimal_k': best_k, 'results': kmeans_results}

    # 用最优K重训
    kmeans_optimized = KMeans(n_clusters=best_k, random_state=RANDOM_SEED, n_init=20)
    kmeans_optimized.fit(X_zh)
    joblib.dump(kmeans_optimized, os.path.join(MODELS_DIR, 'kmeans_model_optimized.joblib'))

    # ============================================================
    # 结果汇总
    # ============================================================
    print("\n" + "=" * 60)
    print("  模型优化结果汇总")
    print("=" * 60)
    print(f"  朴素贝叶斯最优alpha: {nb_params['alpha']}")
    print(f"  SVM最优C: {svm_params['C']}")
    print(f"  K-Means最优K: {best_k}")

    pickle.dump(optimization_results, open(os.path.join(CACHE_DIR, 'optimization_results.pkl'), 'wb'))

    print("\n  模型优化完成!")


if __name__ == '__main__':
    main()
