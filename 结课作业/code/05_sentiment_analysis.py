# -*- coding: utf-8 -*-
"""
步骤5：情感分析
- 多项式朴素贝叶斯 (MultinomialNB)
- 线性支持向量机 (LinearSVC)
- 5折交叉验证
- 混淆矩阵 + ROC曲线
"""
import os
import sys
import pickle
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    cross_val_score, cross_val_predict,
    train_test_split, StratifiedKFold
)
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, accuracy_score
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import (
    CACHE_DIR, MODELS_DIR, FIGURES_DIR, RANDOM_SEED,
    set_seed, setup_matplotlib
)

setup_matplotlib()


def plot_confusion_matrix_heatmap(y_true, y_pred, model_name: str, output_path: str):
    """绘制混淆矩阵热力图"""
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 数量
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['负面', '正面'], yticklabels=['负面', '正面'],
                ax=axes[0])
    axes[0].set_xlabel('预测标签', fontsize=12)
    axes[0].set_ylabel('真实标签', fontsize=12)
    axes[0].set_title(f'{model_name} - 混淆矩阵(数量)', fontsize=13)

    # 百分比
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=['负面', '正面'], yticklabels=['负面', '正面'],
                ax=axes[1])
    axes[1].set_xlabel('预测标签', fontsize=12)
    axes[1].set_ylabel('真实标签', fontsize=12)
    axes[1].set_title(f'{model_name} - 混淆矩阵(百分比)', fontsize=13)

    fig.suptitle(f'{model_name} 混淆矩阵', fontsize=15, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  混淆矩阵已保存: {output_path}")


def plot_roc_curve(y_true, y_scores, model_name: str, output_path: str):
    """绘制ROC曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC曲线 (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
            label='随机分类器')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('假阳性率 (FPR)', fontsize=12)
    ax.set_ylabel('真阳性率 (TPR)', fontsize=12)
    ax.set_title(f'{model_name} ROC曲线', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ROC曲线已保存: {output_path}")
    return roc_auc


def train_and_evaluate(X_train, y_train, X_test, y_test,
                       model, model_name: str) -> dict:
    """训练模型并评估"""
    print(f"\n  --- {model_name} ---")

    # 训练
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)

    # 获取概率/得分（用于ROC）
    if hasattr(model, 'predict_proba'):
        y_scores = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_scores = model.decision_function(X_test)
    else:
        y_scores = y_pred.astype(float)

    # 指标
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['负面', '正面'])

    print(f"  准确率: {acc:.4f}")
    print(f"  分类报告:\n{report}")

    return {
        'model': model,
        'y_pred': y_pred,
        'y_scores': y_scores,
        'accuracy': acc,
        'report': report
    }


def cross_validate_models(X, y, models: dict, cv: int = 5):
    """交叉验证"""
    print(f"\n  --- {cv}折交叉验证 ---")
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED)

    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
        print(f"  {name}: 平均准确率={scores.mean():.4f} (+/- {scores.std():.4f})")
        print(f"    各折得分: {[f'{s:.4f}' for s in scores]}")
        results[name] = {
            'mean': scores.mean(),
            'std': scores.std(),
            'scores': scores
        }
    return results


def main():
    """执行情感分析"""
    set_seed(RANDOM_SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  步骤5: 情感分析")
    print("=" * 60)

    # ============================================================
    # 加载数据
    # ============================================================
    weibo_tfidf = pickle.load(open(os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'), 'rb'))
    X = weibo_tfidf['matrix']
    y = weibo_tfidf['labels']

    print(f"\n  数据维度: {X.shape}")
    print(f"  标签分布: 负面={sum(y == 0)}, 正面={sum(y == 1)}")

    # ============================================================
    # 划分训练集/测试集
    # ============================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  训练集: {X_train.shape[0]} 条, 测试集: {X_test.shape[0]} 条")

    # ============================================================
    # 交叉验证
    # ============================================================
    models_cv = {
        'MultinomialNB': MultinomialNB(alpha=1.0),
        'LinearSVC': LinearSVC(max_iter=2000, random_state=RANDOM_SEED)
    }
    cv_results = cross_validate_models(X, y, models_cv)

    # ============================================================
    # 训练和评估
    # ============================================================
    # MultinomialNB
    nb_model = MultinomialNB(alpha=1.0)
    nb_results = train_and_evaluate(X_train, y_train, X_test, y_test,
                                    nb_model, '多项式朴素贝叶斯 (MultinomialNB)')

    plot_confusion_matrix_heatmap(
        y_test, nb_results['y_pred'], '朴素贝叶斯',
        os.path.join(FIGURES_DIR, 'confusion_matrix_nb.png')
    )
    nb_auc = plot_roc_curve(
        y_test, nb_results['y_scores'], '朴素贝叶斯',
        os.path.join(FIGURES_DIR, 'roc_curve_nb.png')
    )

    # LinearSVC (用CalibratedClassifierCV包装以获取概率)
    svc_model = CalibratedClassifierCV(
        LinearSVC(max_iter=2000, random_state=RANDOM_SEED),
        cv=3
    )
    svc_results = train_and_evaluate(X_train, y_train, X_test, y_test,
                                     svc_model, '线性支持向量机 (LinearSVC)')

    plot_confusion_matrix_heatmap(
        y_test, svc_results['y_pred'], 'SVM',
        os.path.join(FIGURES_DIR, 'confusion_matrix_svm.png')
    )
    svm_auc = plot_roc_curve(
        y_test, svc_results['y_scores'], 'SVM',
        os.path.join(FIGURES_DIR, 'roc_curve_svm.png')
    )

    # ============================================================
    # 保存模型和结果
    # ============================================================
    joblib.dump(nb_results['model'], os.path.join(MODELS_DIR, 'nb_model.joblib'))
    joblib.dump(svc_results['model'], os.path.join(MODELS_DIR, 'svm_model.joblib'))

    # 保存结果摘要
    results_summary = {
        'cv_results': cv_results,
        'nb_accuracy': nb_results['accuracy'],
        'nb_auc': nb_auc,
        'svm_accuracy': svc_results['accuracy'],
        'svm_auc': svm_auc,
        'nb_report': nb_results['report'],
        'svm_report': svc_results['report'],
        'y_test': y_test,
        'nb_y_pred': nb_results['y_pred'],
        'svm_y_pred': svc_results['y_pred'],
        'nb_y_scores': nb_results['y_scores'],
        'svm_y_scores': svc_results['y_scores']
    }
    pickle.dump(results_summary, open(os.path.join(CACHE_DIR, 'sentiment_results.pkl'), 'wb'))

    # ============================================================
    # 结果对比
    # ============================================================
    print("\n" + "=" * 60)
    print("  情感分析结果对比")
    print("=" * 60)
    print(f"  {'模型':<25} {'交叉验证准确率':<20} {'测试集准确率':<15} {'AUC':<10}")
    print("  " + "-" * 70)
    for name, cv_res in cv_results.items():
        if 'NB' in name:
            print(f"  {name:<25} {cv_res['mean']:.4f}(+/-{cv_res['std']:.4f})   "
                  f"{nb_results['accuracy']:<15.4f} {nb_auc:<10.4f}")
        else:
            print(f"  {name:<25} {cv_res['mean']:.4f}(+/-{cv_res['std']:.4f})   "
                  f"{svc_results['accuracy']:<15.4f} {svm_auc:<10.4f}")

    print("\n  情感分析完成!")


if __name__ == '__main__':
    main()
