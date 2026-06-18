# -*- coding: utf-8 -*-
"""
文本分析与挖掘课程设计 - 主入口
编排整个分析流程

用法:
    python main.py              # 运行完整流程
    python main.py --steps 1,2  # 只运行指定步骤
    python main.py --skip 6,7   # 跳过指定步骤
"""
import argparse
import logging
import time
import sys
import os

# 确保code目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code'))

from utils.config import ensure_dirs, set_seed, RANDOM_SEED, CACHE_DIR, MODELS_DIR, FIGURES_DIR

# ============================================================
# 步骤定义
# ============================================================
STEPS = {
    1: ('数据预处理', '01_data_preprocessing'),
    2: ('词云生成', '02_wordcloud'),
    3: ('文本向量化', '03_text_vectorization'),
    4: ('LDA主题模型', '04_topic_modeling'),
    5: ('情感分析', '05_sentiment_analysis'),
    6: ('聚类分析', '06_clustering'),
    7: ('模型优化', '07_model_optimization'),
    8: ('结果可视化', '08_visualization'),
}

# 每个步骤的输出缓存文件（用于判断是否跳过）
STEP_CACHE_FILES = {
    1: [os.path.join(CACHE_DIR, 'weibo_preprocessed.pkl'),
        os.path.join(CACHE_DIR, 'zhihu_preprocessed.pkl')],
    2: [os.path.join(FIGURES_DIR, 'wordcloud_weibo_pos.png'),
        os.path.join(FIGURES_DIR, 'wordcloud_weibo_neg.png')],
    3: [os.path.join(CACHE_DIR, 'weibo_tfidf_sklearn.pkl'),
        os.path.join(CACHE_DIR, 'zhihu_tfidf_sklearn.pkl')],
    4: [os.path.join(MODELS_DIR, 'lda_weibo_pos.joblib'),
        os.path.join(MODELS_DIR, 'lda_zhihu.joblib')],
    5: [os.path.join(MODELS_DIR, 'nb_model.joblib'),
        os.path.join(MODELS_DIR, 'svm_model.joblib')],
    6: [os.path.join(MODELS_DIR, 'kmeans_model.joblib')],
    7: [os.path.join(MODELS_DIR, 'nb_model_optimized.joblib')],
    8: [os.path.join(FIGURES_DIR, 'final_summary.png')],
}


def run_pipeline(steps: list = None, skip: list = None):
    """
    运行分析流水线
    参数:
        steps: 要运行的步骤列表 (None表示全部)
        skip: 要跳过的步骤列表
    """
    if steps is None:
        steps = sorted(STEPS.keys())
    if skip is None:
        skip = []

    steps = [s for s in steps if s not in skip]

    print("\n" + "=" * 70)
    print("  文本分析与挖掘课程设计 - 分析流水线")
    print("=" * 70)
    print(f"  待执行步骤: {steps}")
    print("=" * 70)

    total_start = time.time()
    results = {}

    for step_num in steps:
        if step_num not in STEPS:
            print(f"\n  [警告] 步骤 {step_num} 不存在，跳过")
            continue

        step_name, module_name = STEPS[step_num]

        # 检查缓存：如果输出文件已存在则跳过
        cache_files = STEP_CACHE_FILES.get(step_num, [])
        if cache_files and all(os.path.exists(f) for f in cache_files):
            print(f"\n  [跳过] [{step_num}/8] {step_name} - 缓存已存在")
            results[step_num] = {'status': '跳过(缓存)', 'time': 0}
            continue

        print(f"\n{'=' * 70}")
        print(f"  [{step_num}/8] {step_name}")
        print(f"{'=' * 70}")

        try:
            # 动态导入模块
            module = __import__(module_name)
            step_start = time.time()
            module.main()
            step_time = time.time() - step_start
            results[step_num] = {'status': '成功', 'time': step_time}
            print(f"\n  [完成] {step_name} - 耗时 {step_time:.1f}秒")

        except Exception as e:
            results[step_num] = {'status': f'失败: {e}', 'time': 0}
            print(f"\n  [错误] {step_name} 失败: {e}")
            import traceback
            traceback.print_exc()

    # ============================================================
    # 执行摘要
    # ============================================================
    total_time = time.time() - total_start
    print("\n" + "=" * 70)
    print("  执行摘要")
    print("=" * 70)
    print(f"  {'步骤':<20} {'状态':<20} {'耗时':<10}")
    print("  " + "-" * 50)
    for step_num, res in results.items():
        step_name = STEPS[step_num][0]
        status = res['status']
        t = res['time']
        print(f"  {step_name:<20} {status:<20} {t:.1f}秒")
    print("  " + "-" * 50)
    print(f"  总耗时: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='文本分析与挖掘课程设计')
    parser.add_argument('--steps', type=str, default=None,
                        help='要运行的步骤编号，逗号分隔 (如: 1,2,3)')
    parser.add_argument('--skip', type=str, default=None,
                        help='要跳过的步骤编号，逗号分隔 (如: 6,7)')
    args = parser.parse_args()

    ensure_dirs()
    set_seed(RANDOM_SEED)

    steps = None
    skip = []

    if args.steps:
        steps = [int(s.strip()) for s in args.steps.split(',')]
    if args.skip:
        skip = [int(s.strip()) for s in args.skip.split(',')]

    run_pipeline(steps=steps, skip=skip)


if __name__ == '__main__':
    main()
