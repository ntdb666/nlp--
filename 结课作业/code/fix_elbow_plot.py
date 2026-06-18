# -*- coding: utf-8 -*-
"""
修复脚本：优化肘部法则图中"最优K"标注的位置
原问题：标注文字跑到图下方很远
"""
import os
import sys
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import CACHE_DIR, FIGURES_DIR, setup_matplotlib

setup_matplotlib()


def plot_elbow_silhouette_fixed(results: dict, output_path: str, optimal_k: int = None):
    """
    绘制肘部法则和轮廓系数图（修复版）
    - 标注文字放在图表上方，避免被数据遮挡
    - 使用transAxes坐标系定位，确保位置稳定
    """
    k_values = results['k_values']
    inertias = results['inertias']
    silhouettes = results['silhouettes']

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 肘部法则（左轴）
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

    # 标注最优K - 修复版
    if optimal_k:
        idx = k_values.index(optimal_k)

        # 竖线标记
        ax1.axvline(x=optimal_k, color='green', linestyle='--', alpha=0.7, linewidth=2)

        # 方法：使用annotate的xycoords='axes fraction'，将文字固定在图表上方
        # 这样不会因为数据范围变化而跑偏
        ax1.annotate(
            f'最优K={optimal_k}',
            xy=(optimal_k, inertias[idx]),           # 箭头指向数据点
            xycoords='data',                          # xy使用数据坐标
            xytext=(0.5, 0.95),                       # 文字位置：图表中间偏上
            textcoords='axes fraction',               # xytext使用图表相对坐标(0~1)
            arrowprops=dict(
                arrowstyle='->',
                color='green',
                connectionstyle='arc3,rad=0.2',       # 弧形箭头，更美观
                lw=2
            ),
            fontsize=13,
            color='green',
            fontweight='bold',
            ha='center',                              # 水平居中
            bbox=dict(                                # 添加背景框，更清晰
                boxstyle='round,pad=0.3',
                facecolor='lightyellow',
                edgecolor='green',
                alpha=0.9
            )
        )

    fig.suptitle('K-Means 肘部法则与轮廓系数', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  肘部/轮廓图已保存: {output_path}")


def main():
    """读取已有的聚类结果，重新绘制修复版图片"""
    cache_path = os.path.join(CACHE_DIR, 'clustering_results.pkl')

    if not os.path.exists(cache_path):
        print("错误：找不到聚类结果缓存文件，请先运行 06_clustering.py")
        return

    print("加载聚类结果...")
    data = pickle.load(open(cache_path, 'rb'))

    k_results = data['k_results']
    optimal_k = data['optimal_k']

    print(f"最优K值: {optimal_k}")
    print(f"K值列表: {k_results['k_values']}")
    print(f"惯性值: {k_results['inertias']}")

    output_path = os.path.join(FIGURES_DIR, 'elbow_silhouette_fixed.png')
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n绘制修复版肘部法则图...")
    plot_elbow_silhouette_fixed(k_results, output_path, optimal_k)

    print(f"\n完成！修复版图片已保存到: {output_path}")
    print("原图片位置: " + os.path.join(FIGURES_DIR, 'elbow_silhouette.png'))


if __name__ == '__main__':
    main()
