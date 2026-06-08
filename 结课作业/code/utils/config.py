# -*- coding: utf-8 -*-
"""
配置模块：定义项目路径、常量、中文字体配置
"""
import os
import random
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# ============================================================
# 项目根目录
# ============================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# ============================================================
# 数据路径
# ============================================================
WEIBO_CSV = os.path.join(PROJECT_ROOT, 'Datasets', 'data-微博情感数据', 'weibo_senti_100k.csv')
ZHIHU_SQL_01 = os.path.join(PROJECT_ROOT, 'Datasets', '知乎数据集', 'zhihu01.sql')
ZHIHU_SQL_02 = os.path.join(PROJECT_ROOT, 'Datasets', '知乎数据集', 'zhihu02.sql')

# ============================================================
# 输出路径
# ============================================================
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')
CACHE_DIR = os.path.join(OUTPUT_DIR, 'cache')
STOPWORDS_DIR = os.path.join(OUTPUT_DIR, 'stopwords')

# ============================================================
# 中文字体配置 (Windows)
# ============================================================
CHINESE_FONT_PATH = r'C:\Windows\Fonts\simhei.ttf'   # SimHei - matplotlib图表标题
WC_FONT_PATH = r'C:\Windows\Fonts\msyh.ttc'          # Microsoft YaHei - 词云

# ============================================================
# 随机种子
# ============================================================
RANDOM_SEED = 42


def set_seed(seed=RANDOM_SEED):
    """设置全局随机种子以保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)


def setup_matplotlib():
    """配置matplotlib中文字体"""
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False


def ensure_dirs():
    """创建所有输出目录"""
    for d in [OUTPUT_DIR, FIGURES_DIR, MODELS_DIR, CACHE_DIR, STOPWORDS_DIR]:
        os.makedirs(d, exist_ok=True)
