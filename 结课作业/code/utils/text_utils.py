# -*- coding: utf-8 -*-
"""
文本处理工具模块：文本清洗、jieba分词、停用词管理
"""
import re
import os
import jieba


# ============================================================
# 内置中文停用词表（300+常见词）
# ============================================================
_BUILTIN_STOPWORDS = set("""
的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有
看 好 自己 这 他 她 它 们 那 被 从 把 让 用 为 对 与 而 但 可以 这个 那个
什么 怎么 如何 为什么 哪里 哪个 这里 那里 现在 以前 以后 已经 正在 还
又 再 才 刚 只 因为 所以 如果 虽然 但是 然后 不过 而且 或者 以及
以及 关于 对于 通过 根据 按照 除了 至于 直到 直至 目前 当前
之 其 此 于中 之间 之内 之后 之前 以来 以内 以外 上 下 前 后
里 里头 里面 外 外面 上面 下面 前面 后面 旁边 中间 左边 右边
吗 呢 吧 啊 呀 哦 嗯 哈 嘿 哎 唉 哇 哟 呐 嘛 啦 哈哈 呵呵 嘻嘻
嘻嘻 呜呜 哼 呃 噗 哈 嘻 唔
个 些 种 样 次 每 各 某 该 凡 所有 全部 一切 任何 有些
谁 哪 怎 几 多 少 大 小 高 低 长 短 好 坏 新 旧 老 少
能 会 想 要 应 得 可 必 需 必须 能够 可以 应该 需要 愿意
a an the i is am are was were be been being
do does did doing have has had having
will would shall should may might can could
he she it they we you me him her us them my your his its our their
this that these those
in on at to for of with by from up about into over after
not no nor so if then than more most also very
and or but as how what when where why which who whom
the at is in and of a an to for on with this that by from
as it its he she they we you me my your his our their
just also only even still already yet ever never
""".split())

# ============================================================
# 微博词云无意义词（高频但无实际含义）
# ============================================================
_WEIBO_STOPWORDS = set("""
回复 转发 回来 回家 开始 继续 发现 觉得 真的 知道 感觉
我们 你们 大家 各位 老师 朋友 小编
这么 还是 就是 这样 不是 那么 只是 可是 真是
今天 昨天 明天 时候 时间 小时 最后 终于 一直
看到 看看 祝贺 亲爱 欢迎 美好 完美 幸福
赶紧 马上 每天 每次 周末
中国 北京 上海 微博 世界 公司 地方 工作
结果 各种 估计 两个 我家 地点 准备
喜欢 希望 祝 真是 不能 开心 快乐
哈哈哈 小哈哈 童鞋 有点 只有 这种 是不是
为了 其实 人家 这些 还是 以为 一下
""".split())

# 标点符号
PUNCTUATION = set('，。！？、；：""''【】（）——…～·《》〈〉「」『』〖〗〔〕【】{}[]()')
# 单字符
SINGLE_CHARS = set('吗呢吧啊呀哦嗯哈嘿哎唉哇哟呐嘛啦哈呵嘻呜哼呃噗唔')


def get_stopwords(stopwords_path: str = None, add_weibo_stopwords: bool = False) -> set:
    """
    加载停用词表
    - 如果提供文件路径，从文件加载（一行一个词）
    - 否则使用内置停用词表
    - add_weibo_stopwords: 是否添加微博专用停用词
    返回: 停用词集合
    """
    stopwords = set(_BUILTIN_STOPWORDS)

    # 添加微博专用停用词
    if add_weibo_stopwords:
        stopwords.update(_WEIBO_STOPWORDS)

    if stopwords_path and os.path.exists(stopwords_path):
        with open(stopwords_path, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    stopwords.add(word)

    # 添加标点符号
    stopwords.update(PUNCTUATION)
    stopwords.update(SINGLE_CHARS)

    return stopwords


def clean_weibo_text(text: str) -> str:
    """
    清洗微博文本
    步骤：
    1. 去除BOM字符
    2. 去除URL
    3. 去除@提及
    4. 去除表情标签 [爱你]
    5. 去除转发标记 //@xxx
    6. 只保留中文字符和空格
    7. 去除多余空格
    """
    if not isinstance(text, str):
        return ''

    # 去除BOM
    text = text.replace('﻿', '')

    # 去除URL
    text = re.sub(r'https?://\S+', '', text)

    # 去除@提及
    text = re.sub(r'@\S+', '', text)

    # 去除表情标签 [xxx]
    text = re.sub(r'\[.+?\]', '', text)

    # 去除转发标记
    text = re.sub(r'//@\S+:?', '', text)

    # 只保留中文字符和空格
    text = re.sub(r'[^一-鿿\s]', '', text)

    # 去除多余空格
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def clean_zhihu_text(text: str) -> str:
    """
    清洗知乎文本
    步骤：
    1. 去除URL
    2. 去除特殊字符，保留中文和基本标点
    3. 去除多余空格和换行
    """
    if not isinstance(text, str):
        return ''

    # 去除URL
    text = re.sub(r'https?://\S+', '', text)

    # 去除HTML标签
    text = re.sub(r'<[^>]+>', '', text)

    # 保留中文、中文标点、空格
    text = re.sub(r'[^一-鿿　-〿＀-￯\s]', '', text)

    # 去除多余空格和换行
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def tokenize_text(text: str, stopwords: set, min_len: int = 2) -> list:
    """
    对单条文本进行jieba分词和过滤
    参数:
        text: 待分词文本
        stopwords: 停用词集合
        min_len: 最小词长（过滤单字词）
    返回: 分词列表
    """
    if not text:
        return []

    words = jieba.cut(text)
    tokens = []
    for word in words:
        word = word.strip()
        # 过滤条件：长度>=min_len、不在停用词中、非纯数字、非纯英文单字母
        if (len(word) >= min_len
                and word not in stopwords
                and not word.isdigit()
                and not (len(word) == 1 and word.isascii())):
            tokens.append(word)

    return tokens


def _tokenize_single(args):
    """单条文本分词（用于并行处理）"""
    text, stopwords, min_len = args
    return tokenize_text(text, stopwords, min_len=min_len)


def tokenize_corpus(texts: list, stopwords: set, min_len: int = 2) -> list:
    """
    对文本列表进行批量分词（并行加速）
    返回: 分词结果列表（每个元素是一个token列表）
    """
    from joblib import Parallel, delayed

    # 小数据集直接串行
    if len(texts) < 1000:
        return [tokenize_text(t, stopwords, min_len=min_len) for t in texts]

    # 并行分词
    args_list = [(t, stopwords, min_len) for t in texts]
    results = Parallel(n_jobs=-1, verbose=0)(
        delayed(_tokenize_single)(args) for args in args_list
    )
    return results
