# -*- coding: utf-8 -*-
"""
数据加载模块：加载微博CSV和知乎SQL数据
"""
import re
import pandas as pd


def load_weibo_data(csv_path: str) -> pd.DataFrame:
    """
    加载微博情感数据CSV
    - 使用utf-8-sig编码处理BOM字符
    - 删除空值行
    """
    print(f"[DataLoader] 加载微博数据: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')

    # 验证列名
    expected_cols = ['label', 'review']
    if list(df.columns) != expected_cols:
        raise ValueError(f"微博数据列名不匹配: 期望 {expected_cols}, 实际 {list(df.columns)}")

    # 删除review为空的行
    before = len(df)
    df = df.dropna(subset=['review']).reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"  删除了 {before - after} 行空值数据")

    print(f"  加载完成: {len(df)} 条数据, 标签分布: {dict(df['label'].value_counts())}")
    return df


def load_zhihu_data(sql_paths: list) -> pd.DataFrame:
    """
    从SQL dump文件解析知乎数据（不依赖MySQL）

    解析策略：
    1. 逐行读取SQL文件
    2. 找到 INSERT INTO `answers` VALUES 开头的行
    3. 提取VALUES后面的内容
    4. 用 '),(' 分割每条记录
    5. 解析前7个字段（不含逗号），第8个字段(content)取到最后一个引号
    """
    print(f"[DataLoader] 加载知乎数据: {sql_paths}")
    records = []

    for sql_path in sql_paths:
        print(f"  解析文件: {sql_path}")
        with open(sql_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line.startswith('INSERT INTO `answers` VALUES'):
                    continue

                # 提取 VALUES 后面的部分
                values_start = line.find('VALUES') + len('VALUES')
                values_str = line[values_start:].strip().rstrip(';')

                # 用 '),(' 分割记录
                # 第一个记录以 ( 开头，最后一个以 ) 结尾
                parts = values_str.split('),(')

                for i, part in enumerate(parts):
                    # 去掉首尾的括号
                    if i == 0:
                        part = part.lstrip('(')
                    if i == len(parts) - 1:
                        part = part.rstrip(')')

                    record = _parse_record(part)
                    if record is not None:
                        records.append(record)

        print(f"  累计解析 {len(records)} 条记录")

    df = pd.DataFrame(records, columns=['id', 'token', 'gender', 'busines',
                                         'location', 'school', 'major', 'content'])
    print(f"  加载完成: {len(df)} 条数据, 性别分布: {dict(df['gender'].value_counts())}")
    return df


def _parse_record(record_str: str):
    """
    解析单条SQL记录
    格式: id,'token','gender','busines','location','school','major','content'

    前7个字段不会包含逗号或引号，第8个字段content可能包含任何字符。
    策略：找到前7个逗号的位置，content = 第8个字段（最后一个引号之前的所有内容）
    """
    try:
        # 找到前7个逗号的位置，分割出前7个字段
        fields = []
        pos = 0
        in_quote = False
        comma_count = 0

        for i, ch in enumerate(record_str):
            if ch == "'" and (i == 0 or record_str[i - 1] != '\\'):
                in_quote = not in_quote
            elif ch == ',' and not in_quote:
                fields.append(record_str[pos:i].strip().strip("'"))
                pos = i + 1
                comma_count += 1
                if comma_count == 7:
                    break

        if comma_count < 7:
            return None

        # content是最后一个字段，去掉首尾引号
        content = record_str[pos:].strip().strip("'")

        # 反转义MySQL的 '' -> '
        content = content.replace("''", "'")

        # 清理字段值
        fields = [_clean_field(f) for f in fields]

        return fields + [content]

    except Exception:
        return None


def _clean_field(value: str) -> str:
    """清理字段值，处理NULL等特殊值"""
    value = value.strip().strip("'")
    if value == 'NULL' or value == '':
        return ''
    return value
