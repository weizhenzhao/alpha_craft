#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新闻数据与股票涨跌幅关联脚本

功能：
1. 读取 news_csv 文件夹下的所有 CSV 文件
2. 按股票代码和日期聚合，将同一天的新闻内容拼接
3. 关联 data/iFinD_stock_tol.csv 获取第二天涨跌幅
4. 输出合并后的数据集
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import re
from collections import defaultdict, Counter
import jieba
import jieba.analyse


class NewsReturnsMerger:
    """新闻数据与涨跌幅合并处理器"""

    def __init__(self, news_dir: str = "news_csv",
                 market_data_path: str = "data/iFinD_stock_tol.csv",
                 output_path: str = "news_with_returns.csv"):
        self.news_dir = Path(news_dir)
        self.market_data_path = Path(market_data_path)
        self.output_path = Path(output_path)

    def normalize_stock_code(self, code: str) -> str:
        """
        标准化股票代码格式
        将各种格式统一为 000001.SZ 或 600000.SH 格式
        """
        if not code:
            return ""

        code = str(code).strip()

        # 移除已有的后缀
        code = code.replace('.SH', '').replace('.SZ', '').replace('.sh', '').replace('.sz', '')

        # 只保留数字部分
        code = re.sub(r'[^0-9]', '', code)

        # 补齐6位
        code = code.zfill(6)

        # 判断交易所
        if len(code) == 6:
            if code.startswith('6') or code.startswith('5') or code.startswith('9'):
                return f"{code}.SH"
            else:
                return f"{code}.SZ"

        return code

    def load_market_data(self) -> pd.DataFrame:
        """加载行情数据"""
        print(f"📊 加载行情数据: {self.market_data_path}")

        # 使用 chunksize 分批读取大数据文件
        chunks = []
        chunk_iter = pd.read_csv(
            self.market_data_path,
            encoding='utf-8',
            chunksize=50000,
            usecols=['代码', '时间', '涨跌幅(%)', '开盘价(元)', '收盘价(元)', '成交量(万股)']
        )

        for chunk in chunk_iter:
            # 处理日期格式
            chunk['时间'] = pd.to_datetime(chunk['时间'], errors='coerce')
            # 过滤掉无效数据
            chunk = chunk.dropna(subset=['代码', '时间', '涨跌幅(%)'])
            if not chunk.empty:
                chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()

        # 标准化股票代码
        df['stock_code_norm'] = df['代码'].apply(self.normalize_stock_code)

        print(f"   ✅ 加载完成: {len(df)} 条行情数据")
        return df

    def load_all_news(self) -> pd.DataFrame:
        """加载所有新闻数据"""
        print(f"📰 扫描新闻文件夹: {self.news_dir}")

        if not self.news_dir.exists():
            raise FileNotFoundError(f"新闻文件夹不存在: {self.news_dir}")

        news_files = list(self.news_dir.glob("*.csv"))
        print(f"   发现 {len(news_files)} 个 CSV 文件")

        all_news = []
        for i, file_path in enumerate(news_files, 1):
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')

                # 检查必要的列
                required_cols = ['stock_code', 'full_content', 'publish_date']
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    print(f"   ⚠️ {file_path.name} 缺少列: {missing_cols}")
                    continue

                # 选择需要的列
                cols_to_keep = ['stock_code', 'full_content', 'publish_date', 'news_title', 'source']
                available_cols = [col for col in cols_to_keep if col in df.columns]
                df = df[available_cols]

                all_news.append(df)

                if i % 50 == 0 or i == len(news_files):
                    print(f"   已处理 {i}/{len(news_files)} 个文件...")

            except Exception as e:
                print(f"   ⚠️ 读取 {file_path.name} 失败: {e}")
                continue

        if not all_news:
            raise ValueError("没有成功加载任何新闻数据")

        combined_df = pd.concat(all_news, ignore_index=True)
        print(f"   ✅ 共加载 {len(combined_df)} 条新闻")

        return combined_df

    def process_news(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """
        处理新闻数据：
        1. 标准化股票代码
        2. 解析日期
        3. 按股票+日期聚合，拼接内容
        """
        print("\n🔄 处理新闻数据...")

        # 标准化股票代码
        news_df['stock_code_norm'] = news_df['stock_code'].apply(self.normalize_stock_code)

        # 处理日期
        news_df['publish_date'] = pd.to_datetime(news_df['publish_date'], errors='coerce')
        news_df = news_df.dropna(subset=['publish_date', 'stock_code_norm'])

        # 过滤掉空内容
        news_df = news_df[news_df['full_content'].notna()]
        news_df = news_df[news_df['full_content'].str.strip() != '']

        print(f"   有效新闻数: {len(news_df)}")

        # 按股票代码和日期聚合
        grouped = news_df.groupby(['stock_code_norm', 'publish_date']).agg({
            'full_content': lambda x: '\n\n--- 新闻分隔 ---\n\n'.join(x.dropna().astype(str).str.strip()),
            'news_title': lambda x: ' | '.join(x.dropna().astype(str).str.strip().unique()),
            'source': lambda x: ' | '.join(x.dropna().astype(str).str.strip().unique()),
            'stock_code': 'first'
        }).reset_index()

        # 统计每天新闻数量
        news_counts = news_df.groupby(['stock_code_norm', 'publish_date']).size().reset_index(name='news_count')
        grouped = grouped.merge(news_counts, on=['stock_code_norm', 'publish_date'])

        print(f"   聚合后记录数: {len(grouped)}")
        print(f"   平均每日新闻数: {grouped['news_count'].mean():.2f}")

        return grouped

    def merge_with_returns(self, news_df: pd.DataFrame, market_df: pd.DataFrame) -> pd.DataFrame:
        """
        将新闻数据与行情数据关联，获取第二天涨跌幅
        """
        print("\n🔗 关联行情数据...")

        # 计算第二天日期
        news_df['next_date'] = news_df['publish_date'] + timedelta(days=1)

        # 准备行情数据：创建日期+股票代码的查找键
        market_df = market_df.copy()
        market_df['trade_date'] = pd.to_datetime(market_df['时间'], errors='coerce').dt.date
        news_df['next_date_key'] = news_df['next_date'].dt.date

        # 重命名行情列以便清晰，并确保数值类型
        market_df = market_df.rename(columns={
            '涨跌幅(%)': 'next_day_return',
            '开盘价(元)': 'open_price',
            '收盘价(元)': 'close_price',
            '成交量(万股)': 'volume'
        })

        # 转换涨跌幅为数值类型
        market_df['next_day_return'] = pd.to_numeric(market_df['next_day_return'], errors='coerce')
        market_df['open_price'] = pd.to_numeric(market_df['open_price'], errors='coerce')
        market_df['close_price'] = pd.to_numeric(market_df['close_price'], errors='coerce')
        market_df['volume'] = pd.to_numeric(market_df['volume'], errors='coerce')

        # 合并：按股票代码和第二天日期
        merged = news_df.merge(
            market_df[['stock_code_norm', 'trade_date', 'next_day_return', 'open_price', 'close_price', 'volume']],
            left_on=['stock_code_norm', 'next_date_key'],
            right_on=['stock_code_norm', 'trade_date'],
            how='left'
        )

        # 清理列
        merged = merged.drop(columns=['next_date_key', 'trade_date'], errors='ignore')

        # 统计匹配情况
        matched = merged['next_day_return'].notna().sum()
        total = len(merged)
        print(f"   ✅ 成功关联: {matched}/{total} ({matched/total*100:.2f}%)")

        return merged

    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加衍生特征"""
        print("\n✨ 添加衍生特征...")

        # 内容长度
        df['content_length'] = df['full_content'].str.len()

        # 星期几 (0=周一, 6=周日)
        df['day_of_week'] = df['publish_date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

        # 涨跌幅分类
        def classify_return(ret):
            if pd.isna(ret):
                return 'unknown'
            if ret > 5:
                return 'strong_up'
            elif ret > 2:
                return 'up'
            elif ret > 0:
                return 'slight_up'
            elif ret == 0:
                return 'flat'
            elif ret > -2:
                return 'slight_down'
            elif ret > -5:
                return 'down'
            else:
                return 'strong_down'

        df['return_category'] = df['next_day_return'].apply(classify_return)

        # 涨跌方向
        df['direction'] = df['next_day_return'].apply(
            lambda x: 'up' if pd.notna(x) and x > 0 else ('down' if pd.notna(x) and x < 0 else 'unknown')
        )

        print(f"   特征已添加")
        return df

    def run(self, sample_only: bool = False, sample_n: int = 1000,
            analyze_keywords: bool = False, top_keywords: int = 20) -> pd.DataFrame:
        """执行完整流程"""
        print("=" * 60)
        print("📈 新闻数据与涨跌幅合并处理")
        print("=" * 60)

        # 1. 加载数据
        news_df = self.load_all_news()
        market_df = self.load_market_data()

        if sample_only and len(news_df) > sample_n:
            print(f"\n🎯 使用样本模式 (随机抽取 {sample_n} 条)")
            news_df = news_df.sample(n=sample_n, random_state=42)

        # 2. 处理新闻
        processed_news = self.process_news(news_df)

        # 3. 合并行情
        merged = self.merge_with_returns(processed_news, market_df)

        # 4. 添加特征
        final_df = self.add_features(merged)

        # 5. 调整列顺序
        col_order = [
            'stock_code', 'stock_code_norm', 'publish_date', 'next_date',
            'news_count', 'news_title', 'source',
            'next_day_return', 'direction', 'return_category',
            'open_price', 'close_price', 'volume',
            'content_length', 'day_of_week', 'is_weekend',
            'full_content'
        ]

        # 只保留存在的列
        col_order = [col for col in col_order if col in final_df.columns]
        final_df = final_df[col_order]

        # 6. 保存结果
        final_df.to_csv(self.output_path, index=False, encoding='utf-8-sig')
        print(f"\n💾 结果已保存: {self.output_path}")

        # 7. 输出统计
        self.print_statistics(final_df)

        # 8. 关键词分析（可选）
        if analyze_keywords:
            keyword_df, sample_df = self.analyze_keywords_returns(final_df, top_n=top_keywords, save_samples=100)
            if not keyword_df.empty:
                keyword_output = self.output_path.parent / f"keyword_analysis_{self.output_path.stem}.csv"
                self.save_keyword_analysis(keyword_df, sample_df, str(keyword_output))

        return final_df

    def print_statistics(self, df: pd.DataFrame):
        """输出统计信息"""
        print("\n" + "=" * 60)
        print("📊 数据统计")
        print("=" * 60)

        print(f"\n总记录数: {len(df)}")
        print(f"唯一股票数: {df['stock_code_norm'].nunique()}")
        print(f"日期范围: {df['publish_date'].min().date()} 至 {df['publish_date'].max().date()}")

        print(f"\n涨跌幅分布:")
        if df['next_day_return'].notna().any():
            print(f"  平均值: {df['next_day_return'].mean():.4f}%")
            print(f"  标准差: {df['next_day_return'].std():.4f}%")
            print(f"  最小值: {df['next_day_return'].min():.4f}%")
            print(f"  最大值: {df['next_day_return'].max():.4f}%")

            print(f"\n涨跌方向分布:")
            direction_counts = df['direction'].value_counts()
            for direction, count in direction_counts.items():
                print(f"  {direction}: {count} ({count/len(df)*100:.2f}%)")

            print(f"\n涨跌幅分类分布:")
            cat_counts = df['return_category'].value_counts()
            for cat, count in cat_counts.items():
                print(f"  {cat}: {count} ({count/len(df)*100:.2f}%)")

        print(f"\n新闻数量分布:")
        print(f"  平均每只股票每天: {df['news_count'].mean():.2f} 条")
        print(f"  最多新闻数: {df['news_count'].max()} 条")

        print(f"\n内容长度统计:")
        print(f"  平均长度: {df['content_length'].mean():.0f} 字符")
        print(f"  中位数: {df['content_length'].median():.0f} 字符")

    def get_stopwords(self) -> set:
        """获取停用词集合"""
        # 基础停用词
        stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也',
            '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那',
            '个', '为', '之', '与', '及', '等', '或', '但', '而', '因为', '所以', '如果', '虽然', '则',
            '于', '被', '把', '给', '让', '向', '往', '从', '自', '到', '关于', '根据', '按照', '通过',
            '对于', '作为', '除了', '除去', '凭着', '随着', '随着', '为了', '为着', '除了', '除开',
            '公司', '股份', '有限', '集团', '企业', '证券', '投资', '市场', '股票', '股东', '公告',
            '万元', '亿元', '元', '年', '月', '日', '时', '分', '秒', '第', '号', '期', '版',
            '表示', '认为', '可以', '进行', '已经', '开始', '目前', '现在', '今天', '今年',
            '记者', '报道', '获悉', '了解', '显示', '显示', '成为', '实现', '完成', '达到',
            '增长', '下降', '上涨', '下跌', '增加', '减少', '扩大', '缩小', '提高', '降低',
            '主要', '相关', '有关', '其他', '一定', '一些', '这些', '那些', '这样', '那样',
            '我们', '你们', '他们', '它们', '咱们', '大家', '别人', '本人', '本身',
            '什么', '怎么', '怎样', '为什么', '如何', '多少', '几', '谁', '哪', '哪个',
            '将', '已', '正', '将', '曾', '刚', '才', '马上', '立刻', '立即', '正在',
            '该', '此', '本', '另', '别', '某', '每', '各', '诸', '凡', '凡例',
            '及', '以及', '还有', '另外', '此外', '再者', '否则', '不然', '要不',
            '由于', '因此', '因而', '从而', '于是', '然后', '后来', '接着', '随即',
            '越', '很', '非常', '十分', '极其', '格外', '分外', '更加', '越加',
            '最', '顶', '极', '极其', '特别', '尤其', '稍微', '略微', '有点儿',
            '较', '比较', '稍微', '略微', '大致', '大体', '大概', '大约', '约',
            '早', '晚', '先', '后', '前', '间', '中', '内', '外', '里', '边',
            '儿', '子', '头', '家', '员', '者', '师', '生', '工', '手', '友',
            '啊', '呀', '呢', '吧', '吗', '哇', '哪', '哦', '哈', '哟', '唉',
            '只', '个', '条', '张', '本', '件', '份', '种', '类', '双', '对',
            '万', '千', '百', '十', '零', '两', '几', '半', '整', '余', '多',
            '来', '过', '过', '下', '回', '遍', '顿', '番', '阵', '遭',
            '使', '令', '叫', '让', '派', '请', '劝', '求', '托', '约',
            '称', '认', '以为', '觉得', '感到', '打算', '想要', '希望',
            '为', '为了', '为着', '因', '因为', '由于', '因此', '因而',
            '则', '却', '可', '可是', '但', '但是', '而', '而且', '并且',
            '而且', '况且', '何况', '再说', '再者', '否则', '不然',
            '或', '或者', '还是', '要么', '既', '既然', '即使', '哪怕',
            '尽管', '不管', '无论', '不论', '不要', '不能', '不会',
            '应该', '应当', '应', '该', '须', '必须', '必要', '需要',
            '得', '须得', '必得', '要得', '别', '不要', '甭', '不必',
            '未必', '也许', '或许', '大概', '大约', '约莫', '约',
            '几乎', '简直', '根本', '决', '绝对', '完全', '都', '总',
            '始终', '一向', '从来', '始终', '毕竟', '究竟', '到底',
            '终于', '结果', '后果', '成果', '然后', '而后', '以后',
            '后来', '之后', '随即', '随手', '随后', '立刻', '立即',
            '马上', '赶紧', '赶快', '连忙', '急忙', '匆忙', '仓促',
            '临时', '暂时', '暂且', '暂', '权且', '姑且', '且',
            '慢说', '别说', '不但', '不仅', '不只', '不光', '不单',
            '而且', '并且', '况且', '何况', '再说', '再者', '否则',
            '不然', '要不', '要么', '因为', '由于', '因此', '因而',
            '从而', '于是', '所以', '因而', '因此', '因为', '由于',
        }
        return stopwords

    def extract_keywords_from_text(self, text: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """
        使用jieba从文本中提取关键词
        返回: [(关键词, 权重), ...]
        """
        if not text or pd.isna(text):
            return []

        # 清理文本
        text = str(text).strip()
        if not text:
            return []

        # 使用jieba TF-IDF提取关键词
        try:
            keywords = jieba.analyse.extract_tags(
                text,
                topK=top_k,
                withWeight=True,
                allowPOS=('n', 'nr', 'ns', 'nt', 'nw', 'nz', 'v', 'vd', 'vn', 'a', 'an', 'i')  # 名词、动词、形容词等
            )
        except Exception as e:
            print(f"   关键词提取失败: {e}")
            return []

        # 过滤停用词和单字词
        stopwords = self.get_stopwords()
        filtered_keywords = [
            (kw, weight) for kw, weight in keywords
            if len(kw) >= 2 and kw not in stopwords and not kw.isdigit()
        ]

        return filtered_keywords

    def analyze_keywords_returns(self, df: pd.DataFrame, top_n: int = 20,
                                    save_samples: int = 100) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        分析关键词与涨跌幅的关系
        返回每个关键词的出现次数和平均涨跌幅，同时保存示例新闻
        """
        print("\n🔍 开始关键词分析...")

        # 只处理有涨跌幅数据的记录
        valid_df = df[df['next_day_return'].notna()].copy()
        if len(valid_df) == 0:
            print("   ⚠️ 没有有效的涨跌幅数据，无法分析关键词")
            return pd.DataFrame(), pd.DataFrame()

        print(f"   有效记录数: {len(valid_df)}")

        # 统计每个关键词的数据
        keyword_stats = defaultdict(lambda: {'returns': [], 'count': 0})

        # 收集示例新闻（限制数量）
        sample_news = []
        sample_limit = min(save_samples, len(valid_df))

        # 遍历每条新闻提取关键词
        total_rows = len(valid_df)
        for row_num, (idx, row) in enumerate(valid_df.iterrows(), 1):
            text = row['full_content']
            ret = row['next_day_return']

            # 提取关键词
            keywords = self.extract_keywords_from_text(text, top_k=50)
            keyword_list = [kw for kw, _ in keywords]

            for kw, weight in keywords:
                keyword_stats[kw]['returns'].append(ret)
                keyword_stats[kw]['count'] += 1

            # 收集示例（只收集前sample_limit条）
            if row_num <= sample_limit:
                # 截取新闻内容前500字符作为预览
                content_preview = str(text)[:500] + "..." if len(str(text)) > 500 else str(text)
                sample_news.append({
                    'stock_code': row.get('stock_code', ''),
                    'stock_code_norm': row.get('stock_code_norm', ''),
                    'stock_name': row.get('stock_name', ''),
                    'publish_date': row.get('publish_date', ''),
                    'next_date': row.get('next_date', ''),
                    'next_day_return': ret,
                    'direction': row.get('direction', ''),
                    'news_count': row.get('news_count', 1),
                    'keywords': ' | '.join(keyword_list),   # 前50个关键词
                    'keywords_count': len(keyword_list),
                    'content_preview': content_preview,
                })

            # 每100条显示进度
            if row_num % 100 == 0:
                print(f"   已处理 {row_num}/{total_rows} 条新闻...")

        print(f"   共提取到 {len(keyword_stats)} 个不同关键词")
        print(f"   已收集 {len(sample_news)} 条示例新闻")

        # 构建关键词结果DataFrame
        results = []
        for kw, stats in keyword_stats.items():
            returns = stats['returns']
            avg_return = sum(returns) / len(returns) if returns else 0
            results.append({
                'keyword': kw,
                'count': stats['count'],
                'avg_return': avg_return,
                'total_return': sum(returns),
                'std_return': np.std(returns) if len(returns) > 1 else 0,
                'min_return': min(returns) if returns else 0,
                'max_return': max(returns) if returns else 0,
                'up_count': sum(1 for r in returns if r > 0),
                'down_count': sum(1 for r in returns if r < 0),
            })

        result_df = pd.DataFrame(results)

        # 按出现次数排序，取前top_n
        result_df = result_df.sort_values('count', ascending=False).head(top_n)

        # 构建示例新闻DataFrame
        sample_df = pd.DataFrame(sample_news)

        print(f"   ✅ 关键词分析完成，找到前 {len(result_df)} 个高频关键词")

        return result_df, sample_df

    def save_keyword_analysis(self, keyword_df: pd.DataFrame, sample_df: pd.DataFrame,
                               output_path: str = "keyword_analysis.csv",
                               min_count: int = 3):
        """保存关键词分析结果和示例新闻

        min_count: 排行与 *_by_return.csv 仅保留出现次数不少于该值的关键词（降低偶然性）。
        """
        if keyword_df.empty:
            print("   ⚠️ 没有关键词分析结果可保存")
            return

        # 按出现频率排序保存原始结果
        keyword_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n💾 关键词分析结果已保存: {output_path}")

        # 保存示例新闻
        if not sample_df.empty:
            sample_path = output_path.replace('.csv', '_samples.csv')
            sample_df.to_csv(sample_path, index=False, encoding='utf-8-sig')
            print(f"💾 示例新闻已保存: {sample_path}")
            print(f"   包含 {len(sample_df)} 条新闻及其提取的关键词")

        # 过滤出现次数（避免低频词偶然性）
        valid_df = keyword_df[keyword_df['count'] >= min_count].copy()
        if valid_df.empty:
            print(f"   ⚠️ 没有关键词满足出现次数>={min_count}，跳过排行与按涨跌幅导出")
            return

        # 按平均涨跌幅排序
        top10 = valid_df.sort_values('avg_return', ascending=False).head(10)
        bottom10 = valid_df.sort_values('avg_return', ascending=True).head(10)

        # 打印平均涨跌幅最高的10个关键词
        print("\n" + "=" * 70)
        print(f"📈 平均涨跌幅最高的10个关键词 (出现次数>={min_count})")
        print("=" * 70)

        for idx, row in top10.iterrows():
            up_pct = row['up_count'] / row['count'] * 100 if row['count'] > 0 else 0
            print(f"\n{idx+1}. 关键词: {row['keyword']}")
            print(f"   平均涨跌幅: {row['avg_return']:.4f}% ⬆️")
            print(f"   出现次数: {row['count']}")
            print(f"   上涨/下跌: {row['up_count']}/{row['down_count']} ({up_pct:.1f}%/{100-up_pct:.1f}%)")
            print(f"   标准差: {row['std_return']:.4f}% | 范围: [{row['min_return']:.4f}%, {row['max_return']:.4f}%]")

        # 打印平均涨跌幅最低的10个关键词
        print("\n" + "=" * 70)
        print(f"📉 平均涨跌幅最低的10个关键词 (出现次数>={min_count})")
        print("=" * 70)

        for i, (idx, row) in enumerate(bottom10.iterrows(), 1):
            up_pct = row['up_count'] / row['count'] * 100 if row['count'] > 0 else 0
            print(f"\n{i}. 关键词: {row['keyword']}")
            print(f"   平均涨跌幅: {row['avg_return']:.4f}% ⬇️")
            print(f"   出现次数: {row['count']}")
            print(f"   上涨/下跌: {row['up_count']}/{row['down_count']} ({up_pct:.1f}%/{100-up_pct:.1f}%)")
            print(f"   标准差: {row['std_return']:.4f}% | 范围: [{row['min_return']:.4f}%, {row['max_return']:.4f}%]")

        # 额外保存按涨跌幅排序的结果
        sorted_by_return_path = output_path.replace('.csv', '_by_return.csv')
        valid_df.sort_values('avg_return', ascending=False).to_csv(
            sorted_by_return_path, index=False, encoding='utf-8-sig'
        )
        print(f"\n💾 按涨跌幅排序的结果已保存: {sorted_by_return_path}")

    def analyze_existing_data(self, data_path: str = None, top_keywords: int = 20) -> pd.DataFrame:
        """
        对已有的新闻数据进行关键词分析
        可以直接加载之前生成的 news_with_returns.csv 文件
        """
        data_path = data_path or str(self.output_path)
        print(f"\n📂 加载现有数据: {data_path}")

        try:
            df = pd.read_csv(data_path, encoding='utf-8-sig')
            print(f"   ✅ 加载完成: {len(df)} 条记录")
        except Exception as e:
            print(f"   ❌ 加载失败: {e}")
            return pd.DataFrame()

        # 确保必要的列存在
        required_cols = ['full_content', 'next_day_return']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"   ❌ 数据缺少必要列: {missing_cols}")
            return pd.DataFrame()

        # 进行关键词分析
        keyword_df, sample_df = self.analyze_keywords_returns(df, top_n=top_keywords, save_samples=100)

        # 保存结果
        if not keyword_df.empty:
            output_path = Path(data_path).parent / f"keyword_analysis_{Path(data_path).stem}.csv"
            self.save_keyword_analysis(keyword_df, sample_df, str(output_path))

        return keyword_df


def main():
    import argparse

    parser = argparse.ArgumentParser(description='新闻数据与涨跌幅合并工具')
    parser.add_argument('--news-dir', default='news_csv', help='新闻CSV文件夹路径')
    parser.add_argument('--market-data', default='data/iFinD_stock_tol.csv', help='行情数据CSV路径')
    parser.add_argument('--output', default='news_with_returns.csv', help='输出文件路径')
    parser.add_argument('--sample', action='store_true', help='仅处理样本数据（用于测试）')
    parser.add_argument('--sample-n', type=int, default=1000, help='样本数量')
    parser.add_argument('--analyze-keywords', action='store_true', help='是否进行关键词分析')
    parser.add_argument('--top-keywords', type=int, default=20, help='关键词分析中保留的高频词数量')
    parser.add_argument('--analyze-only', type=str, help='仅对指定数据文件进行关键词分析（跳过数据合并流程）')

    args = parser.parse_args()

    merger = NewsReturnsMerger(
        news_dir=args.news_dir,
        market_data_path=args.market_data,
        output_path=args.output
    )

    # 如果指定了仅分析模式
    if args.analyze_only:
        merger.analyze_existing_data(args.analyze_only, top_keywords=args.top_keywords)
    else:
        merger.run(sample_only=args.sample, sample_n=args.sample_n,
                   analyze_keywords=args.analyze_keywords, top_keywords=args.top_keywords)


if __name__ == "__main__":
    main()
