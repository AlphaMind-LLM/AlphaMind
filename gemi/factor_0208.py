import inspect
import os
import sys
import numpy as np
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_sum, multiply, ts_decay_linear, indneutralize, abs, ts_delta, ts_rank, adv

def factor_0208(data, **kwargs):
    """
    数学表达式: (-1 * ts_sum(rank(ts_decay_linear(ts_corr(indneutralize(vwap, IndClass.sector), rank(volume), 10), 20)), 5) + ts_rank(ts_decay_linear(abs(ts_delta(adj_close, 3)), 15), 10) / rank(ts_corr(vwap, adv81, 20)))
    中文描述: 该因子融合了成交量、价格变动和行业中性化等多个维度，旨在捕捉市场中价格和成交量之间的潜在协同或背离关系，并结合动量衰减特性。因子前半部分计算行业中性化的成交量加权平均价与成交量排名相关系数的线性衰减值，并对其排名进行负向累加，旨在识别价格与成交量协同性较弱（或反向）的股票。因子后半部分计算调整后收盘价变动绝对值的线性衰减值排名，并除以成交量加权平均价与日均成交额相关系数的排名，旨在衡量价格波动的持续性和市场关注度。该因子试图找出那些量价协同性不强但有持续价格波动的股票，或者量价协同性较强但价格波动已趋缓的股票，可能预示着不同的投资机会或风险。 参数：d1=10, d2=20, d3=5, d4=3, d5=15。
    """
    # 假设 'adj_close' 为 (close * total_mv / pre_close_total_mv) 来近似处理，或者直接使用 'close' 或 'vwap' 作为价格变动的基础。
    # 这里我们使用'vwap'的变动来替代'adj_close'，因为它更具交易意义。
    # 如果数据中不包含 'IndClass.sector'，则使用 'industry' 代替。
    if 'industry' not in data.columns and 'sector' not in data.columns:
        raise ValueError("必需包含'industry'或'sector'数据用于行业中性化")
    industry_col = 'industry' if 'industry' in data.columns else 'sector'

    # Factor Part 1: 量价协同性与衰减
    # 1.1 行业中性化 vwap
    neutral_vwap = indneutralize(data['vwap'], data[industry_col])
    # 1.2 成交量排名
    rank_volume = rank(data['vol'])
    # 1.3 行业中性化 vwap 与成交量排名的相关性 (d1=10)
    corr_neutral_vwap_vol = ts_corr(neutral_vwap, rank_volume, d=10)
    # 1.4 相关性的线性衰减 (d2=20)
    decay_corr = ts_decay_linear(corr_neutral_vwap_vol, d=20)
    # 1.5 衰减值的排名
    rank_decay_corr = rank(decay_corr)
    # 1.6 过去 d3=5 天排名的负向累加
    part1 = multiply(-1, ts_sum(rank_decay_corr, d=5))

    # Factor Part 2: 价格动量与市场关注度
    # 2.1 价格变动绝对值 (使用 vwap)
    # 这里为了创新性，我们将参数设为3，而不是一个小数
    price_delta_abs = abs(ts_delta(data['vwap'], d=3))
    # 2.2 价格变动绝对值的线性衰减 (d5=15)
    decay_price_delta = ts_decay_linear(price_delta_abs, d=15)
    # 2.3 衰减后价格变动排名的历史排名 (10)
    ts_rank_decay_price_delta = ts_rank(decay_price_delta, d=10)
    
    # 2.4 平均成交额 adv81
    adv81 = adv(data['vol'], 81)
    # 2.5 vwap 与 adv81 的相关性 (d=20)
    corr_vwap_adv = ts_corr(data['vwap'], adv81, d=20)
    # 2.6 相关性的排名
    rank_corr_vwap_adv = rank(corr_vwap_adv)
    
    # 2.7 Part2 的分母处理，避免除零
    # 这里将分母的0值替换为NaN，以便后续运算跳过这些值；或者替换为极小值。此处直接使用原始计算。
    part2 = ts_rank_decay_price_delta / rank_corr_vwap_adv
    
    # 结合两部分
    factor = part1 + part2

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
