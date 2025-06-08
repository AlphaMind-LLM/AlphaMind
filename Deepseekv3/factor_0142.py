import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_delta, ts_sum, ts_corr, ts_max, sign, ts_decay_linear, ts_std_dev, add, multiply

def factor_0142(data, **kwargs):
    """
    数学表达式: rank(((ts_corr(ts_delta(close, 1), ts_sum(volume, 5), 5) * ts_max(sign(ts_delta(close, 1)), 3)) + (ts_decay_linear(ts_corr(rank(vwap), rank(volume), 3), 5) * ts_std_dev(close, 8))))
    中文描述: 这是一个融合了动量趋势、短期成交量相关性、长期量价关系以及波动率的创新性因子。它结合了Factor_0009（关注价格变化趋势和反转）、Factor_0029（关注价格趋势和成交量）以及Factor_0095（关注量价关系和时间衰减）的元素。

    因子功能:
    该因子通过计算日涨跌幅与短期成交量之和的相关性，并乘以过去三天涨跌幅符号的最大值，来捕捉短期市场情绪和动量的一致性。同时，它结合了成交量加权平均价和成交量排名的衰减相关性，并乘以近8日收盘价标准差，旨在识别价格运动中的量价配合有效性和潜在的波动性放大。

    计算逻辑:
    1. `ts_delta(close, 1)`: 计算每日收盘价变化，代表日涨跌幅。
    2. `ts_sum(volume, 5)`: 计算过去5天的总成交量，代表短期成交活跃度。
    3. `ts_corr(ts_delta(close, 1), ts_sum(volume, 5), 5)`: 计算日涨跌幅与短期总成交量在过去5天内的相关性，捕捉短期价格趋势与成交量的配合情况。
    4. `sign(ts_delta(close, 1))` : 获取日涨跌幅的方向（上涨为1，下跌为-1，不变为0）。
    5. `ts_max(sign(ts_delta(close, 1)), 3)`: 计算过去3天日涨跌幅方向的最大值，旨在识别短期内是否有持续的上涨动能（如连续上涨）。
    6. `rank(vwap)`: 对成交量加权平均价进行排名。
    7. `rank(volume)`: 对成交量进行排名。
    8. `ts_corr(rank(vwap), rank(volume), 3)`: 计算成交量加权平均价排名与成交量排名在过去3天内的相关性，反映短期量价的协同性。
    9. `ts_decay_linear(ts_corr(rank(vwap), rank(volume), 3), 5)`: 对上述量价相关性进行5天的线性衰减，赋予近期数据更高的权重。
    10. `ts_std_dev(close, 8)`: 计算过去8天收盘价的标准差，衡量价格波动性。
    11. 最终因子值为上述两部分（短期动量与成交量相关性，以及长期衰减量价相关性与波动率）的加和，并进行全市场排名。

    因子应用场景:
    1. 趋势和动量策略：当因子值较高时，可能表示价格上涨得到成交量支持，且短期上涨动能持续，预示着上涨趋势的强化；反之也可能预示下跌趋势。
    2. 量价分析：帮助识别价格趋势是否与成交量保持一致，例如在高相关性且因子值较高时，可能表明强劲的买入意愿。
    3. 波动性过滤：结合标准差，可以在识别趋势的同时，考虑价格的稳定性。
    4. 反转识别：当因子值从极端高位或低位开始反转，且相关的趋势指标没有显著变化时，可能预示动能减弱或反转信号。
    5. 多周期融合：该因子融合了短期（5天、3天）和中期（8天）的时间窗口，使其能从不同时间维度捕捉市场动态。
    """

    # Factor_0009和Factor_0029的元素：短期价格变化趋势与成交量
    delta_close_1 = ts_delta(data['close'], 1)
    sum_volume_5 = ts_sum(data['vol'], 5)
    corr_delta_volume_5 = ts_corr(delta_close_1, sum_volume_5, 5)
    
    sign_delta_close = sign(delta_close_1)
    max_sign_delta_close_3 = ts_max(sign_delta_close, 3)
    
    # 第一部分：短期动量与成交量相关性
    part1 = multiply(corr_delta_volume_5, max_sign_delta_close_3)

    # Factor_0095的元素：量价关系与衰减，结合Factor_0020的波动率概念
    rank_vwap = rank(data['vwap'])
    rank_volume = rank(data['vol'])
    corr_vwap_volume_3 = ts_corr(rank_vwap, rank_volume, 3)
    
    decay_linear_corr_vwap_volume_5 = ts_decay_linear(corr_vwap_volume_3, 5)
    
    std_dev_close_8 = ts_std_dev(data['close'], 8)
    
    # 第二部分：衰减量价相关性与波动率
    part2 = multiply(decay_linear_corr_vwap_volume_5, std_dev_close_8)

    # 最终因子是两部分的加和再排名
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()