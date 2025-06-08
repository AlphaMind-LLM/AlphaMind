import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, ts_decay_linear, ts_max, ts_rank, adv, ts_std_dev, ts_scale, add, subtract
import numpy as np
import pandas as pd

def factor_0202(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_decay_linear(ts_corr(rank(ts_max(vwap, 5)), rank(adv(vol, 60)), 10.7), 20.3), 15.8) - rank(ts_delta(add(close, open), 2.5))) * ts_scale(ts_std_dev(returns, 10), 5))
    中文描述: 该因子旨在捕捉市场中的动量反转和流动性变化的综合效应。它通过结合成交量加权平均价(vwap)的最大值排名与长期平均成交量的排名相关性，以及收盘价和开盘价之和的短期变化排名，构建了一个能够识别潜在趋势反转的信号。同时，引入日收益率标准差的标准化尺度项，以衡量市场波动性，从而对因子进行动态调整。其核心思想是，当短期内成交密集区域的价格动量与长期流动性高度一致，而同时开盘到收盘的价格变动呈现反向趋势时，结合市场自身的波动水平，可能预示着即将到来的显著价格反转。该因子可应用于识别超买/超卖，构建反转策略，或作为市场情绪和流动性变化的风向标，辅助进行量化选股和风险管理。
    """

    # 借鉴 Factor_0075 的量价变化趋势捕捉思想，但将其扩展为短期高点与长期流动性的相关性
    # 1. 计算 ts_max(vwap, 5) - 短期VWAP最大值
    vwap_max_5 = ts_max(data['vwap'], d=5)
    # 2. 对短期VWAP最大值进行排名
    rank_vwap_max_5 = rank(vwap_max_5)

    # 借鉴 Factor_0066 和 Factor_0091 的流动性或成交量相关性思想
    # 3. 计算 adv(vol, 60) - 长期平均成交量 (比adv20, adv30更长期，捕捉更稳定的流动性)
    adv_60 = adv(data['vol'], d=60)
    # 4. 对长期平均成交量进行排名
    rank_adv_60 = rank(adv_60)

    # 5. 计算 ts_corr(rank_vwap_max_5, rank_adv_60, 10.7) - 短期vwap高点排名与长期成交量排名相关性
    corr_momentum_liquidity = ts_corr(rank_vwap_max_5, rank_adv_60, d=10.7)

    # 借鉴 Factor_0075 和 Factor_0091 的线性衰减和排名处理
    # 6. 计算 ts_decay_linear(corr_momentum_liquidity, 20.3) - 衰减相关性
    decay_corr = ts_decay_linear(corr_momentum_liquidity, d=20.3)
    # 7. 计算 ts_rank(decay_corr, 15.8) - 对衰减后的相关性进行排名
    term1 = ts_rank(decay_corr, d=15.8)

    # 借鉴 Factor_0067 的价格变化量排名思想，但使用开盘价和收盘价之和，可能更能反映日内交易情绪
    # 8. 计算 add(close, open) - 收盘价与开盘价之和
    close_plus_open = add(data['close'], data['open'])
    # 9. 计算 ts_delta(close_plus_open, 2.5) - 短期(close+open)的变化量
    delta_price_sum = ts_delta(close_plus_open, d=2.5)
    # 10. 对变化量进行排名
    rank_delta_price_sum = rank(delta_price_sum)

    # 借鉴研究资料中对波动率的提及，引入收益率的标准差来衡量市场波动性，并进行标准化
    # 11. 计算 ts_std_dev(returns, 10) - 过去10天收益率的标准差
    std_dev_returns = ts_std_dev(data['returns'], d=10)
    # 12. 计算 ts_scale(std_dev_returns, 5) - 标准化波动率
    scaled_volatility = ts_scale(std_dev_returns, d=5)

    # 组合因子: ((term1 - rank_delta_price_sum) * scaled_volatility)
    # 使用减法来捕捉两部分的反向关系，即当动量流动性相关性排名高，但短期价格变化排名低时，可能预示反转。
    # 乘以标准化波动率，使得因子在市场波动较大时权重更高。
    base_factor = subtract(term1, rank_delta_price_sum)
    factor = base_factor.multiply(scaled_volatility)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()