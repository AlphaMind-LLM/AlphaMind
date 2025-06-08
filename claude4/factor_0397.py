import inspect
import numpy as np
import pandas as pd
from operators import *

def factor_0397(data, **kwargs):
    """
    数学表达式: subtract(multiply(s_log_1p(rank(ts_std_dev(returns, 10))), ts_rank(ts_corr(vwap, volume, 5), 15)), divide(ts_decay_linear(ts_delta(close, 20), 10), (1 + ts_std_dev(volume, 30))))
    中文描述: 新因子DynamicVolatilityWeightedMomentum旨在捕捉股票的动态动量、波动率适应性与量价协同效应。该因子由两个主要部分构成，并最终取其差值。第一部分（减数）结合了收益率波动率的对数排名与VWAP和成交量相关性的时序排名。具体而言，它首先计算过去10天收益率的标准差，并对结果进行对数变换和排名，以衡量和筛选出相对低波动但有潜在动量的股票。然后，将这个结果乘以VWAP与成交量在过去5天里的相关性（反映量价协同效应）的15天时序排名，以强调动量在量价配合良好时的强度。第二部分（被减数）关注长期价格趋势的线性衰减与成交量波动率的适应性。它计算过去20天收盘价的差值（delta），并进行10天的线性衰减，以捕捉长期趋势的强度和持续性。接着，将这个衰减后的趋势信号除以（1 + 过去30天成交量的标准差），通过加1避免除以零，并使成交量波动率作为自适应的权重，降低高成交量波动性对趋势因子的影响。因子值越高，表明股票在近期具有较强的、且在低波动环境下由量价协同推动的正向动量，同时其长期价格趋势在成交量波动率适应性调整后仍保持良好。该因子适用于关注风险调整后收益的中短期策略，旨在识别那些兼具价格弹性、量价健康度和相对稳定性特征的标的。

    参数:
    - `ts_std_dev(returns, 10)`: 计算过去10天收益率的标准差。
    - `s_log_1p(rank(...))` : 对标准差进行对数变换和排名，用于波动率的非线性处理和相对比较。
    - `ts_corr(vwap, volume, 5)`: 计算VWAP和成交量在过去5天的相关性，反映量价协同。
    - `ts_rank(..., 15)`: 对量价相关性进行15天的时序排名。
    - `ts_delta(close, 20)`: 计算过去20天收盘价的变化。
    - `ts_decay_linear(..., 10)`: 对收盘价变化进行10天的线性衰减。
    - `ts_std_dev(volume, 30)`: 计算过去30天成交量的标准差，用于自适应调整。
    """

    # 第一部分：波动率加权动量与量价协同效应
    # 1. 计算过去10天收益率的标准差
    returns_std_dev = ts_std_dev(data['returns'], d=10)
    # 2. 对标准差进行排名
    ranked_returns_std_dev = rank(returns_std_dev)
    # 3. 对排名的结果进行s_log_1p变换
    log_ranked_returns_std_dev = s_log_1p(ranked_returns_std_dev)

    # 4. 计算VWAP和成交量在过去5天的相关性
    vwap_volume_corr = ts_corr(data['vwap'], data['vol'], d=5)
    # 5. 对相关性进行15天的时序排名
    ts_ranked_vwap_volume_corr = ts_rank(vwap_volume_corr, d=15)

    # 6. 第一部分的乘积
    part1 = multiply(log_ranked_returns_std_dev, ts_ranked_vwap_volume_corr)

    # 第二部分：自适应成交量波动率的长期价格趋势
    # 7. 计算过去20天收盘价的差值
    close_delta = ts_delta(data['close'], d=20)
    # 8. 对收盘价差值进行10天的线性衰减
    decayed_close_delta = ts_decay_linear(close_delta, d=10)

    # 9. 计算过去30天成交量的标准差
    volume_std_dev = ts_std_dev(data['vol'], d=30)
    # 10. (1 + ts_std_dev(volume, 30))，确保分母不为零，并作为自适应权重
    adaptive_vol_weight = add(1, volume_std_dev)
    
    # 防止除以零，对adaptive_vol_weight进行处理
    adaptive_vol_weight = adaptive_vol_weight.replace(0, np.nan) # 将0替换为NaN
   
    # 11. 第二部分的除法
    part2 = divide(decayed_close_delta, adaptive_vol_weight)

    # 最终因子表达式：第一部分减去第二部分
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()