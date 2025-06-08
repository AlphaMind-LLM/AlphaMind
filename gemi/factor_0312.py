import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_sum, add, ts_rank, adv, ts_delta, ts_scale, ts_std_dev, multiply, divide
import pandas as pd
import numpy as np

def factor_0312(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_corr(close, ts_sum(adv20, 10), 5), 15) * rank(ts_delta(add(high, low), 5))) / (ts_scale(ts_std_dev(returns, 10), 10) + 1e-6))
    中文描述: 该创新性因子结合了价格动量、流动性和波动率。它首先计算收盘价与过去10天平均成交额之和在5天窗口内的相关性，并对该相关性在15天内进行排名，这部分借鉴了factor_0085的思路，但调整了参数以捕捉短期价格与成交量的协同效应。同时，它计算了最高价与最低价之和在过去5天的变化量并进行排名，这旨在捕捉日内价格波动的短期动量，借鉴了factor_0082和factor_0223中对价格和成交量变化的关注。因子通过将这两部分的乘积作为分子，强调了当价格动量和与流动性的相关性同向变动时的信号强度。分母部分则使用收益率的标准差进行标准化尺度处理，借鉴了factor_0223中波动率的引入，试图通过标准化来平滑极端值并使因子更具可比性。此外，分母中加入了小常数1e-6以避免除零错误。该因子旨在识别那些既有价格和流动性协同趋势，又考虑了市场波动水平的股票，可能用于捕捉短期趋势反转或延续的机会。
    应用场景包括：
    1. 短期趋势预测：因子值较高可能预示着价格与成交量协同上涨或下跌，存在短期趋势。
    2. 组合构建：可用于构建多头或空头组合，例如选取因子值较高的股票构成多头。
    3. 风险调整：结合波动率信息，有助于在不同市场环境下进行风险调整。
    """

    # 1. 计算 adv20 (20日平均成交额), 借鉴 factor_0085
    data['adv20'] = adv(data['vol'], d=20)

    # 2. 计算 ts_sum(adv20, 10) - 过去10天 adv20 的总和
    sum_adv20_10 = ts_sum(data['adv20'], d=10)

    # 3. 计算 ts_corr(close, ts_sum(adv20, 10), 5) - 收盘价与 sum_adv20_10 的5天相关性
    corr_close_adv_sum = ts_corr(data['close'], sum_adv20_10, d=5)

    # 4. 计算 ts_rank(corr_close_adv_sum, 15) - 相关性的15天排名
    rank_corr_close_adv_sum = ts_rank(corr_close_adv_sum, d=15)

    # 5. 计算 add(high, low) - 最高价和最低价之和, 借鉴 factor_0082
    high_plus_low = add(data['high'], data['low'])

    # 6. 计算 ts_delta(add(high, low), 5) - 过去5天 high_plus_low 的变化量, 借鉴 factor_0082
    delta_high_low = ts_delta(high_plus_low, d=5)

    # 7. 计算 rank(delta_high_low) - high_plus_low 变化量的排名
    rank_delta_high_low = rank(delta_high_low)

    # 8. 计算 ts_std_dev(returns, 10) - 过去10天收益率的标准差, 借鉴 factor_0223
    std_dev_returns_10 = ts_std_dev(data['returns'], d=10)

    # 9. 计算 ts_scale(std_dev_returns_10, 10) - 标准化波动率, 借鉴 factor_0223
    scaled_volatility = ts_scale(std_dev_returns_10, d=10)

    # 10. 计算分子部分: rank_corr_close_adv_sum * rank_delta_high_low
    numerator = multiply(rank_corr_close_adv_sum, rank_delta_high_low)
    
    # 11. 计算分母部分: scaled_volatility + 1e-6 (避免除零)
    denominator = scaled_volatility + 1e-6

    # 12. 计算最终因子值
    factor = divide(numerator, denominator)

    del data['adv20'] # 清理临时列

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
