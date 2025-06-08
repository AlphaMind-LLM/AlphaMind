import inspect
import numpy as np
import pandas as pd
from operators import ts_rank, ts_corr, rank, ts_delta, adv, ts_scale, ts_std_dev, add, multiply

def factor_0233(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_corr(rank(ts_delta(open, 5)), rank(adv(vol, 60)), 10), 15) * ts_scale(ts_std_dev(returns, 10), 5) + rank(ts_delta(close, 7)))
    中文描述: MomentumReversalVolatilityAdjusted因子旨在捕捉市场中动量反转和波动性调整的综合效应。该因子首先计算过去5天开盘价变化量的排名，这部分旨在识别短期内开盘价出现显著上涨或下跌的股票。同时，结合过去60天平均成交量的排名，这代表了更长期的市场流动性。然后，计算这两者在过去10天内的相关性，并对其进行时间序列排名，其负值将作为因子的一部分，这意味着我们关注短期开盘价变化与长期流动性之间的负相关，可能预示着短期动量的不可持续。这部分结果将乘以一个经过标准化的过去10天收益率标准差（波动率），以在市场波动较大时放大信号。因子的第二部分是过去7天收盘价变化量的排名，这直接衡量短期价格动量。最终，将第一部分（经过负号处理和波动率调整的开盘价变化与长期流动性相关性）与第二部分（短期收盘价变化排名）相加。其创新在于将开盘价的短期变动（反映日内动能和情绪）与长期流动性进行关联，并通过波动率进行动态加权，同时引入收盘价的动量作为反转的判断基准。当股票开盘价的短期剧烈变动与长期平均成交量呈负相关（例如，开盘价高开但成交量并未显著放大），且短期收盘价动量表现出反转迹象时，因子将产生较高值。该因子可应用于识别超买/超卖，构建反转策略，或作为市场情绪和流动性变化的风向标，辅助进行量化选股和风险管理。
    """

    # Factor 1: 开盘价变化与长期流动性相关性，负调整并波动率加权
    # 1. 计算过去5天开盘价变化量
    delta_open_5 = ts_delta(data['open'], d=5)
    # 2. 对开盘价变化量进行排名
    rank_delta_open = rank(delta_open_5)

    # 3. 计算过去60天平均成交量
    adv_60 = adv(data['vol'], d=60)
    # 4. 对长期平均成交量进行排名
    rank_adv_60 = rank(adv_60)

    # 5. 计算开盘价变化排名与长期成交量排名在过去10天内的相关性
    corr_open_adv = ts_corr(rank_delta_open, rank_adv_60, d=10)
    # 6. 对相关性进行时间序列排名
    ts_rank_corr = ts_rank(corr_open_adv, d=15)

    # 7. 计算过去10天收益率标准差
    std_dev_returns = ts_std_dev(data['returns'], d=10)
    # 8. 标准化波动率
    scaled_volatility = ts_scale(std_dev_returns, d=5)

    # 9. 第一部分因子值： -1 * ts_rank(...) * ts_scale(...)
    factor_part1 = multiply(multiply(-1, ts_rank_corr), scaled_volatility)

    # Factor 2: 短期收盘价变化排名
    # 1. 计算过去7天收盘价变化量
    delta_close_7 = ts_delta(data['close'], d=7)
    # 2. 对收盘价变化量进行排名
    rank_delta_close = rank(delta_close_7)

    # 最终因子：两部分相加
    factor = add(factor_part1, rank_delta_close)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()