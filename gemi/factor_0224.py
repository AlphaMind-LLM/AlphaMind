import inspect
import numpy as np
from operators import rank, ts_covariance, ts_decay_linear, adv, ts_rank, ts_corr, multiply, ts_sum, ts_delta, subtract

def factor_0224(data, **kwargs):
    """
    数学表达式: (ts_rank(ts_covariance(rank(high), ts_decay_linear(adv(vol, 10), 5), 10), 5) - multiply(rank(ts_corr(open, vwap, 15)), ts_sum(ts_delta(close, 3), 5)))
    中文描述: VolPriceSentimentTrend因子旨在捕捉价格、成交量与市场情绪的综合趋势。该因子由两部分之差构成。第一部分衡量最高价排名与短期平均成交额线性衰减协方差的时间序列排名：首先计算过去10天平均成交量的5日线性衰减值，然后计算最高价排名与该衰减值在过去10天内的协方差，最后获取该协方差在过去5天内的时间序列排名。这部分旨在识别价格上涨（高峰）是否伴随着有效的活跃资金（通过成交额线性衰减衡量）流入，形成健康的量价配合趋势。协方差越高，表明量价配合越好，排名越靠前。第二部分则结合了开盘价与VWAP相关性的排名以及收盘价三日变化的总和：计算开盘价与VWAP在过去15天内的相关性并进行排名，然后计算收盘价过去3天的变化量在过去5天的总和，将两者相乘。这部分试图捕捉交易初始阶段的买卖力量对比（通过开盘价与VWAP相关性衡量市场情绪偏离），并结合价格的短期累计变动。如果开盘价和VWAP相关性高，且短期价格累计变化大，可能预示着强烈的短期市场情绪（无论是正向还是负向）。最终因子值是第一部分减去第二部分。较高的因子值意味着价格与成交量有良好的正向配合且市场情绪趋势健康，同时短期内市场情绪过热或价格剧烈波动的负面影响较小，可能预示股票上涨动能持续。较低的因子值可能暗示量价背离或市场情绪出现异常，存在潜在的逆转风险。
    """

    # 第一部分：最高价与短期成交额的协方差排名
    # 1. 计算adv(vol, 10) (10日平均成交量)
    adv_vol_10 = adv(data['vol'], d=10)
    
    # 2. 计算adv_vol_10的5日线性衰减
    decay_adv_vol = ts_decay_linear(adv_vol_10, d=5)

    # 3. 计算rank(high)
    rank_high = rank(data['high'])

    # 4. 计算rank_high与decay_adv_vol在10天内的协方差
    covariance_high_vol = ts_covariance(rank_high, decay_adv_vol, d=10)

    # 5. 计算协方差在5天内的序列排名
    first_part = ts_rank(covariance_high_vol, d=5)

    # 第二部分：开盘价/VWAP相关性排名与短期价格累积变化
    # 1. 计算ts_corr(open, vwap, 15)
    corr_open_vwap = ts_corr(data['open'], data['vwap'], d=15)

    # 2. 计算ts_corr(open, vwap, 15)的排名
    rank_corr_open_vwap = rank(corr_open_vwap)

    # 3. 计算ts_delta(close, 3)
    delta_close_3 = ts_delta(data['close'], d=3)

    # 4. 计算ts_sum(delta_close_3, 5)
    sum_delta_close = ts_sum(delta_close_3, d=5)

    # 5. 将第二部分的两个子成分相乘
    second_part = multiply(rank_corr_open_vwap, sum_delta_close)

    # 最终因子值：第一部分减去第二部分
    factor = subtract(first_part, second_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
