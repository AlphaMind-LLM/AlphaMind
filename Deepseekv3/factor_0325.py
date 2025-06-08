import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_corr, ts_std_dev, add, divide, multiply, ts_scale

def factor_0325(data, **kwargs):
    """
    数学表达式: ts_scale(multiply(ts_corr(rank(add(high, low)), rank(vol), 10), divide(ts_std_dev(close, 5), ts_std_dev(open, 5))))
    中文描述: 这个因子旨在捕捉价格波动与成交量排序之间的相关性，并结合近期收盘价和开盘价的波动率比率进行加权。首先，计算过去10天内，每日最高价和最低价的均值排名与成交量排名之间的相关系数。这个部分借鉴了factor_0015和factor_0073中对排名和相关性的使用。然后，计算过去5天收盘价的标准差与过去5天开盘价的标准差之比，这个比率反映了当日市场主要交易时段的价格波动相对于开盘瞬间的价格波动强度。最后，将这两部分相乘，并通过ts_scale函数将结果标准化到0到1之间。该因子可能反映了在特定波动环境下，价格与成交量协同作用的强度。当因子值较高时，可能表明市场价格波动与成交量排名表现出强烈的同步或逆向关系，且收盘价波动率显著高于开盘价波动率，预示着市场情绪的剧烈变化或某种趋势的形成。该因子可应用于趋势跟踪、反转策略，或作为市场情绪指标，识别超买超卖状态，以及捕捉特定时间段内市场结构的变化。
    因子应用场景：
    1. 趋势跟踪：当因子值较高时，可能预示着强劲的趋势信号。
    2. 反转策略：异常高或低的因子值可能暗示市场即将发生反转。
    3. 市场情绪指标：反映市场价格波动和成交量行为的综合情绪。
    4. 异动识别：用于识别价格成交量配合模式的异常变化。
    """
    # 1. 计算 (high + low)
    high_low_sum = add(data['high'], data['low'])

    # 2. 计算 rank(high + low)
    rank_high_low = rank(high_low_sum, rate=2)
    del high_low_sum

    # 3. 计算 rank(vol)
    rank_vol = rank(data['vol'], rate=2)

    # 4. 计算 ts_corr(rank(high + low), rank(vol), 10)
    corr_rank_price_vol = ts_corr(rank_high_low, rank_vol, d=10)
    del rank_high_low
    del rank_vol

    # 5. 计算 ts_std_dev(close, 5)
    std_dev_close = ts_std_dev(data['close'], d=5)

    # 6. 计算 ts_std_dev(open, 5)
    std_dev_open = ts_std_dev(data['open'], d=5)

    # 7. 计算 divide(ts_std_dev(close, 5), ts_std_dev(open, 5))
    volatility_ratio = divide(std_dev_close, std_dev_open)
    del std_dev_close
    del std_dev_open

    # 8. 计算 multiply(ts_corr(rank(add(high, low)), rank(vol), 10), divide(ts_std_dev(close, 5), ts_std_dev(open, 5)))
    product_expression = multiply(corr_rank_price_vol, volatility_ratio)
    del corr_rank_price_vol
    del volatility_ratio

    # 9. 计算 ts_scale(...) 进行标准化
    factor = ts_scale(product_expression)
    del product_expression

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
