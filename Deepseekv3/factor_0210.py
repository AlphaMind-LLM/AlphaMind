import inspect
import numpy as np
from Deepseekv3.operators import ts_min, ts_max, subtract, divide, multiply, ts_product, rank, ts_delta, ts_corr, ts_delay, ts_std_dev, ts_scale, add

def factor_0210(data, **kwargs):
    """
    数学表达式: (-1 * ts_delta(rank(multiply(divide(subtract(close, ts_min(low, 5)), subtract(ts_max(high, 5), ts_min(low, 5))), ts_product(vwap, 3))), 7)) + (rank(ts_corr(returns, ts_delay(vol, 1), 10)) * ts_scale(ts_std_dev(close, 8), 5))
    中文描述: 该因子旨在捕捉价格波动率驱动的短期动量反转和量价关系。它首先计算过去5天高低点区间内收盘价的相对位置，并乘以过去3天VWAP的乘积，对结果进行排序后计算其7日时间序列差值并取反，以捕捉由价格波动压力导致的短期反转信号。同时，该因子引入了股票当日收益率与前一日成交量的10日相关性，反映市场对前期交易活动的反应，并结合了收盘价8日标准差的5日标准化结果，以衡量市场波动性和趋势的健康度。通过以上组合，该因子旨在识别那些在短期价格波动中可能出现反转，且在量价关系和波动率上呈现特定模式的股票。参数d=7用于计算动量反转信号的时间跨度，d=5用于计算高低点区间和标准化波动率，d=3用于计算VWAP的乘积，d=10用于计算收益率与滞后成交量相关性，d=8用于计算收盘价标准差。
    """

    # Factor Part 1: Volatility-driven Momentum Reversal
    # Calculate past 5-day min low and max high
    min_low_5 = ts_min(data['low'], d=5)
    max_high_5 = ts_max(data['high'], d=5)

    # Calculate (close - ts_min(low, 5)) / (ts_max(high, 5) - ts_min(low, 5))
    # Ensure denominator is not zero to avoid division by zero errors
    denominator_1 = subtract(max_high_5, min_low_5)
    # Handle potential division by zero by replacing 0 with NaN or a small number
    denominator_1 = denominator_1.replace(0, np.nan) 
    relative_close_pos = divide(subtract(data['close'], min_low_5), denominator_1)

    # Calculate ts_product(vwap, 3)
    vwap_product_3 = ts_product(data['vwap'], d=3)

    # Calculate (relative_close_pos * vwap_product_3)
    weighted_pos = multiply(relative_close_pos, vwap_product_3)

    # Rank the weighted position
    ranked_weighted_pos = rank(weighted_pos)

    # Calculate -1 * ts_delta(ranked_weighted_pos, 7)
    part1 = multiply(-1, ts_delta(ranked_weighted_pos, d=7))

    # Factor Part 2: Returns-Volume Correlation & Volatility Trend
    # Calculate ts_delay(vol, 1)
    delayed_vol = ts_delay(data['vol'], d=1)

    # Calculate ts_corr(returns, delayed_vol, 10)
    corr_returns_vol = ts_corr(data['returns'], delayed_vol, d=10)

    # Rank the correlation
    ranked_corr = rank(corr_returns_vol)

    # Calculate ts_std_dev(close, 8)
    std_dev_close_8 = ts_std_dev(data['close'], d=8)

    # Calculate ts_scale(ts_std_dev(close, 8), 5)
    scaled_std_dev = ts_scale(std_dev_close_8, d=5)

    # Calculate (ranked_corr * scaled_std_dev)
    part2 = multiply(ranked_corr, scaled_std_dev)

    # Combine both parts
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
