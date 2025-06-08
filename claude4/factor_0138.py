import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, adv, ts_scale, subtract, inverse, ts_std_dev, add, multiply

def factor_0138(data, **kwargs):
    """
    数学表达式: ((rank(ts_corr(substract(close, vwap), adv(vol, d1), d2)) * ts_scale(ts_delta(vol, d3), d4)) + (rank(ts_delta(high, d5)) * inverse(rank(ts_std_dev(close, d6)))))
    中文描述: 该因子旨在捕捉价格偏离均值和成交量变化之间的协同效应，并通过高低价变化的排序来修正。它由两部分组成。第一部分：计算收盘价与成交量加权平均价的差值与过去d1天平均成交额在过去d2天的相关性排名，并乘以过去d3天成交量变化的d4天标准化值。这部分旨在捕捉成交量的异常变化是否能解释价格偏离均值的情况。第二部分：计算过去d5天最高价变化的排名，并乘以收盘价过去d6天标准差的排名的倒数。这部分引入了价格波动性和短期趋势的影响，标准差的倒数旨在惩罚高波动性。当因子值为正时，可能表明价格偏离均值伴随有效的成交量支撑和相对稳定的短期趋势，而负值可能指示量价背离或高波动性。该因子可应用于识别相对稳定的趋势、捕捉“聪明资金”在价格偏离时的行动以及进行趋势反转的预测。具体参数：d1（adv的周期）=20, d2（ts_corr的周期）=10, d3（ts_delta的周期）=5, d4（ts_scale的周期）=15, d5（ts_delta的周期）=3, d6（ts_std_dev的周期）=7。
    """
    d1 = 20  # adv的周期
    d2 = 10  # ts_corr的周期
    d3 = 5   # ts_delta的周期 (for vol)
    d4 = 15  # ts_scale的周期
    d5 = 3   # ts_delta的周期 (for high)
    d6 = 7   # ts_std_dev的周期

    # Factor Part 1
    # Calculation: substract(close, vwap)
    close_vwap_diff = subtract(data['close'], data['vwap'])

    # Calculation: adv(vol, d1)
    adv_vol = adv(data['vol'], d=d1)

    # Calculation: ts_corr(substract(close, vwap), adv(vol, d1), d2)
    corr_val = ts_corr(close_vwap_diff, adv_vol, d=d2)

    # Calculation: rank(ts_corr(...))
    rank_corr = rank(corr_val, rate=2)

    # Calculation: ts_delta(vol, d3)
    delta_vol = ts_delta(data['vol'], d=d3)

    # Calculation: ts_scale(ts_delta(vol, d3), d4)
    scale_delta_vol = ts_scale(delta_vol, d=d4)

    # Part 1: rank(ts_corr(...)) * ts_scale(ts_delta(vol, d3), d4)
    factor_part1 = multiply(rank_corr, scale_delta_vol)

    # Factor Part 2
    # Calculation: ts_delta(high, d5)
    delta_high = ts_delta(data['high'], d=d5)

    # Calculation: rank(ts_delta(high, d5))
    rank_delta_high = rank(delta_high, rate=2)

    # Calculation: ts_std_dev(close, d6)
    std_dev_close = ts_std_dev(data['close'], d=d6)

    # Calculation: rank(ts_std_dev(close, d6))
    rank_std_dev_close = rank(std_dev_close, rate=2)

    # Calculation: inverse(rank(ts_std_dev(close, d6)))
    inverse_rank_std_dev_close = inverse(rank_std_dev_close)

    # Part 2: rank(ts_delta(high, d5)) * inverse(rank(ts_std_dev(close, d6)))
    factor_part2 = multiply(rank_delta_high, inverse_rank_std_dev_close)

    # Combine the two parts
    factor = add(factor_part1, factor_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()