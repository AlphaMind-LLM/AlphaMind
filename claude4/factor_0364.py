import inspect
from operators import *
import numpy as np

def factor_0364(data, **kwargs):
    d_decay1 = kwargs.get('d_decay1', 8)  # 线性衰减周期，参考 factor_0087
    d_tsrank1 = kwargs.get('d_tsrank1', 5) # 时间序列排名周期
    d_delta_vol = kwargs.get('d_delta_vol', 2) # 成交量变化率周期
    d_delta_amount = kwargs.get('d_delta_amount', 2) # 成交额变化率周期
    d_max_period = kwargs.get('d_max_period', 7)  # 最高价周期
    d_min_period = kwargs.get('d_min_period', 7)  # 最低价周期
    d_std_period = kwargs.get('d_std_period', 14) # 标准差周期

    # Factor Part 1: 量价衰减趋势与动量
    # 计算 (rank(close) - rank(open))
    rank_close_minus_rank_open = subtract(rank(data['close'], rate=2), rank(data['open'], rate=2))

    # 计算 ts_decay_linear(rank_close_minus_rank_open, d_decay1)
    decayed_price_trend = ts_decay_linear(rank_close_minus_rank_open, d=d_decay1)

    # 计算 ts_rank(decayed_price_trend, d_tsrank1)
    ts_rank_decayed_price_trend = ts_rank(decayed_price_trend, d=d_tsrank1)

    # 计算 ts_delta(vol, d_delta_vol)
    delta_vol = ts_delta(data['vol'], d=d_delta_vol)
    # 计算 rank(ts_delta(vol, d_delta_vol))
    rank_delta_vol = rank(delta_vol, rate=2)

    # 计算 ts_delta(amount, d_delta_amount)
    delta_amount = ts_delta(data['amount'], d=d_delta_amount)
    # 计算 rank(ts_delta(amount, d_delta_amount))
    rank_delta_amount = rank(delta_amount, rate=2)

    # 计算 (rank(ts_delta(vol, d_delta_vol)) + rank(ts_delta(amount, d_delta_amount)))
    sum_rank_deltas = add(rank_delta_vol, rank_delta_amount)

    # 第一部分: ts_rank(ts_decay_linear(rank(close) - rank(open)), d_decay1) * (rank(ts_delta(vol)) + rank(ts_delta(amount)))
    factor_part1 = multiply(ts_rank_decayed_price_trend, sum_rank_deltas)

    # Factor Part 2: 相对波动效率
    # 计算 ts_max(high, d_max_period)
    max_high = ts_max(data['high'], d=d_max_period)

    # 计算 ts_min(low, d_min_period)
    min_low = ts_min(data['low'], d=d_min_period)

    # 计算 (ts_max(high, d_max_period) - ts_min(low, d_min_period))
    high_low_range = subtract(max_high, min_low)
    # 避免除数为零或过小，使用0.001作为平滑项
    std_dev_close = add(ts_std_dev(data['close'], d=d_std_period), 0.001)

    # 第二部分: (ts_max(high, d_max_period) - ts_min(low, d_min_period)) / ts_std_dev(close, d_std_period)
    factor_part2 = divide(high_low_range, std_dev_close)

    # Combine the two parts by addition
    factor = add(factor_part1, factor_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
