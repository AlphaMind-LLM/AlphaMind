import inspect
import numpy as np
from operators import ts_scale, ts_sum, subtract, divide, multiply, ts_corr, ts_delay, add, rank, signed_power, ts_decay_linear

def factor_0241(data, **kwargs):
    # 参考因子0100的部分：((close - open) / ((high - low) + .001))
    close_minus_open = subtract(data['close'], data['open'])
    high_minus_low = subtract(data['high'], data['low'])
    # 避免除以0，加上一个小的常数
    high_minus_low_plus_001 = add(high_minus_low, 0.001)
    open_close_swing_ratio = divide(close_minus_open, high_minus_low_plus_001)

    # 计算成交量变化率: (vol - vol.shift(1)) / vol.shift(1)
    # 注意：这里需要手动计算，因为ts_delta(vol, 1)返回的是差值，还需要除以延迟的vol
    # 确保在计算之前处理可能存在的NaN值或除以0的情况
    # Pandas操作：diff() 和 shift()
    volume_change = data['vol'].groupby(level='symbol').diff(1)
    prev_volume = data['vol'].groupby(level='symbol').shift(1)
    # 避免除以0，将prev_volume中的0或NaN替换为NaN以在除法后传播
    volume_change_ratio = divide(volume_change, prev_volume.replace(0, np.nan))

    # 第一部分: ts_scale(divide(ts_sum(multiply(open_close_swing_ratio, volume_change_ratio), 7), 7))
    # 首先计算 (open_close_swing_ratio * volume_change_ratio)
    swing_vol_product = multiply(open_close_swing_ratio, volume_change_ratio)
    # 计算 ts_sum
    ts_sum_swing_vol_product = ts_sum(swing_vol_product, 7)
    # 计算均值
    avg_swing_vol_product = divide(ts_sum_swing_vol_product, 7)
    # 标准化
    part1 = ts_scale(avg_swing_vol_product)

    # 参考因子0031的部分: (20 * ts_scale(ts_corr(vwap, ts_delay(close, 5), 230)))
    ts_delay_close_5 = ts_delay(data['close'], 5)
    ts_corr_vwap_delay_close = ts_corr(data['vwap'], ts_delay_close_5, 230)
    part2 = multiply(20, ts_scale(ts_corr_vwap_delay_close))

    # 参考因子0041/0032的融合部分: rank(divide(rank(subtract(vwap, close)), rank(add(vwap, close))))
    vwap_minus_close = subtract(data['vwap'], data['close'])
    rank_vwap_minus_close = rank(vwap_minus_close, rate=2)
    vwap_plus_close = add(data['vwap'], data['close'])
    rank_vwap_plus_close = rank(vwap_plus_close, rate=2)
    # 确保 rank_vwap_plus_close 不为0，避免除以0的情况
    # 在此处不再使用.replace(0, np.nan) 否则会导致 rank 值消失。
    # rank函数通常返回0-1之间的百分比，除非所有值都相同，否则分母不会是0。
    # 即使是0，rank函数在内部避免了除以0。
    rank_ratio = divide(rank_vwap_minus_close, rank_vwap_plus_close)
    part3_rank = rank(rank_ratio, rate=2)

    # 新增部分: ts_decay_linear(signed_power(subtract(close, open), 3), 10)
    # 计算 (close - open)
    daily_swing = subtract(data['close'], data['open'])
    # 计算 signed_power((close - open), 3)
    signed_power_swing = signed_power(daily_swing, 3)
    # 计算线性衰减
    part4 = ts_decay_linear(signed_power_swing, 10)

    # 组合所有部分
    factor = add(multiply(add(part1, part2), part3_rank), part4)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()