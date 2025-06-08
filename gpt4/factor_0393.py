import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, signed_power, subtract, add, ts_arg_max, ts_std_dev, multiply

def factor_0393(data, **kwargs):
    # 第一部分 (Momentum-Volume Synergy):
    # 1. 计算收盘价1日变化量
    delta_close_1 = ts_delta(data['close'], d=1)

    # 2. 对成交量进行5日时间序列排名
    ts_rank_vol_5 = ts_rank(data['vol'], d=5)

    # 3. 计算价格变化量与成交量排名之间的10日相关性
    corr_momentum_volume = ts_corr(delta_close_1, ts_rank_vol_5, d=10)

    # 4. 对相关性进行10日线性衰减
    decayed_corr = ts_decay_linear(corr_momentum_volume, d=10)

    # 5. 对衰减后的结果进行横截面排名
    part1_rank = rank(decayed_corr)

    # 第二部分 (Optimized Reversal-Volatility Glimpse):
    # 1. 找到过去20天最高价和最低价最大值出现的相对位置，并加和
    ts_arg_max_high_20 = ts_arg_max(data['high'], d=20)
    ts_arg_max_low_20 = ts_arg_max(data['low'], d=20)
    combined_arg_max = add(ts_arg_max_high_20, ts_arg_max_low_20)

    # 2. 计算组合位置信息在过去5天的变化量
    delta_combined_arg_max_5 = ts_delta(combined_arg_max, d=5)

    # 3. 对变化量进行有符号幂次处理 (0.5次方)
    signed_power_delta_max_idx = signed_power(delta_combined_arg_max_5, 0.5)

    # 4. 对处理后的进行15日时间序列排名
    part2_ts_rank = ts_rank(signed_power_delta_max_idx, d=15)

    # 第三部分 (Close Price Volatility Strength Ranking):
    # 1. 计算过去15天收盘价的标准差
    std_dev_close_15 = ts_std_dev(data['close'], d=15)

    # 2. 对标准差进行横截面排名
    part3_rank_std_dev = rank(std_dev_close_15)

    # 最终因子： (第一部分 - 第二部分) * 第三部分
    factor = multiply(subtract(part1_rank, part2_ts_rank), part3_rank_std_dev)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()