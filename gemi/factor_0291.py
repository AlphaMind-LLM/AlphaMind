import inspect
import numpy as np
from operators import rank, ts_delta, ts_std_dev, divide, multiply, ts_decay_linear, adv, subtract, ts_max, ts_corr

def factor_0291(data, **kwargs):
    # 1. 计算过去5天收盘价的负向变化并进行排序
    # -1 * ts_delta(close, 5)
    negative_close_delta = multiply(-1, ts_delta(data['close'], d=5))
    # rank(negative_close_delta)
    rank_negative_close_delta = rank(negative_close_delta)

    # 2. 计算过去20天平均成交量，并进行10天线性衰减加权
    adv20 = adv(data['vol'], d=20)
    decayed_adv20 = ts_decay_linear(adv20, d=10)

    # 3. 计算成交量与衰减平均成交量的比率
    volume_ratio = divide(data['vol'], decayed_adv20)

    # 4. 计算成交量比率在过去10天的标准差并排序
    std_dev_volume_ratio = ts_std_dev(volume_ratio, d=10)
    rank_std_dev_volume_ratio = rank(std_dev_volume_ratio)

    # 5. 将价格下跌动量排序和成交量异动排序相乘
    momentum_volume_interaction = multiply(rank_negative_close_delta, rank_std_dev_volume_ratio)

    # 6. 计算收盘价与VWAP在过去10天内的相关系数
    corr_close_vwap = ts_corr(data['close'], data['vwap'], d=10)

    # 7. 计算相关系数在过去5天内的最大值
    max_corr_close_vwap = ts_max(corr_close_vwap, d=5)

    # 8. 最终因子 = (价格下跌动量*成交量异动) - 最大相关系数
    factor = subtract(momentum_volume_interaction, max_corr_close_vwap)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
