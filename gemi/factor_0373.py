import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_std_dev, add, subtract, multiply, divide, ts_rank, ts_delta, adv

def factor_0373(data, **kwargs):
    adv100 = adv(data['amount'], d=100)

    # 1. VWAP强度与流动性冲击协同衰减 (左侧)
    ts_rank_vwap_25 = ts_rank(data['vwap'], d=25)
    ts_delta_adv100_5 = ts_delta(adv100, d=5)
    corr_vwap_adv_delta = ts_corr(ts_rank_vwap_25, ts_delta_adv100_5, d=45)
    left_side = ts_decay_linear(corr_vwap_adv_delta, d=15)

    # 2. 归一化日内波动率标准差 (右侧)
    normalized_daily_range = divide(add(data['high'], data['low']), data['vwap'])
    right_side = ts_std_dev(normalized_daily_range, d=10)

    # 最终组合
    factor = rank(subtract(left_side, right_side))
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()