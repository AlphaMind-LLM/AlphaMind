import inspect
import numpy as np
from operators import rank, divide, multiply, subtract, ts_decay_linear, ts_rank, s_log_1p, ts_std_dev, add, ts_delta, ts_corr, ts_max

def factor_0318(data, **kwargs):
    d1 = kwargs.get('d1', 10)
    d2 = kwargs.get('d2', 7)
    d3 = kwargs.get('d3', 8)
    d4 = kwargs.get('d4', 1)
    d5 = kwargs.get('d5', 5)
    d6 = kwargs.get('d6', 6)

    # 第一部分：衰减式价格动量与量价波动率比率的差异
    # 1. 衰减式价格动量捕捉: ts_decay_linear(rank(close), d1)
    rank_close = rank(data['close'])
    decay_rank_close = ts_decay_linear(rank_close, d=d1)

    # 2. 量价波动率比率优化: ts_rank(divide(s_log_1p(volume), add(ts_std_dev(vwap, d2), 1e-6)), d3)
    log_volume = s_log_1p(data['vol'])
    vwap_std_dev = ts_std_dev(data['vwap'], d=d2)
    safe_vwap_std_dev = add(vwap_std_dev, 1e-6) # 确保分母不为零，避免NaN/Inf
    volume_volatility_ratio = divide(log_volume, safe_vwap_std_dev)
    ts_rank_volume_volatility = ts_rank(volume_volatility_ratio, d=d3)

    # 两者相减得到第一部分
    term1 = subtract(decay_rank_close, ts_rank_volume_volatility)

    # 第二部分：高点变化自我相关性
    # ts_corr(ts_delta(high, d4), ts_delta(high, d5), d6)
    delta_high_d4 = ts_delta(data['high'], d=d4)
    delta_high_d5 = ts_delta(data['high'], d=d5)
    high_change_autocorr = ts_corr(delta_high_d4, delta_high_d5, d=d6)

    # 最终因子表达式是两部分的乘积
    factor = multiply(term1, high_change_autocorr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()