import inspect
import numpy as np
from operators import rank, ts_corr, ts_delay, ts_decay_linear, sign, ts_std_dev, subtract, add, divide, multiply

def factor_0108(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(returns, ts_delay(vol, 1), 10)) * (1.0 - rank(ts_decay_linear(sign(returns), 5)))) / (ts_decay_linear(ts_std_dev(vwap, 20), 10) + 1e-6)
    中文描述: 本因子旨在捕捉短期价格动量反转与成交量、波动率之间的复杂关系。因子首先计算当前收益率与前一日成交量的10日相关系数，并对其进行排序，以识别价格波动与前日成交量滞后效应的关系。接着，结合过去5天经过线性衰减加权的收益率方向的排名，并用1减去其排名，以捕获趋势衰竭或反转的信号，其中衰减加权旨在强调近期趋势的重要性。最后，将上述两部分相乘，并由过去20天vwap标准差的线性衰减值（再经过10天衰减加权）进行标准化，以对市场波动性进行调整，分母中加1e-6避免除零。该因子综合考虑了价格动量、成交量滞后效应、趋势衰减和市场波动性，旨在识别更稳健的短期动量反转机会。高因子值可能预示着短期下跌趋势即将结束，或上涨趋势可能面临阻力，提供潜在的买入或卖出信号。其创新性在于引入了延迟成交量与当前收益的关系，并用VWAP的衰减波动率进行标准化，以更精细地捕捉量价互动中的反转信号。
    """
    # 1. 计算 ts_corr(returns, ts_delay(vol, 1), 10)
    #   - `returns` 为当前收益率 (close - pre_close) / pre_close
    #   - `ts_delay(vol, 1)` 为前一日成交量
    delay_vol_1 = ts_delay(data['vol'], 1)
    corr_ret_delay_vol = ts_corr(data['returns'], delay_vol_1, 10)

    # 2. 对相关系数进行排序: rank(ts_corr(returns, ts_delay(vol, 1), 10))
    rank_corr = rank(corr_ret_delay_vol)

    # 3. 计算 sign(returns)
    sign_returns = sign(data['returns'])

    # 4. 计算 ts_decay_linear(sign(returns), 5)
    decay_linear_sign_returns = ts_decay_linear(sign_returns, 5)

    # 5. 对线性衰减值进行排序: rank(ts_decay_linear(sign(returns), 5))
    rank_decay_linear_sign_returns = rank(decay_linear_sign_returns)

    # 6. 计算 (1.0 - rank(ts_decay_linear(sign(returns), 5)))
    trend_reversal_signal = subtract(1.0, rank_decay_linear_sign_returns)

    # 7. 分子部分相乘: rank_corr * trend_reversal_signal
    numerator = multiply(rank_corr, trend_reversal_signal)

    # 8. 计算 ts_std_dev(vwap, 20)
    std_dev_vwap_20 = ts_std_dev(data['vwap'], 20)

    # 9. 计算 ts_decay_linear(ts_std_dev(vwap, 20), 10)
    decay_linear_std_dev_vwap = ts_decay_linear(std_dev_vwap_20, 10)

    # 10. 分母部分: (ts_decay_linear(ts_std_dev(vwap, 20), 10) + 1e-6)
    denominator = add(decay_linear_std_dev_vwap, 1e-6)

    # 11. 最终因子计算
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()