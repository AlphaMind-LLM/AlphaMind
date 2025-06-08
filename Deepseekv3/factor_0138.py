import inspect
from Deepseekv3.operators import ts_rank, ts_corr, ts_decay_linear, ts_delta, ts_min, signed_power, multiply, subtract

def factor_0138(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_corr(ts_decay_linear(vwap, 15), ts_decay_linear(vol, 15), 15), 10)) - (ts_delta(close, 1) * signed_power(vwap - ts_min(vwap, 20), 2))
    中文描述: 该因子结合了成交量加权平均价(vwap)和成交量的线性衰减相关性排名，并融入了基于vwap相对于其近期最低价的二次价格偏离信息，以及当日收盘价变化。其目的是捕捉多维度的量价关系和价格动量，识别市场情绪和趋势的复杂变化。
    参数解释:
    - `vwap`: 成交量加权平均价
    - `vol`: 成交量
    - `close`: 收盘价
    - `ts_decay_linear(s, d)`: 计算序列s在过去d天内的线性衰减值，近期权重更高。
    - `ts_corr(s1, s2, d)`: 计算s1和s2在过去d天内的相关性。
    - `ts_rank(s, d)`: 计算序列s在过去d天内的排名。
    - `ts_delta(s, d)`: 计算序列s在d个周期前的差值。
    - `ts_min(s, d)`: 计算序列s在过去d天内的最小值。
    - `signed_power(x, y)`: 计算x的y次方，结果保留x的符号。
    应用场景：
    1. 捕捉复杂的量价共振：因子值极小（负值极端）时，可能预示着量价齐升或齐跌的强劲动量，可作为入场或加仓信号。
    2. 识别反转信号：因子值极大（正值极端）时，可能预示着量价背离或趋势衰竭，且价格波动剧烈，可作为出场或反向操作信号。
    3. 作为综合性市场情绪指标：结合量价和价格动量，评估市场情绪和交易行为的综合状态。
    """

    # 1. 计算 ts_decay_linear(vwap, 15) 和 ts_decay_linear(vol, 15)
    decayed_vwap = ts_decay_linear(data['vwap'], d=15)
    decayed_vol = ts_decay_linear(data['vol'], d=15)

    # 2. 计算 ts_corr(decayed_vwap, decayed_vol, 15)
    corr_decayed_vwap_vol = ts_corr(decayed_vwap, decayed_vol, d=15)

    # 3. 计算 -1 * ts_rank(corr_decayed_vwap_vol, 10)
    term1 = multiply(-1, ts_rank(corr_decayed_vwap_vol, d=10))

    # 4. 计算 ts_min(vwap, 20)
    min_vwap = ts_min(data['vwap'], d=20)

    # 5. 计算 (vwap - min_vwap)
    vwap_diff_min = subtract(data['vwap'], min_vwap)

    # 6. 计算 signed_power(vwap_diff_min, 2)
    signed_pow_vwap_diff = signed_power(vwap_diff_min, 2)

    # 7. 计算 ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)

    # 8. 计算 (delta_close * signed_pow_vwap_diff)
    term2 = multiply(delta_close, signed_pow_vwap_diff)

    # 9. 最终因子表达式: term1 - term2
    factor = subtract(term1, term2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
