import inspect
import numpy as np
from operators import ts_rank, ts_std_dev, ts_delta, ts_decay_linear, add, multiply, divide, rank, ts_delay

def factor_0130(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_rank(ts_std_dev(returns, 3) / ts_std_dev(returns, 10), 5), -1), ts_delay(ts_rank(ts_decay_linear(ts_delta(add(multiply(close, 0.6), multiply(vwap, 0.4)), 2), 3), 10), 1)))
    中文描述: VolatileMomentumReversal因子旨在捕捉短期波动率的相对变化与滞后动量信号的结合效应。该因子由两部分组成：第一部分衡量短期收益率波动率与长期收益率波动率的比值，并对其进行时间序列排名后取负，旨在识别波动率收敛或即将反转的股票；第二部分旨在捕捉近期价格和成交量加权平均价的动量，并对其时间序列排名后进一步滞后，以避免短期反转效应，并捕捉更稳定的动量。最后将两部分加权合并后进行全局排序。高因子值可能预示着股票在波动率趋于平静的同时，具有持续或即将启动的动量，适用于趋势跟踪和反转结合的策略，也可作为机器学习模型的输入特征。
    
    改进说明:
    针对上次IC均值不足的问题，本次创新因子在以下几个方面进行了改进：
    1. 引入ts_rank替代了简单的rank进行波动率比值的排序，更关注时间序列上的相对变化而非截面排名，可能有助于发现更稳定的反转信号。
    2. 对于价格动量部分，改用ts_rank(..., 10)而非简单的rank，并加入了ts_delay(..., 1)进行滞后处理。这是为了规避短期反转效应（参考研究材料中“动量因子滞后执行后能规避短期的反转效应”），使因子能更好地捕捉持续的动量，尤其是在短期反转效应明显的A股市场。
    3. 整体结构仍为两部分加和后进行最终的全局rank，保留了对两种不同市场信号的综合考量。
    """
    # 1. 计算短期收益率标准差 (3日)
    std_dev_returns_3 = ts_std_dev(data['returns'], d=3)

    # 2. 计算长期收益率标准差 (10日)
    std_dev_returns_10 = ts_std_dev(data['returns'], d=10)

    # 3. 计算波动率比值
    volatility_ratio = divide(std_dev_returns_3, std_dev_returns_10)

    # 4. 对波动率比值进行时间序列排名 (5日窗口) 并取负
    ts_rank_volatility_ratio = ts_rank(volatility_ratio, d=5)
    volatility_signal = multiply(ts_rank_volatility_ratio, -1)

    # 5. 计算加权价格 (close * 0.6 + vwap * 0.4)
    weighted_price = add(multiply(data['close'], 0.6), multiply(data['vwap'], 0.4))

    # 6. 计算加权价格的2日差分
    delta_weighted_price = ts_delta(weighted_price, d=2)

    # 7. 对差分结果进行3日线性衰减加权
    decay_delta_weighted_price = ts_decay_linear(delta_weighted_price, d=3)

    # 8. 对衰减加权值进行时间序列排名 (10日窗口)
    ts_rank_decay_price = ts_rank(decay_delta_weighted_price, d=10)

    # 9. 对排名结果进行1日滞后处理
    lagged_momentum_signal = ts_delay(ts_rank_decay_price, d=1)

    # 10. 将两个信号相加
    combined_signal = add(volatility_signal, lagged_momentum_signal)

    # 11. 对总和进行全局排序，得到最终因子值
    factor = rank(combined_signal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
