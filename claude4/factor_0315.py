import inspect
import numpy as np
from operators import ts_decay_linear, ts_corr, ts_std_dev, ts_delay, ts_rank, ts_delta, add, multiply, rank

def factor_0315(data, **kwargs):
    """
    数学表达式: rank(add(ts_decay_linear(ts_corr(returns, ts_std_dev(returns, 20), 10), 5), multiply(ts_delay(ts_rank(ts_decay_linear(ts_delta(vwap, 5), 10), 15), 1), -1)))
    中文描述: VolCorrReversalMomentum因子结合了波动率与收益率的相关性以及滞后的成交量加权平均价动量信号来捕捉潜在的反转机会。该因子由两部分组成：第一部分衡量收益率与长期波动率之间的相关性，并进行线性衰减处理，旨在识别波动率与收益率出现背离的股票；第二部分则通过计算成交量加权平均价的短期变化率，对其进行线性衰减和时间序列排名，并进行滞后处理后取负，以捕捉短期超买/超卖后的反转动能。最终将两部分加权合并后进行全局排序。高因子值可能预示着股票在收益率与波动率关系出现异常的同时，短期价格动量出现减弱或反转迹象，适用于结合动量反转和波动率异常的策略，也可作为机器学习模型的输入特征。
    参数:
    returns: 收益率
    vwap: 成交量加权平均价
    close: 收盘价
    """

    # 第一部分：收益率与长期波动率相关性信号
    # 1. 计算20日收益率标准差 (长期波动率)
    long_term_std_dev_returns = ts_std_dev(data['returns'], d=20)

    # 2. 计算收益率与长期波动率的10日相关性
    corr_returns_std_dev = ts_corr(data['returns'], long_term_std_dev_returns, d=10)

    # 3. 对相关性进行5日线性衰减
    decayed_corr_signal = ts_decay_linear(corr_returns_std_dev, d=5)

    # 第二部分：滞后VWAP反转动量信号
    # 1. 计算VWAP的5日差分
    delta_vwap_5 = ts_delta(data['vwap'], d=5)

    # 2. 对差分进行10日线性衰减
    decayed_delta_vwap = ts_decay_linear(delta_vwap_5, d=10)

    # 3. 对衰减后的差分进行15日时间序列排名
    ts_rank_decayed_delta_vwap = ts_rank(decayed_delta_vwap, d=15)

    # 4. 对排名结果进行1日滞后处理并取负，捕捉反转信号
    lagged_reversal_momentum_signal = multiply(ts_delay(ts_rank_decayed_delta_vwap, d=1), -1)

    # 组合两个信号
    combined_signal = add(decayed_corr_signal, lagged_reversal_momentum_signal)

    # 对总和进行全局排序，得到最终因子值
    factor = rank(combined_signal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
