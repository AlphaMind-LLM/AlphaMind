import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_corr, ts_delay, multiply, ts_sum, signed_power, ts_delta, ts_decay_linear, abs, divide

def factor_0323(data, **kwargs):
    """
    数学表达式: multiply(rank(ts_corr(returns, ts_delay(returns, 1), d_ret_corr)), divide(ts_sum(signed_power(ts_delta(vwap, 1), 3), d_skew_sum), ts_decay_linear(abs(ts_delta(turnover_ratio, 1)), d_decay_tr)))
    中文描述: 该因子旨在捕捉价格动量的持续性与资金流动性波动偏度之间的复杂关系。1. **动量稳定性**：通过计算当期收益率与滞后一日收益率在 d_ret_corr 周期内的相关性，并进行排序。这反映了短期价格趋势的持续性，而非仅仅方向，避免了单纯动量因子可能捕捉的伪趋势。2. **资金流动性波动偏度**：分子部分计算了 VWAP 日变化的立方和（而非平方和），这引入了对价格波动“偏度”的考量，即大涨或大跌对成交量加权平均价的影响程度，而非仅仅波动幅度。立方项可以放大极端价格变动的影响，特别是与研究资料中提到的“聪明换手率”相呼应，极端波动往往伴随知情交易。分母部分则使用换手率日变化的绝对值在 d_decay_tr 周期内的线性衰减，这旨在衡量市场参与者交易意愿的强度和持续性，衰减函数可以赋予近期数据更高的权重。将VWAP波动偏度与衰减后的换手率变化相除，旨在构建一个能反映在价格极端变动时，是否有稳定且高质量的资金参与的指标。最后，将动量稳定性与资金流动性波动偏度这两个部分的计算结果进行相乘。较高的因子值可能预示着明确且持续的价格动量，以及在价格剧烈波动时有“知情”资金的健康参与，这可能指向趋势的延续或高质量的反转信号。较低的因子值可能预示着动量不稳定或资金活跃度质量不佳。该因子融合了 factor_0093 对价格相对于低点的强度捕捉、factor_0055 对收益率和市值效应的捕捉、factor_0109 对短期动量和“聪明换手率”的创新性处理，以及 factor_0044 对量价关系和趋势相关性的综合影响。它特别创新性地引入了VWAP变化的立方和来捕捉波动偏度，同时结合衰减换手率来评估资金的“聪明性”。应用场景包括：1. **高阶趋势识别**：识别具有稳定动量且伴随健康大额交易的股票，适用于趋势跟踪策略。2. **反转信号过滤**：当因子值处于极端时，结合其他指标判断是趋势强化还是反转。3. **市场情绪量化**：通过对VWAP波动偏度和换手率衰减的结合，捕捉市场中深层次的交易行为和情绪。参数：d_ret_corr (收益率相关性周期), d_skew_sum (VWAP波动偏度求和周期), d_decay_tr (换手率衰减周期)。
    """

    # 参数定义
    d_ret_corr = kwargs.get('d_ret_corr', 10)  # 收益率相关性周期，参考factor_0093、factor_0044对相关性周期的使用
    d_skew_sum = kwargs.get('d_skew_sum', 20)  # VWAP 波动偏度求和周期，参考factor_0109中对波动率周期的使用
    d_decay_tr = kwargs.get('d_decay_tr', 5)   # 换手率衰减周期，参考factor_0109中对衰减周期的使用

    # 1. 计算动量稳定性部分：rank(ts_corr(returns, ts_delay(returns, 1), d_ret_corr))
    # ts_delay(returns, 1) 计算滞后一日的收益率
    delayed_returns = ts_delay(data['returns'], 1)
    # ts_corr(returns, delayed_returns, d_ret_corr) 计算当期收益率与滞后收益率的相关性
    returns_corr = ts_corr(data['returns'], delayed_returns, d_ret_corr)
    # rank(...) 对相关性进行排序
    rank_momentum_stability = rank(returns_corr, rate=2)

    # 2. 计算资金流动性波动偏度部分：divide(ts_sum(signed_power(ts_delta(vwap, 1), 3), d_skew_sum), ts_decay_linear(abs(ts_delta(turnover_ratio, 1)), d_decay_tr))
    # ts_delta(vwap, 1) 计算vwap的日变化
    delta_vwap = ts_delta(data['vwap'], 1)
    # signed_power(delta_vwap, 3) 计算vwap日变化的立方，保留符号，用于捕捉偏度
    signed_power_vwap_delta = signed_power(delta_vwap, 3)
    # ts_sum(signed_power_vwap_delta, d_skew_sum) 对立方项进行求和
    sum_vwap_skew = ts_sum(signed_power_vwap_delta, d_skew_sum)

    # abs(ts_delta(turnover_ratio, 1)) 换手率的日变化绝对值
    abs_delta_turnover = abs(ts_delta(data['turnover_ratio'], 1))
    # ts_decay_linear(abs_delta_turnover, d_decay_tr) 衰减后的换手率变化
    decayed_turnover_change = ts_decay_linear(abs_delta_turnover, d_decay_tr)

    # 为了避免除以零，对分母进行处理，例如加上一个很小的常数或检查是否存在零值
    # 这里的divide函数会处理NaN，但对零值会返回inf/NaN，为了避免inf，对分母做epsilon处理
    # 实际operators.py中的divide函数可能没有epsilon处理，这里假设需要手动处理
    denominator = decayed_turnover_change.copy()
    # 筛选出接近0的值，将其替换为np.nan让divide函数处理，或者替换为一个epsilon值
    denominator[denominator.abs() < 1e-9] = np.nan # 替换为NaN以避免除零

    # divide(sum_vwap_skew, denominator)
    liquidity_volatility_skew = divide(sum_vwap_skew, denominator)

    # 3. 最终因子计算：multiply(rank_momentum_stability, liquidity_volatility_skew)
    factor = multiply(rank_momentum_stability, liquidity_volatility_skew)
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()