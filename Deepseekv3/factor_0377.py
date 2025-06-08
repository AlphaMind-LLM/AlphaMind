import inspect
from Deepseekv3.operators import ts_rank, signed_power, ts_delta, ts_std_dev, subtract, multiply, divide, rank, ts_decay_linear, ts_corr, ts_delay, adv, add

def factor_0377(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_rank(vwap, d1), signed_power(ts_delta(close, d2), ts_std_dev(returns, d3))), divide(rank(ts_decay_linear(ts_corr(high, ts_delay(low, d4), d5), d6)), add(adv(vol, d7), 1)))
    中文描述: 本因子旨在捕捉成交量加权平均价(VWAP)的动态趋势动量，并结合了价格波动和市场反转信号。与参考因子相比，创新点在于：
    1.  **VWAP趋势动量与波动率结合**：计算VWAP的排名(ts_rank(vwap, d1))，结合收盘价变化率的波动率(ts_std_dev(returns, d3))，并通过signed_power将收盘价变化率(ts_delta(close, d2))提升到波动率的幂次。这强化了在较高波动环境中VWAP趋势的信噪比，旨在识别VWAP趋势突破时的真实强度，而非随机波动。
    2.  **反转信号的引入与权重优化**：引入最高价与滞后最低价相关性的线性衰减排名(rank(ts_decay_linear(ts_corr(high, ts_delay(low, d4), d5), d6)))作为反转信号。这个信号通过除以成交量平均值加1 (add(adv(vol, d7), 1)) 进行归一化，使得在成交量活跃时，反转信号的权重相对减低，而在成交量低迷时，反转信号的权重相对增强。
    3.  **结构性创新**：因子表达式的核心是VWAP趋势动量项减去归一化后的反转信号项，这使得因子能够同时衡量趋势强度和潜在反转风险。通过动态调整反转信号的权重（通过成交量），使其在不同市场环境下发挥不同的作用，进一步提升因子的适应性。

    参数解释：
    - d1：ts_rank的周期，用于VWAP的排名，建议10-30。
    - d2：ts_delta的周期，用于衡量收盘价的变化速度，建议2-10。
    - d3：ts_std_dev的周期，用于衡量收益率波动率，建议5-20。
    - d4：ts_delay的滞后周期，用于计算滞后最低价，建议1-5。
    - d5：ts_corr的周期，用于计算最高价与滞后最低价的相关性，建议5-15。
    - d6：ts_decay_linear的衰减周期，用于线性衰减加权，建议10-30。
    - d7：adv的周期，用于计算成交量平均值，建议20-60。

    应用场景：
    1.  **趋势跟踪与反转风险控制**：因子值较高可能预示着强劲的VWAP上升趋势，同时反转风险相对较低。适用于寻找短期趋势明确，但需警惕潜在顶部反转的股票。
    2.  **捕捉市场情绪转换**：通过成交量对反转信号的动态加权，可以更好地识别市场情绪由趋势转向盘整或反转的节点，为头寸调整提供依据。
    3.  **多因子模型组合**：可作为动量和反转类因子的补充，与其他因子结合以捕捉更复杂的市场行为，提高策略的稳健性和适应性。
    """

    # 获取参数，设置默认值
    d1 = kwargs.get('d1', 20)  # VWAP排名的周期
    d2 = kwargs.get('d2', 5)   # 收盘价变化的周期
    d3 = kwargs.get('d3', 10)  # 收益率波动率的周期
    d4 = kwargs.get('d4', 2)   # 滞后最低价的周期
    d5 = kwargs.get('d5', 10)  # 相关性计算周期
    d6 = kwargs.get('d6', 20)  # 线性衰减周期
    d7 = kwargs.get('d7', 40)  # 成交量平均值的周期

    # Step 1: 计算 VWAP 趋势动量项
    # ts_rank(vwap, d1)
    vwap_rank = ts_rank(data['vwap'], d=d1)

    # ts_delta(close, d2)
    close_delta = ts_delta(data['close'], d=d2)

    # ts_std_dev(returns, d3)
    returns_std_dev = ts_std_dev(data['returns'], d=d3)

    # signed_power(ts_delta(close, d2), ts_std_dev(returns, d3))
    # 考虑到ts_std_dev可能非常小，甚至接近0，导致power运算不稳定或结果极大
    # 对returns_std_dev进行处理，例如加上一个很小的常数或者限制最小值
    # 或者将其作为指数，如果小于0，可能导致结果为虚数或NaN
    # 确保returns_std_dev是正数，并且不是零，或者做截断
    # 这里我们假设ts_std_dev返回的是正数，如果出现nan，会被signed_power处理
    powered_close_delta = signed_power(close_delta, returns_std_dev)
    
    # multiply(ts_rank(vwap, d1), signed_power(ts_delta(close, d2), ts_std_dev(returns, d3)))
    trend_momentum_term = multiply(vwap_rank, powered_close_delta)

    # Step 2: 计算反转信号项
    # ts_delay(low, d4)
    lagged_low = ts_delay(data['low'], d=d4)

    # ts_corr(high, ts_delay(low, d4), d5)
    high_low_corr = ts_corr(data['high'], lagged_low, d=d5)

    # ts_decay_linear(ts_corr(high, ts_delay(low, d4), d5), d6)
    decayed_corr = ts_decay_linear(high_low_corr, d=d6)

    # rank(ts_decay_linear(ts_corr(high, ts_delay(low, d4), d5), d6))
    ranked_decayed_corr = rank(decayed_corr)

    # adv(vol, d7)
    avg_vol = adv(data['vol'], d=d7)
    
    # add(adv(vol, d7), 1) - 避免除以0
    denominator = add(avg_vol, 1)

    # divide(rank(ts_decay_linear(ts_corr(high, ts_delay(low, d4), d5), d6)), add(adv(vol, d7), 1))
    reversal_signal_term = divide(ranked_decayed_corr, denominator)

    # Step 3: 计算最终因子值
    # subtract(trend_momentum_term, reversal_signal_term)
    factor = subtract(trend_momentum_term, reversal_signal_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()