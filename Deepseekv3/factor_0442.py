import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_delta, add, multiply, subtract, log, ts_sum

def factor_0442(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_corr(high, vol, 10), 10), multiply(ts_delta(vwap, 5), subtract(1.0, rank(log(ts_sum(returns, 20))))))))
    中文描述: 本创新因子旨在捕捉量价关系的稳定性和短期趋势反转信号。它结合了高价与成交量的相关性衰减、成交量加权平均价的变化以及长期收益率的对数累积效应。
    第一部分 `ts_decay_linear(ts_corr(high, vol, 10), 10)`：借鉴 Factor_0021 中对量价关系的关注，计算过去10天最高价与成交量的相关性，并应用10天的线性衰减，赋予近期量价关系更高的权重。这部分旨在衡量近期量价协同的稳定性，衰减越小通常意味着量价关系越稳定或趋于收敛。
    第二部分 `multiply(ts_delta(vwap, 5), subtract(1.0, rank(log(ts_sum(returns, 20)))))`：借鉴 Factor_0195 和 Factor_0055 中对VWAP变化、收益率动量和反转效应的捕捉。它计算过去5天VWAP的变化，并与`1.0 - rank(log(ts_sum(returns, 20)))`相乘。其中，`log(ts_sum(returns, 20))`旨在通过对数处理平滑20天累积收益率，并消除极端值的影响，`1.0 - rank(...)`则将长期累积收益率的排名转化为反转信号：长期收益率排名越低（即长期表现越差），此项值越高，预示潜在的反弹机会。因此，当VWAP变化与这种长期反转信号协同作用时，会产生较大贡献。
    最后，将这两个部分相加，并取负排名。因子值越小，可能表示近期量价关系稳定，并且在VWAP变化方向上，存在与长期收益率反转相关的机会，预示着潜在的上涨空间。
    """

    # Part 1: Decayed Volume-Price Correlation Stability
    # Calculate ts_corr(high, vol, 10)
    corr_high_vol = ts_corr(data['high'], data['vol'], 10)
    # Compute ts_decay_linear(... , 10)
    decayed_corr_stability = ts_decay_linear(corr_high_vol, 10)

    # Part 2: VWAP Delta and Long-Term Returns Reversal
    # Calculate ts_delta(vwap, 5)
    delta_vwap = ts_delta(data['vwap'], 5)
    # Calculate ts_sum(returns, 20)
    sum_returns_20 = ts_sum(data['returns'], 20)
    # Calculate log(ts_sum(returns, 20))
    log_sum_returns = log(sum_returns_20)
    # Calculate rank(log(ts_sum(returns, 20)))
    rank_log_sum_returns = rank(log_sum_returns)
    # Calculate subtract(1.0, rank(...))
    reversal_signal = subtract(1.0, rank_log_sum_returns)
    # Multiply ts_delta(vwap, 5) with reversal_signal
    vwap_reversal_interaction = multiply(delta_vwap, reversal_signal)

    # Combine parts and final ranking
    sum_terms = add(decayed_corr_stability, vwap_reversal_interaction)
    
    # Final factor calculation
    factor = -1 * rank(sum_terms)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
