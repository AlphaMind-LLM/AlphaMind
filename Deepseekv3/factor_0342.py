import inspect
from Deepseekv3.operators import rank, ts_delta, ts_corr, ts_decay_linear, ts_sum, add, multiply, divide

def factor_0342(data, **kwargs):
    """
    数学表达式: (ts_corr(rank(close), rank(ts_delta(volume, 5)), 10) * (-1 + rank(ts_decay_linear(vwap, 7)))) / add(1, rank(ts_sum(returns, 60)))
    中文描述: 该因子旨在捕捉价格动量、成交量变化与VWAP趋势之间的多维度关系，并考虑长期收益率的修正。具体来说，它计算过去10天收盘价排名与过去5天成交量变化量排名之间的相关系数，以此评估价格和成交量是否同步。同时，将此结果乘以一个基于VWAP线性衰减排序的调整项，该调整项引入了对近期成交量加权平均价趋势的关注。最后，通过除以过去60天收益率总和的排名加1来修正因子，以降低长期表现不佳股票的权重。较高的因子值可能表明价格和成交量之间存在潜在的背离或特定协同效应，同时结合衰减VWAP趋势和长期收益率考量，用于识别短期内有反转潜力或趋势加强的股票。应用场景包括：1. 短期反转或趋势确认策略：当价格和成交量出现背离，且结合VWAP趋势和长期收益率信息时，可能预示价格反转或趋势的确认。2. 市场情绪捕捉：因子能够反映市场在价格变动和成交活跃度方面的冲突或一致性。3. 多因子模型构建：作为衡量动量与量价关系结合的复合因子，在量化选股中具有识别价值。
    """

    # Component 1: Price Rank vs. Volume Delta Rank Correlation
    # 1.1 Calculate rank(close)
    rank_close = rank(data['close'])
    # 1.2 Calculate ts_delta(volume, 5)
    delta_volume = ts_delta(data['vol'], 5)
    # 1.3 Calculate rank(ts_delta(volume, 5))
    rank_delta_volume = rank(delta_volume)
    # 1.4 Calculate ts_corr(rank(close), rank(ts_delta(volume, 5)), 10)
    corr_price_vol_delta = ts_corr(rank_close, rank_delta_volume, 10)

    # Component 2: Decayed VWAP Rank Adjustment
    # 2.1 Calculate ts_decay_linear(vwap, 7)
    decayed_vwap = ts_decay_linear(data['vwap'], 7)
    # 2.2 Calculate rank(ts_decay_linear(vwap, 7))
    rank_decayed_vwap = rank(decayed_vwap)
    # 2.3 Calculate (-1 + rank(ts_decay_linear(vwap, 7)))
    vwap_adjustment = add(-1, rank_decayed_vwap)

    # Component 3: Long-term Returns Sum Rank Factor
    # 3.1 Calculate ts_sum(returns, 60)
    sum_returns_60 = ts_sum(data['returns'], 60)
    # 3.2 Calculate rank(ts_sum(returns, 60))
    rank_sum_returns_60 = rank(sum_returns_60)
    # 3.3 Calculate (1 + rank(ts_sum(returns, 60)))
    returns_divisor = add(1, rank_sum_returns_60)

    # Combine all components
    numerator = multiply(corr_price_vol_delta, vwap_adjustment)
    # Handle potential division by zero or very small numbers, although rank is usually positive
    # For robustness, we can add a small epsilon to the divisor if needed, but not specified in requirements.
    factor = divide(numerator, returns_divisor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()