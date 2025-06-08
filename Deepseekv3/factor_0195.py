import inspect
from Deepseekv3.operators import rank, ts_corr, ts_delta, sign, ts_sum, ts_std_dev, subtract, add, divide

def factor_0195(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(ts_delta(close, 2), sign(open - close), 10))) + (1.0 - rank(ts_delta(vwap, 7))) + (ts_sum(ts_std_dev(close, 5), 15) / ts_sum(volume, 20))
    中文描述: 本创新因子旨在结合价格变化、日内动量与波动率的多个维度，捕捉市场中潜在的趋势延续或反转信号。主要构成如下：
    1. `(rank(ts_corr(ts_delta(close, 2), sign(open - close), 10)))`: 这一部分借鉴了factor_0036对日内动量的关注，并结合了factor_0044中的量价关系（虽然此处用的是日内价格方向而非成交量）。它计算过去10天收盘价2日变化量与每日开盘-收盘价差符号的相关性。其排名越高，表示近期收盘价变化与日内方向的相关性越强。例如，如果收盘价持续上涨且日内通常为阳线（开盘低于收盘），则该相关性会较高。
    2. `(1.0 - rank(ts_delta(vwap, 7)))`: 这一部分借鉴了factor_0029和factor_0069中对VWAP变化和趋势反转的捕捉。它计算过去7天VWAP的变化，然后用1减去其排名。当VWAP在过去7天内出现显著下跌（即delta为负值且排名靠前）时，1 - rank(...)会产生较大的值，暗示潜在的买入机会；反之，当VWAP显著上涨时，其值较小，可能预示潜在的卖出机会。
    3. `(ts_sum(ts_std_dev(close, 5), 15) / ts_sum(volume, 20))`: 这一部分创新性地引入了波动率因子计算，并结合了factor_0029中成交量的标准化。它首先计算过去5天收盘价的标准差（衡量短期价格波动），然后对这个标准差在过去15天内求和，最后除以过去20天总成交量。这衡量了近期价格波动性在较长时间内的累积强度，并用相对更长期的成交量进行标准化，以评估波动率的持续性和市场对其的承载能力。
    最后，将这三部分进行加和组合，旨在从不同角度综合评估价格行为、日内动量和波动性特征，以捕捉更复杂的市场动态。
    应用场景：
    1. **多信号融合策略**：结合价格趋势、日内动量和波动率信息，为交易提供更全面的决策依据。
    2. **短期趋势判断**：因子值变化可能反映短期市场情绪和动能的变化，可用于短线交易。
    3. **市场健康度评估**：通过波动率与成交量的结合，评估市场波动的持续性和市场深度。
    """

    # Factor Part 1
    # 计算 ts_delta(close, 2)
    close_delta_2 = ts_delta(data['close'], 2)
    # 计算 sign(open - close)
    sign_open_minus_close = sign(subtract(data['open'], data['close']))
    # 计算 ts_corr(ts_delta(close, 2), sign(open - close), 10)
    corr_close_delta_sign_open_close = ts_corr(close_delta_2, sign_open_minus_close, 10)
    # 计算 rank(ts_corr(ts_delta(close, 2), sign(open - close), 10))
    rank_corr_part = rank(corr_close_delta_sign_open_close)

    # Factor Part 2
    # 计算 ts_delta(vwap, 7)
    vwap_delta_7 = ts_delta(data['vwap'], 7)
    # 计算 rank(ts_delta(vwap, 7))
    rank_vwap_delta = rank(vwap_delta_7)
    # 计算 (1.0 - rank(ts_delta(vwap, 7)))
    one_minus_rank_vwap_delta = subtract(1.0, rank_vwap_delta)

    # Factor Part 3
    # 计算 ts_std_dev(close, 5)
    std_dev_close_5 = ts_std_dev(data['close'], 5)
    # 计算 ts_sum(ts_std_dev(close, 5), 15)
    sum_std_dev_15 = ts_sum(std_dev_close_5, 15)
    # 计算 ts_sum(volume, 20)
    sum_volume_20 = ts_sum(data['vol'], 20)
    # 计算 (ts_sum(ts_std_dev(close, 5), 15) / ts_sum(volume, 20))
    divide_std_dev_volume = divide(sum_std_dev_15, sum_volume_20)

    # Combine all parts
    factor = add(add(rank_corr_part, one_minus_rank_vwap_delta), divide_std_dev_volume)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()