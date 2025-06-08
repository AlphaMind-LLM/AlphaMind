import inspect
from Deepseekv3.operators import rank, ts_decay_linear, ts_corr, ts_std_dev, ts_rank, ts_delta, sign, ts_sum, add, subtract, divide, multiply

def factor_0397(data, **kwargs):
    """
    数学表达式: ((rank(ts_decay_linear(ts_corr(ts_std_dev(vwap, 15), vol, 10), 8)) - ts_rank(ts_corr(ts_delta(close, 3), sign(high - low), 7), 5)) + (ts_sum(ts_delta(add(close, open), 1), 20) / ts_sum(total_mv, 10))) * -1
    中文描述: 本创新因子融合了成交量加权平均价(VWAP)的波动性与成交量之间的相关性，价格日内动量，以及价格变化与总市值的关系。该因子通过对VWAP标准差与成交量的相关性进行线性衰减加权并排序，捕捉市场近期波动与交易活动的关联；同时，利用收盘价变化与日内最高最低价差的符号相关性进行时间序列排名，以衡量短期价格动量和方向一致性；最后，结合收盘价和开盘价之和的长期累计变化与总市值的长期累计变化之比，反映长期价格趋势相对于市场规模的强度。最终因子结果取反，使其在特定应用场景下具有更直观的解释力。
    应用场景：
    1. 多维度信号融合：结合了量价关系、短期动量和长期趋势，为量化交易策略提供更全面的输入。
    2. 趋势识别：通过对VWAP波动、价格动量和市场规模的综合分析，识别潜在的趋势延续或反转机会。
    3. 异常行为捕捉：因子值极端时，可能指示市场出现异常的量价配合或趋势变化。
    参数解释：
    - vwap: 成交量加权平均价
    - vol: 成交量
    - close: 收盘价
    - open: 开盘价
    - high: 最高价
    - low: 最低价
    - total_mv: 总市值
    """

    # Factor Component 1: VWAP Volatility-Volume Correlation with Decay and Ranking
    # 参考 factor_0096 和 factor_0217
    # 1.1 Calculate ts_std_dev(vwap, 15)
    vwap_std_dev_15 = ts_std_dev(data['vwap'], 15)

    # 1.2 Calculate ts_corr(vwap_std_dev_15, vol, 10)
    corr_vwap_vol_10 = ts_corr(vwap_std_dev_15, data['vol'], 10)

    # 1.3 Calculate ts_decay_linear(corr_vwap_vol_10, 8)
    decayed_corr_8 = ts_decay_linear(corr_vwap_vol_10, 8)

    # 1.4 Calculate rank(decayed_corr_8)
    rank_comp1 = rank(decayed_corr_8)

    # Factor Component 2: Price Momentum and Directional Consistency Ranking
    # 参考 factor_0096_part2 和 factor_0195_part1
    # 2.1 Calculate ts_delta(close, 3)
    close_delta_3 = ts_delta(data['close'], 3)

    # 2.2 Calculate sign(high - low) - 利用日内振幅方向作为日内动量指标
    sign_high_minus_low = sign(subtract(data['high'], data['low']))

    # 2.3 Calculate ts_corr(close_delta_3, sign_high_minus_low, 7)
    corr_close_delta_sign_hilo_7 = ts_corr(close_delta_3, sign_high_minus_low, 7)

    # 2.4 Calculate ts_rank(corr_close_delta_sign_hilo_7, 5)
    ts_rank_comp2 = ts_rank(corr_close_delta_sign_hilo_7, 5)

    # Factor Component 3: Price Change vs Market Cap Ratio
    # 创新：将价格变化与市值结合，反映价格趋势对市场规模的强度
    # 参考 factor_0050 (价格变化) 和研究资料中“期待投资增长”但此处用价格而不是投资
    # 3.1 Calculate add(close, open)
    close_plus_open = add(data['close'], data['open'])

    # 3.2 Calculate ts_delta(close_plus_open, 1) - 每日开收盘价之和的变化
    delta_close_open = ts_delta(close_plus_open, 1)

    # 3.3 Calculate ts_sum(delta_close_open, 20) - 20日累计变化
    sum_delta_close_open_20 = ts_sum(delta_close_open, 20)

    # 3.4 Calculate ts_sum(total_mv, 10) - 10日累计总市值
    sum_total_mv_10 = ts_sum(data['total_mv'], 10)

    # 3.5 Calculate (sum_delta_close_open_20 / sum_total_mv_10)
    ratio_price_change_total_mv = divide(sum_delta_close_open_20, sum_total_mv_10)

    # Combine all components
    # (rank_comp1 - ts_rank_comp2) + ratio_price_change_total_mv
    intermediate_diff = subtract(rank_comp1, ts_rank_comp2)
    factor = add(intermediate_diff, ratio_price_change_total_mv)
    factor = multiply(factor, -1)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()