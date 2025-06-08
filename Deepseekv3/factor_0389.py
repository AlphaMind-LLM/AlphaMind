import inspect
from Deepseekv3.operators import rank, ts_corr, ts_std_dev, ts_decay_linear, ts_rank, ts_delta, sign, add, multiply

def factor_0389(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_std_dev(ts_corr(rank(vol), rank(vwap), 5), 10), 10), multiply(ts_rank(ts_delta(close, 7), 8), sign(ts_delta(amount, 1))))))
    中文描述: 创新因子旨在捕捉量价关系波动性、价格动量反转特征和成交额方向性，并结合线性衰减以强调近期数据的重要性。其创新点在于：1. 衰减量价相关性波动（Decayed Vol-VWAP Correlation Volatility）：首先计算过去5天成交量排名和成交量加权平均价排名的相关性，捕捉近期量价同步性或背离，然后计算这个相关性指标在过去10天内的标准差，用以衡量量价关系波动的幅度，最后对这个波动性进行10天的线性衰减处理，赋予近期量价关系波动更大的权重，更快速响应市场变化。2. 价格动量反转与成交额协同（Price Momentum Reversal with Volume Direction）：同时，因子计算过去7天收盘价变化量的8天排名，捕捉价格的反转动量（排名越高，下跌幅度越大，反转潜力越大）。接着，将这个价格动量排名乘以过去1天成交额变化的符号（sign），引入成交额方向考量，强调“放量下跌”或“缩量上涨”等情景。3. 综合与排序：最后，将衰减后的量价相关性波动性指标与带有方向性的价格动量反转指标相加，并对结果进行全局排序并取负。因子值越小，表明股票在近期量价关系波动性较低，且其价格下跌动量与成交额变化的关系存在某种正向协同（如放量下跌暗示抛售压力较大但可能超卖，或缩量上涨暗示缺乏上行动力但下跌空间有限），可能预示着短期超跌反弹或趋势延续后的反转机会。
    应用场景：
    1. 短期反转与超跌股识别：因子值极小可能预示着股票经历放量下跌后的超卖状态，存在短期反弹潜力。
    2. 动量与反转策略结合：结合量价波动和价格反转，有助于筛选出既有反转动量又具备一定量价支撑的标的。
    3. 多因子组合增强：作为衡量量价关系、交易活跃度和价格动量反转的综合因子，可与基本面、其他技术面因子结合，提升多因子模型的预测能力。
    """

    # 1. 计算 rank(vol) 和 rank(vwap)
    rank_vol = rank(data['vol'])
    rank_vwap = rank(data['vwap'])

    # 2. 计算 ts_corr(rank(vol), rank(vwap), 5)
    corr_vol_vwap = ts_corr(rank_vol, rank_vwap, 5)

    # 3. 计算 ts_std_dev(ts_corr(rank(vol), rank(vwap), 5), 10)
    std_dev_corr = ts_std_dev(corr_vol_vwap, 10)

    # 4. 计算 ts_decay_linear(...) (衰减量价相关性波动部分)
    decayed_corr_volatility = ts_decay_linear(std_dev_corr, 10)

    # 5. 计算 ts_delta(close, 7)
    ts_delta_close = ts_delta(data['close'], 7)

    # 6. 计算 ts_rank(ts_delta(close, 7), 8) (价格动量反转部分)
    ts_rank_delta_close = ts_rank(ts_delta_close, 8)

    # 7. 计算 sign(ts_delta(amount, 1))
    sign_ts_delta_amount = sign(ts_delta(data['amount'], 1))

    # 8. 计算 multiply(ts_rank(ts_delta(close, 7), 8), sign(ts_delta(amount, 1))) (价格动量反转与成交额协同部分)
    price_momentum_vol_direction = multiply(ts_rank_delta_close, sign_ts_delta_amount)

    # 9. 计算 add(decayed_corr_volatility, price_momentum_vol_direction)
    sum_expression = add(decayed_corr_volatility, price_momentum_vol_direction)

    # 10. 计算 -1 * rank(sum_expression)
    factor = -1 * rank(sum_expression)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
