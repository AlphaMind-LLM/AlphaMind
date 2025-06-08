import inspect
from Deepseekv3.operators import rank, ts_corr, ts_std_dev, ts_decay_linear, ts_rank, ts_delta, sign, add, multiply

def factor_0270(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_std_dev(ts_corr(rank(close), rank(vol), 5), 10), 10), multiply(ts_corr(ts_rank(returns, 5), ts_delta(vwap, 3), 15), sign(ts_delta(amount, 1))))))
中文描述: 创新因子旨在捕捉价格与成交量之间的协动关系、收益率动量和成交量加权平均价的变化，并结合成交额的方向性，同时引入线性衰减的概念以强调近期数据的重要性。其创新点在于：1. **衰减相关性波动性（Decayed Vol-Price Correlation Volatility）**：首先计算过去5天收盘价排名和成交量排名的相关性，捕捉量价关系的同步性，然后计算这个相关性指标在过去10天内的标准差，用以衡量量价关系波动的幅度，最后对这个波动性进行10天的线性衰减处理，赋予近期量价关系波动更大的权重。2. **量价动量协同（Volume-Weighted Price Momentum Convergence）**：同时，因子计算过去5天收益率排名与过去3天VWAP变化量之间的15天相关系数。这里，收益率排名捕捉股票的短期动量相对强度，而VWAP变化量反映了基于成交量的价格趋势。接着，将这个相关系数乘以过去1天成交额变化的符号（sign），引入成交额方向考量，强调“放量”或“缩量”的趋势。3. **综合与排序**：最后，将衰减后的量价协方差波动性指标与带有方向性的量价动量协同指标相加，并对结果进行全局排序并取负。因子值越小，表明股票在近期量价关系波动性较低，且其收益率动量与VWAP变化的关系（结合成交额方向）存在某种正向协同（如放量上涨或缩量下跌），可能预示着更强的上涨潜力或底部企稳。
    应用场景：
    1. 趋势识别与反转预测：因子值极小可能预示着股票量价关系稳定且有利，出现趋势启动或反转信号。
    2. 动量与价值平衡：结合低波动性特征，该因子有助于筛选出在动量趋势中风险相对较低的标的。
    3. 多因子组合增强：作为衡量量价关系、交易活跃度和动量协同的综合因子，可与基本面、技术面等其他类型因子结合，丰富多因子模型的维度，提升预测能力。
    """

    # 1. 计算 rank(close) 和 rank(vol)
    rank_close = rank(data['close'])
    rank_vol = rank(data['vol'])

    # 2. 计算 ts_corr(rank(close), rank(vol), 5)
    corr_rank_close_vol = ts_corr(rank_close, rank_vol, 5)

    # 3. 计算 ts_std_dev(ts_corr(rank(close), rank(vol), 5), 10)
    std_dev_corr = ts_std_dev(corr_rank_close_vol, 10)

    # 4. 计算 ts_decay_linear(ts_std_dev(ts_corr(rank(close), rank(vol), 5), 10), 10) (衰减相关性波动性部分)
    decayed_corr_volatility = ts_decay_linear(std_dev_corr, 10)

    # 5. 计算 ts_rank(returns, 5)
    ts_rank_returns = ts_rank(data['returns'], 5)

    # 6. 计算 ts_delta(vwap, 3)
    ts_delta_vwap = ts_delta(data['vwap'], 3)

    # 7. 计算 ts_corr(ts_rank(returns, 5), ts_delta(vwap, 3), 15)
    corr_returns_vwap_delta = ts_corr(ts_rank_returns, ts_delta_vwap, 15)

    # 8. 计算 sign(ts_delta(amount, 1))
    sign_ts_delta_amount = sign(ts_delta(data['amount'], 1))

    # 9. 计算 multiply(ts_corr(ts_rank(returns, 5), ts_delta(vwap, 3), 15), sign(ts_delta(amount, 1))) (量价动量协同部分)
    vol_price_momentum_convergence = multiply(corr_returns_vwap_delta, sign_ts_delta_amount)

    # 10. 计算 add(decayed_corr_volatility, vol_price_momentum_convergence)
    sum_expression = add(decayed_corr_volatility, vol_price_momentum_convergence)

    # 11. 计算 -1 * rank(sum_expression)
    factor = -1 * rank(sum_expression)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
