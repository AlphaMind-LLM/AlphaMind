import inspect
from Deepseekv3.operators import rank, ts_std_dev, abs, ts_delta, add, ts_corr, ts_rank, multiply, sign, ts_decay_linear

def factor_0141(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_std_dev(abs(ts_delta(close, 1)), 5), 10), multiply(ts_corr(ts_rank(returns, 5), ts_delta(vol, 3), 15), sign(ts_delta(amount, 1))))))
    中文描述: 该创新因子旨在捕捉价格波动性、收益率动量和成交量-成交额之间的动态协同关系，并引入线性衰减的概念以强调近期数据的重要性。

    **计算逻辑：**
    1. **价格波动性（Decayed Price Volatility）**：首先计算过去1天收盘价变化的绝对值（即日间价格波动衡量），然后计算其5天标准差，再对这个标准差进行10天的线性衰减处理。这一部分旨在衡量近期价格波动的强度，并赋予最新波动数据更高的权重。
    2. **量价动量协同（Volume-Amount Momentum Convergence）**：同时，因子计算过去5天收益率排名与过去3天成交量变化量之间的15天相关系数。这里，收益率排名捕捉了股票的短期动量相对强度，而成交量变化量反映了交易活跃度。接着，将这个相关系数乘以过去1天成交额变化的符号（sign）。成交额变化的符号引入了成交额方向的考量，使因子不仅关注量价关系强度，更关注其方向性，即成交额是增加还是减少。
    3. **综合与排序**：最后，将衰减后的价格波动性指标与量价动量协同指标相加，并对结果进行全局排序并取负。因子值越小，表明股票在近期呈现出较低的衰减价格波动性，且其收益率动量与成交量变化的关系（结合成交额方向）存在某种正向协同（如放量上涨或缩量下跌），可能预示着更强的上涨潜力或底部企稳。

    **创新点：**
    - **时间衰减的价格波动性**：借鉴factor_0105的衰减思想，将其应用于考虑日间价格绝对变化的标准差上，以更敏感地捕捉近期价格波动的强度。
    - **成交额方向引入量价相关性**：在factor_0105的收益率与VWAP变化相关性的基础上，引入成交量变化与成交额变化符号的乘积，使得量价关系的考量更具方向性，不再仅仅是相关性强度，而是强调“放量”或“缩量”的趋势。
    - **综合波动与动量协同**：将衰减的价格波动性和带有方向性的量价动量协同进行加和后再排序取负，旨在找到那些既波动性可控，又在量价表现上呈现出有利协同的股票。

    **应用场景：**
    1. **趋势识别与反转预测**：因子值极小可能预示着股票在低波动状态下，出现量价正向协同（例如：缩量企稳后放量上涨），可能捕捉到趋势启动或反转信号。
    2. **动量与价值平衡**：结合低波动性特征，该因子有助于筛选出在动量趋势中风险相对较低的标的。
    3. **多因子组合增强**：作为衡量价格波动、交易活跃度和动量协同的综合因子，可与基本面、技术面等其他类型因子结合，丰富多因子模型的维度，提升预测能力。
    """

    # 1. 计算 ts_delta(close, 1) 的绝对值
    abs_ts_delta_close = abs(ts_delta(data['close'], 1))

    # 2. 计算 ts_std_dev(abs(ts_delta(close, 1)), 5)
    std_dev_abs_ts_delta_close = ts_std_dev(abs_ts_delta_close, 5)

    # 3. 计算 ts_decay_linear(ts_std_dev(abs(ts_delta(close, 1)), 5), 10) (价格波动性部分)
    decayed_price_volatility = ts_decay_linear(std_dev_abs_ts_delta_close, 10)

    # 4. 计算 ts_rank(returns, 5)
    ts_rank_returns = ts_rank(data['returns'], 5)

    # 5. 计算 ts_delta(vol, 3)
    ts_delta_vol = ts_delta(data['vol'], 3)

    # 6. 计算 ts_corr(ts_rank(returns, 5), ts_delta(vol, 3), 15)
    corr_returns_vol_delta = ts_corr(ts_rank_returns, ts_delta_vol, 15)

    # 7. 计算 sign(ts_delta(amount, 1))
    sign_ts_delta_amount = sign(ts_delta(data['amount'], 1))

    # 8. 计算 multiply(ts_corr(ts_rank(returns, 5), ts_delta(vol, 3), 15), sign(ts_delta(amount, 1))) (量价动量协同部分)
    volume_amount_momentum_convergence = multiply(corr_returns_vol_delta, sign_ts_delta_amount)

    # 9. 计算 add(decayed_price_volatility, volume_amount_momentum_convergence)
    sum_expression = add(decayed_price_volatility, volume_amount_momentum_convergence)

    # 10. 计算 -1 * rank(sum_expression)
    factor = -1 * rank(sum_expression)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()