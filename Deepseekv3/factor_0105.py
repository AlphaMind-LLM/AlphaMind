import inspect
from Deepseekv3.operators import rank, ts_std_dev, abs, subtract, add, ts_corr, ts_rank, ts_delta, ts_decay_linear

def factor_0105(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_std_dev(abs(subtract(close, open)), 5), 10), ts_corr(ts_rank(returns, 5), ts_delta(vwap, 3), 15))))
    中文描述: 该创新因子旨在捕捉市场波动性、收益率动量以及量价关系之间的动态关联，并引入线性衰减的概念，以反映近期数据更高的重要性。
    它首先计算过去5天收盘价与开盘价日内差值绝对值的标准差，然后对这个波动性指标进行10天的线性衰减处理，赋予近期波动更高的权重。这部分旨在衡量经过时间加权处理后的日内价格波动强度。
    同时，因子计算过去5天收益率的排名与过去3天成交量加权平均价(vwap)变化量之间的15天相关系数。这里，收益率排名捕捉了股票的短期动量相对强度，vwap变化量反映了价格趋势，通过它们的相关性可以评估动量和趋势之间的协同或背离关系。
    最后，将衰减后的波动性指标与收益率动量-vwap相关系数相加，并对结果进行全局排序并取负。因子值越小，表明股票在近期呈现出较低的衰减波动性，且其收益率动量与成交量加权平均价变化之间存在某种正向协同关系，可能预示着更强的上涨潜力和稳定性。

    应用场景：
    1. 动量与反转策略结合：因子值较小可能表明股票在经历低衰减波动性的同时，其动量与价格趋势协同良好，适合作为潜在的动量标的。反之，过高值可能预示反转机会。
    2. 风险控制：通过监测衰减波动性，避免高波动性的股票，结合量价相关性，筛选出更稳定的标的。
    3. 多因子模型构建：作为衡量股票波动、动量和量价关系的创新因子，与其他基本面、技术面和情绪因子结合，增强模型的预测能力。
    """

    # 1. 计算 (close - open)
    close_minus_open = subtract(data['close'], data['open'])

    # 2. 计算 abs((close - open))
    abs_close_minus_open = abs(close_minus_open)

    # 3. 计算 ts_std_dev(abs((close - open)), 5)
    ts_std_dev_abs_close_minus_open = ts_std_dev(abs_close_minus_open, 5)

    # 4. 计算 ts_decay_linear(ts_std_dev(abs((close - open)), 5), 10)
    decayed_volatility = ts_decay_linear(ts_std_dev_abs_close_minus_open, 10)

    # 5. 计算 ts_rank(returns, 5)
    ts_rank_returns = ts_rank(data['returns'], 5)

    # 6. 计算 ts_delta(vwap, 3)
    ts_delta_vwap = ts_delta(data['vwap'], 3)

    # 7. 计算 ts_corr(ts_rank(returns, 5), ts_delta(vwap, 3), 15)
    correlation_term = ts_corr(ts_rank_returns, ts_delta_vwap, 15)

    # 8. 计算 add(decayed_volatility, correlation_term)
    sum_expression = add(decayed_volatility, correlation_term)

    # 9. 计算 -1 * rank(sum_expression)
    factor = -1 * rank(sum_expression, 2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
