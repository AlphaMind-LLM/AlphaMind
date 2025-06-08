import inspect
import numpy as np
from operators import rank, ts_std_dev, ts_corr, ts_delta, ts_min, divide, add, multiply

def factor_0175(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(divide(ts_std_dev(returns, 10), ts_std_dev(vol, 10)), multiply(ts_delta(close, 3), ts_corr(ts_min(low, 5), high, 10)))))
    中文描述: 基于对前一个因子 IC 表现不足的分析，该创新性因子 'VolatilityTrendReversalIndicator' 旨在更精准地捕捉市场中价格波动、成交量趋势变化以及多维度价格相关性间的协同效应。它通过以下方式构建：
    1. 波动率动量比：首先计算过去10日收益率的标准差与过去10日成交量标准差的比值 `divide(ts_std_dev(returns, 10), ts_std_dev(vol, 10))`。这一部分用于衡量价格波动相对于成交量波动的强度。
    2. 短期价格趋势与价格底部形态相关性：计算过去3天收盘价的变化 `ts_delta(close, 3)`，并将其与过去10天内最低价的5日最小值 `ts_min(low, 5)` 和最高价 `high` 之间的相关性 `ts_corr(ts_min(low, 5), high, 10)` 相乘。
    3. 综合效应与反向排序：将“波动率动量比”与“短期价格趋势与价格底部形态相关性”两部分相加 `add(...)`，最后对结果进行排名 `rank(...)` 并取负值 `(-1 * ...)`。
    该因子倾向于识别那些在价格波动相对成交量波动较小且短期价格趋势与价格底部形态呈现积极协同的股票。
    应用场景：
    1. 改进的反转策略：寻找因子值较低的股票，这些股票可能在价格波动与成交量波动表现出积极信号，结合稳固的底部形态，预示着更可靠的反弹机会。
    2. 稳健型动量策略：结合其他动量因子，选择那些在控制波动率和量价关系下仍显示出潜在上涨动能的股票，以期获得更稳健的超额收益。
    3. 市场情绪洞察：该因子可以作为衡量市场对股票短期趋势和底部支撑信心的一个指标，辅助判断市场情绪的转变。
    """

    # 1. 计算 ts_std_dev(returns, 10)
    returns_std_dev = ts_std_dev(data['returns'], d=10)

    # 2. 计算 ts_std_dev(vol, 10)
    vol_std_dev = ts_std_dev(data['vol'], d=10)

    # 3. 计算 divide(ts_std_dev(returns, 10), ts_std_dev(vol, 10))
    # 避免除以零或非常小的数，对vol_std_dev加一个小的分母来稳定计算
    vol_std_dev_safe = vol_std_dev.replace(0, np.nan).fillna(1e-6) # 替换0为小正数，避免NaN
    volatility_momentum_ratio = divide(returns_std_dev, vol_std_dev_safe)

    # 4. 计算 ts_delta(close, 3)
    close_delta = ts_delta(data['close'], d=3)

    # 5. 计算 ts_min(low, 5)
    low_min_5 = ts_min(data['low'], d=5)

    # 6. 计算 ts_corr(ts_min(low, 5), high, 10)
    min_low_high_corr = ts_corr(low_min_5, data['high'], d=10)

    # 7. 计算 multiply(ts_delta(close, 3), ts_corr(ts_min(low, 5), high, 10))
    trend_pattern_corr = multiply(close_delta, min_low_high_corr)

    # 8. 计算 add(divide(ts_std_dev(returns, 10), ts_std_dev(vol, 10)), multiply(ts_delta(close, 3), ts_corr(ts_min(low, 5), high, 10)))
    combined_expression = add(volatility_momentum_ratio, trend_pattern_corr)

    # 9. 计算 rank(...)
    ranked_factor = rank(combined_expression)

    # 10. 计算 -1 * rank(...)
    factor = multiply(-1, ranked_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()