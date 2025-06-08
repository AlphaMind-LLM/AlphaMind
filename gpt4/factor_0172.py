import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_decay_linear, ts_delta, add, multiply

def factor_0172(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_corr(returns, ts_std_dev(close, 5), 10))) * ts_decay_linear(ts_delta(add(high, low), 3), 10)
    中文描述: 该因子旨在捕捉收益率与短期波动率相关性的反转信号，并结合价格中点变化的衰减动量。首先，计算过去5天收盘价的标准差作为短期波动率。接着，计算收益率和这个短期波动率在过去10天内的相关性，并对这个相关性进行负向排名，以识别那些收益与波动率呈现负相关性且排名靠前的股票（即收益下降时波动率上升或反之，但相关性强度较高）。同时，计算过去3天内最高价和最低价之和的变化，并对其应用10天的线性衰减平均，以捕捉近期价格波动幅度的持续动能。最后，将负排名结果与衰减动量相乘，得到最终因子值。因子值越小（负值绝对值越大），通常表明股票在收益率-波动率关系上出现反转信号，并且近期价格波动幅度有延续性。
    应用场景：
    1. 构建反转策略：寻找收益与波动率相关性出现背离，且价格波动动量支持反转的股票。
    2. 风险管理：识别可能出现大幅价格波动的股票。
    3. 市场情绪分析：捕捉市场对特定价格行为和波动趋势的反应。
    """

    # 1. 计算短期波动率：ts_std_dev(close, 5)
    short_term_volatility = ts_std_dev(data['close'], 5)

    # 2. 计算收益率与短期波动率的相关性：ts_corr(returns, short_term_volatility, 10)
    corr_returns_vol = ts_corr(data['returns'], short_term_volatility, 10)

    # 3. 对相关性进行负向排名：-1 * rank(corr_returns_vol)
    ranked_corr_returns_vol = rank(corr_returns_vol, rate=2)
    negative_ranked_corr = multiply(-1, ranked_corr_returns_vol)

    # 4. 计算价格中点（high + low）的变化：ts_delta(add(high, low), 3)
    high_plus_low = add(data['high'], data['low'])
    delta_price_midpoint = ts_delta(high_plus_low, 3)

    # 5. 对价格中点变化应用线性衰减平均：ts_decay_linear(delta_price_midpoint, 10)
    decay_momentum = ts_decay_linear(delta_price_midpoint, 10)

    # 6. 将负向排名与衰减动量相乘
    factor = multiply(negative_ranked_corr, decay_momentum)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()