import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_sum, ts_delta, ts_max, sign, ts_std_dev, ts_delay, add, multiply, log, subtract, ts_min, ts_rank

def factor_0329(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_corr(ts_decay_linear(rank(close - ts_delay(close, 1)), 9), ts_decay_linear(log(ts_sum(vol, 25)), 9), 20), sign(ts_delta(close, 3)) * sign(ts_max(high - open, 5))), multiply(ts_decay_linear(ts_std_dev(high - low, 12), 18), sign(ts_corr(returns, ts_delay(returns, 4), 15)) * ts_rank(vwap - ts_min(vwap, 15), 10))))
    中文描述: 本创新因子旨在通过融合多尺度价格动量、成交量驱动、波动率以及对趋势延续与情绪共振的深度判断，构建一个更具鲁棒性和预测力的复合因子。它在之前版本的基础上，进一步优化了参数和逻辑，以提升因子的IC表现并降低与其他常见因子的相关性。核心创新点在于：
    1. **短期动量与成交量驱动的强化协同：** 沿用了收盘价变化排名并线性衰减的思路，衰减周期和相关性窗口均略微扩大，以捕获略长一些的短期动量。成交量部分调整为25天累计对数并进行9天线性衰减，旨在更平滑地识别成交量趋势，并与短期价格动量进行20天相关性分析，强调成交量对价格趋势的深度确认作用。
    2. **多重趋势方向与情绪共振的确认：** 除了延续使用3日收盘价变化的符号`sign(ts_delta(close, 3))`来确认短期价格趋势方向外，新增`sign(ts_max(high - open, 5))`。`ts_max(high - open, 5)`捕捉过去5天日内最大涨幅，其符号指示了市场对日内上涨情绪的积极程度。将这两个符号变量相乘，形成一个更严格的短期趋势方向和情绪共振的度量，只有当价格趋势和日内情绪均一致时，因子才会得到更强的加成。
    3. **优化的波动率衡量与长期趋势敏感性：** 借鉴factor_0319和factor_0022的思路，采用12日的日内振幅标准差`ts_std_dev(high - low, 12)`并进行18天线性衰减，以捕捉更全面的、随时间变化的波动性信号，旨在反映市场活跃度和潜在的异动。此波动性指标与两个乘数相乘。第一个乘数是`sign(ts_corr(returns, ts_delay(returns, 4), 15))`，用于判断趋势的延续性或反转潜力，滞后周期稍作调整以捕获更广义的趋势信号。第二个乘数是`ts_rank(vwap - ts_min(vwap, 15), 10)`，这部分借鉴了factor_0003和factor_0022的思想，通过计算当前VWAP与过去15日VWAP最低值的差值，并对其进行10天排名，来衡量当前价格相对于近期低点的偏离程度及其强度。这能够反映长期趋势中的积极动能，并对可能的反转提供敏感性。
    4. **多维度自适应加和与最终排名：** 将第一部分（短期量价动量与多重方向确认）和第二部分（衰减波动率与趋势延续/反转敏感性）进行加和，并对最终结果进行全市场排名。这种加和设计使得因子能够捕捉市场中不同时间尺度和行为模式（动量、反转、情绪、波动）的信号，形成一个更鲁棒、信息更丰富的复合因子，旨在通过更精细的参数调优和增强的趋势/情绪判断来进一步改善因子的IC表现。
    """

    # 第一部分：短期量价动量与多重方向确认
    # 1日收盘价变化率的排名，并进行9天线性衰减
    delta_close_1 = subtract(data['close'], ts_delay(data['close'], 1))
    rank_delta_close_1 = rank(delta_close_1)
    decay_rank_delta_close_1 = ts_decay_linear(rank_delta_close_1, 9)

    # 25日累计成交量的对数，并进行9天线性衰减
    log_sum_vol_25 = log(ts_sum(data['vol'], 25))
    decay_log_sum_vol_25 = ts_decay_linear(log_sum_vol_25, 9)

    # 计算两者20天内的相关性
    corr_price_vol_synergy = ts_corr(decay_rank_delta_close_1, decay_log_sum_vol_25, 20)

    # 3日收盘价变化的符号
    sign_delta_close_3 = sign(ts_delta(data['close'], 3))

    # 过去5天日内最大涨幅的符号
    high_minus_open = subtract(data['high'], data['open'])
    max_high_minus_open_5 = ts_max(high_minus_open, 5)
    sign_max_high_minus_open_5 = sign(max_high_minus_open_5)

    # 多重趋势方向与情绪共振的乘数
    direction_and_sentiment = multiply(sign_delta_close_3, sign_max_high_minus_open_5)

    # 第一部分综合结果
    part1 = multiply(corr_price_vol_synergy, direction_and_sentiment)

    # 第二部分：优化的波动率衡量与长期趋势敏感性
    # 12日日内振幅标准差，并进行18天线性衰减
    high_minus_low = subtract(data['high'], data['low'])
    std_dev_high_low_12 = ts_std_dev(high_minus_low, 12)
    decay_std_dev_high_low_12 = ts_decay_linear(std_dev_high_low_12, 18)

    # 当前收益率与滞后4期收益率在15天内的相关性符号
    corr_returns_lag_returns_4 = ts_corr(data['returns'], ts_delay(data['returns'], 4), 15)
    sign_corr_returns_lag_returns_4 = sign(corr_returns_lag_returns_4)

    # 当前VWAP与过去15日VWAP最低值的差值，并对其进行10天排名
    vwap_minus_min_vwap_15 = subtract(data['vwap'], ts_min(data['vwap'], 15))
    rank_vwap_deviation = ts_rank(vwap_minus_min_vwap_15, 10)
    
    # 第二部分的乘数
    volatility_multipliers = multiply(sign_corr_returns_lag_returns_4, rank_vwap_deviation)

    # 第二部分综合结果
    part2 = multiply(decay_std_dev_high_low_12, volatility_multipliers)

    # 最终因子：两部分相加，再进行全市场排名
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
