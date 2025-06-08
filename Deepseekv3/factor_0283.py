import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_sum, ts_delta, ts_max, sign, adv, ts_std_dev, ts_delay, add, multiply

def factor_0283(data, **kwargs):
    """
    数学表达式: rank(ts_corr(ts_decay_linear(rank(close - ts_delay(close, 2)), 5), ts_decay_linear(ts_sum(volume, 10), 5), 10) * ts_max(sign(ts_delta(close, 1)), 3) + ts_decay_linear(rank(ts_corr(vwap, adv(amount, 30), 8) + ts_std_dev(returns, 20)), 10) * sign(ts_corr(close, ts_delay(returns, 2), 10)))
    中文描述: 该因子是一个融合了短期趋势动量、成交量变化、长期量价关系以及波动率的创新性因子，并加入了对趋势方向和稳定性的判断。它旨在捕捉市场中多维度交互作用下的结构性变化，并区分是趋势延续还是反转信号。其核心创新点在于：
    1.  **短期趋势动量与成交量趋势协同的深度融合：** 首先，计算2日收盘价变化率的排名并进行5天线性衰减，以捕捉短期价格趋势的强度和方向。然后，计算10日累计成交量也进行5天线性衰减，反映短期成交活跃度。接着，计算这两个衰减指标在10天内的相关性，捕捉'价量协同'的程度，即价格趋势是否得到成交量的支持。
    2.  **短期动量方向的强化：** 将上述短期量价相关性结果乘以过去3天日涨跌幅符号的最大值`ts_max(sign(ts_delta(close, 1)), 3)`。这能进一步确认短期价格趋势的方向一致性，特别是在价格持续上涨或下跌时，赋予更强的信号，类似于Factor_0142但应用于相关性结果而非直接价格。
    3.  **长期量价关系与波动率的交叉验证及衰减排名：** 借鉴Factor_0095和Factor_0035对vwap与adv关系的关注，以及对波动率的考量。`ts_corr(vwap, adv(amount, 30), 8)`捕捉成交量加权平均价与30日平均成交额在8天内的相关性，这衡量了长期量价关系的稳定性。将其与20日收益率标准差`ts_std_dev(returns, 20)`相加，形成一个综合指标，反映在量价关系稳定的同时，其价格变动是否伴随着适当的波动。然后对这一综合指标进行排名并进行10天的线性衰减，使得近期长期量价-波动率表现更具影响力。
    4.  **趋势稳定性的方向引导：** 引入`sign(ts_corr(close, ts_delay(returns, 2), 10))`作为第二部分的乘数。`ts_corr(close, ts_delay(returns, 2), 10)`计算当前收盘价与滞后2期收益率在10天内的相关性，旨在识别当前价格对过去收益的延续性。`sign`函数取其符号，判断这种延续是正向（趋势延续）还是负向（趋势反转）。这使得第二部分因子能够通过其正负值进一步指示趋势方向和其稳定性。
    5.  **多维度加和与排名：** 将第一部分（短期量价动量与方向强化）和第二部分（长期量价波动与稳定性引导）加和，并对最终结果进行全市场排名。这种加和而非乘积的设计，使得两个看似独立但又相互关联的市场维度能够共同影响因子值，更全面地捕捉市场动态。

    因子应用场景：
    *   多周期趋势捕捉
    *   动量与反转的识别
    *   风险管理和头寸调整
    *   量化选股和择时
    """

    # 第一部分：短期趋势动量与成交量趋势协同的深度融合 + 短期动量方向的强化
    # 2日收盘价变化率
    delta_close_2 = ts_delta(data['close'], 2)
    # 2日收盘价变化率的排名
    rank_delta_close_2 = rank(delta_close_2)
    # 2日收盘价变化率排名进行5天线性衰减
    decay_rank_delta_close_2 = ts_decay_linear(rank_delta_close_2, 5)

    # 10日累计成交量
    sum_volume_10 = ts_sum(data['vol'], 10)
    # 10日累计成交量也进行5天线性衰减
    decay_sum_volume_10 = ts_decay_linear(sum_volume_10, 5)

    # 计算两个衰减指标在10天内的相关性
    corr_decay_price_volume = ts_corr(decay_rank_delta_close_2, decay_sum_volume_10, 10)

    # 过去3天日涨跌幅符号的最大值
    sign_delta_close_1 = sign(ts_delta(data['close'], 1))
    max_sign_delta_close_3 = ts_max(sign_delta_close_1, 3)

    # 第一部分综合结果
    part1 = multiply(corr_decay_price_volume, max_sign_delta_close_3)

    # 第二部分：长期量价关系与波动率的交叉验证及衰减排名 + 趋势稳定性的方向引导
    # 30日平均成交额
    adv_amount_30 = adv(data['amount'], 30)
    # 成交量加权平均价与30日平均成交额在8天内的相关性
    corr_vwap_adv = ts_corr(data['vwap'], adv_amount_30, 8)

    # 20日收益率标准差
    std_dev_returns_20 = ts_std_dev(data['returns'], 20)

    # 综合指标：长期量价相关性 + 波动率
    combined_long_term_metric = add(corr_vwap_adv, std_dev_returns_20)
    # 对综合指标进行排名
    rank_combined_long_term_metric = rank(combined_long_term_metric)
    # 对排名后的综合指标进行10天线性衰减
    decay_rank_combined_long_term_metric = ts_decay_linear(rank_combined_long_term_metric, 10)

    # 当前收盘价与滞后2期收益率在10天内的相关性
    corr_close_lag_returns_2 = ts_corr(data['close'], ts_delay(data['returns'], 2), 10)
    # 取其符号
    sign_corr_close_lag_returns_2 = sign(corr_close_lag_returns_2)

    # 第二部分综合结果
    part2 = multiply(decay_rank_combined_long_term_metric, sign_corr_close_lag_returns_2)

    # 最终因子：两部分相加，再进行全市场排名
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()