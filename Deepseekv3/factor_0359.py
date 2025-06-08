import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_sum, ts_delta, sign, ts_std_dev, ts_delay, add, multiply, log, subtract, \
    ts_rank, signed_power, divide

def factor_0359(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_corr(ts_decay_linear(rank(close - ts_delay(close, 1)), 10), ts_decay_linear(log(ts_sum(vol, 20)), 10), 20), multiply(signed_power(ts_std_dev(high - low, 10), 0.75), sign(ts_delta(close, 5)))), multiply(divide(ts_sum(turnover_ratio, 5), ts_std_dev(returns, 15)), ts_rank(vwap - ts_delay(vwap, 2), 12))))
    中文描述: 本创新因子“动态波动趋势因子”融合了多周期量价动量、情绪驱动波动率以及短期收益波动效率指标，旨在捕捉市场中更深层次的趋势和潜在反转机会。其核心创新点在于：
    1. **优化的量价协同动量：** 参考factor_0329，将短期价格动量（`rank(close - ts_delay(close, 1))`）和成交量衰减（`log(ts_sum(vol, 20))`）的线性衰减周期调整至10天，并将其相关性计算周期优化至20天。此调整旨在更平滑地反映中短期量价关系的强度，兼顾短期爆发性和中期趋势的稳定性。通过扩大窗口，降低了对超短期波动的敏感性，提高了因子的鲁棒性。
    2. **情绪驱动波动率与趋势协同：** 借鉴factor_0000和factor_0329的波动率思路，采用10日日内振幅标准差的0.75次幂（`signed_power(ts_std_dev(high - low, 10), 0.75)`），此非线性变换旨在对不同幅度的波动给予更精细的权重。同时，将其与5日收盘价变化的符号（`sign(ts_delta(close, 5))`）相乘，旨在判断当前波动率是否伴随着更明确的中期趋势方向，从而更好地捕捉情绪驱动的趋势延续或加速，而非随机噪音。
    3. **短期收益波动效率与VWAP趋势：** 借鉴前几次反馈的思路，但进行了优化。计算5日换手率之和与15日收益率标准差的比值（`divide(ts_sum(turnover_ratio, 5), ts_std_dev(returns, 15))`）。这个比值旨在衡量短期成交活跃度相对于其收益波动性的“效率”指标，能够更好地识别短期成交量的有效性，过滤掉不稳定的成交。该指标与`ts_rank(vwap - ts_delay(vwap, 2), 12)`相乘，后者衡量当前VWAP相对于2日前VWAP的偏离，并进行12日排名。VWAP的滞后差分可以捕捉到更微弱但持续的趋势信号，结合排名则能衡量这种趋势的强度。这部分旨在评估在特定收益波动模式下，市场资金流入流出的短期效率是否得到了成交量加权平均价趋势的有效支撑。
    4. **综合加和与排名优化：** 将上述两个优化后的部分进行加和，并对最终结果进行全市场排名。这种设计使得因子能够综合考虑不同时间尺度和不同市场动力学（趋势、情绪、效率）的信号，形成一个更为鲁棒和富有信息量的复合因子。因子值越高，可能预示着股票具备更强的中长期量价驱动动能、更明确的情绪推升以及更高效的短期资金流动，从而提升其未来超额收益的潜力。
    """

    # 第一部分：量价协同动量与情绪驱动波动率
    # 1日收盘价变化率的排名，并进行10天线性衰减
    delta_close_1 = subtract(data['close'], ts_delay(data['close'], 1))
    rank_delta_close_1 = rank(delta_close_1)
    decay_rank_delta_close_1 = ts_decay_linear(rank_delta_close_1, 10)

    # 20日累计成交量的对数，并进行10天线性衰减
    log_sum_vol_20 = log(ts_sum(data['vol'], 20))
    decay_log_sum_vol_20 = ts_decay_linear(log_sum_vol_20, 10)

    # 计算两者20天内的相关性
    corr_price_vol_synergy = ts_corr(decay_rank_delta_close_1, decay_log_sum_vol_20, 20)

    # 10日日内振幅标准差的0.75次幂
    high_minus_low = subtract(data['high'], data['low'])
    std_dev_high_low_10 = ts_std_dev(high_minus_low, 10)
    signed_power_std_dev_h_l = signed_power(std_dev_high_low_10, 0.75)

    # 5日收盘价变化的符号
    sign_delta_close_5 = sign(ts_delta(data['close'], 5))

    # 情绪驱动波动率与趋势协同
    volatility_trend_synergy = multiply(signed_power_std_dev_h_l, sign_delta_close_5)

    # 第一部分综合结果
    part1 = multiply(corr_price_vol_synergy, volatility_trend_synergy)

    # 第二部分：短期收益波动效率与VWAP趋势
    # 5日换手率之和
    sum_turnover_ratio_5 = ts_sum(data['turnover_ratio'], 5)

    # 15日收益率标准差
    std_dev_returns_15 = ts_std_dev(data['returns'], 15)

    # 计算短期收益波动效率
    turnover_returns_efficiency = divide(sum_turnover_ratio_5, std_dev_returns_15)

    # 当前VWAP与2日前VWAP的偏离，并进行12天排名
    vwap_minus_delay_vwap_2 = subtract(data['vwap'], ts_delay(data['vwap'], 2))
    rank_vwap_deviation_12 = ts_rank(vwap_minus_delay_vwap_2, 12)
    
    # 第二部分综合结果
    part2 = multiply(turnover_returns_efficiency, rank_vwap_deviation_12)

    # 最终因子：两部分相加，再进行全市场排名
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
