import inspect
import numpy as np
from operators import ts_rank, ts_delay, rank, ts_corr, ts_decay_linear, ts_delta, log, adv, abs, multiply, subtract, divide, add, ts_std_dev, ts_scale

def factor_0381(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(multiply(ts_corr(rank(open / ts_delay(close, 1)), rank(returns), 7), ts_std_dev(high - low, 10)), multiply(ts_scale(ts_corr(rank(ts_decay_linear(ts_delta(log(vol), 3), 15)), rank(ts_decay_linear(adv(amount, 50), 15)), 10)), add(ts_rank(ts_std_dev(vwap, 7), 7), multiply(0.5, ts_delay(ts_rank(ts_std_dev(vwap, 7), 7), 1)))))))
    中文描述: MomentumAmplitudeFlowVolatilityFactor是一个创新的复合因子，旨在捕捉开盘跳空/收益率趋势与振幅波动性的结合，以及长期资金流的衰减效应与VWAP作为成本指标波动的双重影响。该因子融合了参考因子0248、0018、0290和0041的精髓，特别是在开盘价与收益率的关系以及资金流的长期趋势衡量上进行了创新性加强。

    核心机制：
    1. 开盘跳空/收益率动量与振幅波动性： 因子第一部分计算了过去7天开盘价与昨日收盘价之比的排名与当日收益率排名之间的相关性，并乘以过去10天日内振幅（high - low）的标准差。`ts_corr(rank(open / ts_delay(close, 1)), rank(returns), 7)`旨在捕捉开盘跳空与价格变动方向的短期一致性。较高的正相关性可能表明开盘情绪与实际价格表现吻合，具有持续性。`ts_std_dev(high - low, 10)`则衡量了日内振幅的波动性，反映市场在这一过程中是平静还是剧烈。这个乘积旨在识别那些开盘趋势与收益率同步且日内波动适中的股票。

    2. 长期衰减资金流与VWAP波动性加权： 因子第二部分借鉴了参考因子0248和0290对量价关系的处理，并延长了其回看周期。它计算了过去15天对数成交量3日差值线性衰减排名与过去50天平均成交额（adv50）线性衰减排名之间的10天相关系数，并进行了标准化处理。`ts_corr(rank(ts_decay_linear(ts_delta(log(vol), 3), 15)), rank(ts_decay_linear(adv(amount, 50), 15)), 10)`旨在追踪更长期的成交量变化与资金流向之间的一致性，有效过滤短期噪音，强调趋势的稳健性。然后，将这个标准化后的相关性与一个VWAP波动性指标进行加权乘积。VWAP波动性指标沿用了前一次迭代的构建方式，由过去7天VWAP标准差的7天排名及其1天滞后排名的加权和 (`add(ts_rank(ts_std_dev(vwap, 7), 7), multiply(0.5, ts_delay(ts_rank(ts_std_dev(vwap, 7), 7), 1)))`) 构成。引入VWAP的波动性是因为VWAP更能反映市场实际的交易成本和日内交易活跃度，其波动性排名能够体现市场围绕平均交易价格的剧烈程度和持续性。这种加权方式旨在识别那些在长期资金流向明确且VWAP波动性较高的股票，这些股票可能存在较强的趋势或者潜在的交易机会。

    3. 最终组合与负排名： 最终的因子值是第一部分（开盘跳空/收益率动量与振幅波动性）和第二部分（长期衰减资金流与VWAP波动性加权）的加和，并对其进行负排名。这意味着因子值越小（负值越大），表明:
    - 开盘跳空/收益率与日内振幅趋势同步，且伴随适中或可预测的波动性。
    - 长期成交量变化与资金流动相关性明确，并持续支撑价格的变动方向，同时伴随VWAP较高的波动性。

    应用场景：
    1. 短期趋势延续或反转： 识别那些开盘趋势和收益率同步，且振幅波动性适中，同时有长期衰减资金流支持，以及VWAP波动性较高的股票。这些股票可能在短期内延续现有趋势或出现有力的反转。
    2. 市场情绪与资金动向洞察： 通过结合开盘跳空、收益率、成交量、成交额和VWAP，全面反映市场情绪与主流资金的动向，判断趋势的健康性和可持续性。
    3. 风险与收益平衡： 振幅波动性部分和VWAP波动性部分有助于评估当前价格变化的剧烈程度，可以在动量捕捉的同时，对风险进行初步衡量。
    4. 多因子组合构建： 作为一个结合趋势、资金流和波动性的复合因子，可以作为多因子模型中的重要组成部分，与其他估值、质量因子结合，形成更稳健的投资组合。
    """

    # Part 1: Open Gap/Returns Momentum and Amplitude Volatility
    # 1. open / ts_delay(close, 1)
    open_gap_ratio = divide(data['open'], ts_delay(data['close'], 1))
    # 2. rank(open / ts_delay(close, 1))
    rank_open_gap_ratio = rank(open_gap_ratio)
    # 3. rank(returns)
    rank_returns = rank(data['returns'])
    # 4. ts_corr(rank(open / ts_delay(close, 1)), rank(returns), 7)
    corr_open_gap_returns = ts_corr(rank_open_gap_ratio, rank_returns, 7)

    # 5. high - low
    amplitude = subtract(data['high'], data['low'])
    # 6. ts_std_dev(high - low, 10)
    std_dev_amplitude = ts_std_dev(amplitude, 10)

    # 7. multiply(ts_corr(rank(open / ts_delay(close, 1)), rank(returns), 7), ts_std_dev(high - low, 10))
    part1 = multiply(corr_open_gap_returns, std_dev_amplitude)

    # Part 2: Long-term Decayed Volume Flow and VWAP Volatility Weighted
    # 1. log(vol)
    log_vol = log(data['vol'])
    # 2. ts_delta(log(vol), 3)
    delta_log_vol = ts_delta(log_vol, 3)
    # 3. ts_decay_linear(ts_delta(log(vol), 3), 15) - Extended lookback
    decayed_delta_log_vol = ts_decay_linear(delta_log_vol, 15)
    # 4. rank(ts_decay_linear(ts_delta(log(vol), 3), 15))
    rank_decayed_delta_log_vol = rank(decayed_delta_log_vol)

    # 5. adv(amount, 50) - Extended lookback
    adv_amount_50 = adv(data['amount'], 50)
    # 6. ts_decay_linear(adv(amount, 50), 15) - Extended lookback
    decayed_adv_amount_50 = ts_decay_linear(adv_amount_50, 15)
    # 7. rank(ts_decay_linear(adv(amount, 50), 15))
    rank_decayed_adv_amount_50 = rank(decayed_adv_amount_50)

    # 8. ts_corr(rank(ts_decay_linear(ts_delta(log(vol), 3), 15)), rank(ts_decay_linear(adv(amount, 50), 15)), 10)
    corr_decayed_vol_adv = ts_corr(rank_decayed_delta_log_vol, rank_decayed_adv_amount_50, 10)
    # 9. ts_scale(ts_corr(...))
    scaled_corr_decayed_vol_adv = ts_scale(corr_decayed_vol_adv)

    # 10. ts_std_dev(vwap, 7)
    std_dev_vwap = ts_std_dev(data['vwap'], 7)
    # 11. ts_rank(ts_std_dev(vwap, 7), 7)
    rank_std_dev_vwap = ts_rank(std_dev_vwap, 7)
    # 12. ts_delay(ts_rank(ts_std_dev(vwap, 7), 7), 1)
    delayed_rank_std_dev_vwap = ts_delay(rank_std_dev_vwap, 1)

    # 13. add(ts_rank(ts_std_dev(vwap, 7), 7), multiply(0.5, ts_delay(ts_rank(ts_std_dev(vwap, 7), 7), 1)))
    weighted_vwap_volatility_rank = add(rank_std_dev_vwap, multiply(0.5, delayed_rank_std_dev_vwap))

    # 14. multiply(scaled_corr_decayed_vol_adv, weighted_vwap_volatility_rank)
    part2 = multiply(scaled_corr_decayed_vol_adv, weighted_vwap_volatility_rank)

    # Final Factor Calculation
    # (-1 * rank(add(Part1, Part2)))
    factor = multiply(-1, rank(add(part1, part2)))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
