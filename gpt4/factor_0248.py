import inspect
import numpy as np
from operators import ts_rank, ts_delay, rank, ts_corr, ts_decay_linear, ts_delta, log, adv, abs, multiply, subtract, divide

def factor_0248(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_delay(rank(open / ts_delay(close, 1)), 2), 5) * ts_corr(rank(ts_decay_linear(ts_delta(log(vol), 3), 10)), rank(ts_decay_linear(adv(amount, 40), 10)), 7) * abs(ts_corr(rank(high - low), rank(returns), 5)))
    中文描述: OpenGapMomentumReversalFlow是一个创新的复合因子，旨在捕捉开盘跳空、量价动量与反转的结合信号。该因子基于以下几个核心机制：

    1. **开盘跳空动量反转趋势：** 该部分计算当日开盘价与前一日收盘价之比的排名，并取其2日滞后的5日时间排名。开盘跳空是一种重要的短期市场情绪指标。`rank(open / ts_delay(close, 1))` 衡量了开盘相对前一日收盘的强度（开盘跳空程度）。对其进行排名，可以平滑极端值的影响，更关注相对表现。`ts_delay(..., 2)` 引入滞后效应，考虑到开盘跳空的影响可能不会立即完全显现。最后，`ts_rank(..., 5)` 捕捉了这种开盘跳空动量反转信号在短期内的趋势和稳定性。较高的值可能预示着强劲的开盘趋势可能出现反转或延续。

    2. **成交量对数差值衰减与资金流动衰减相关性：** 因子第二部分计算了log(成交量)的3日差值，并对其进行10日线性衰减的排名，以捕捉成交量变化的短期动量和其衰减效应。同时，计算40日平均成交额（adv40）的10日线性衰减并排名，以衡量中期资金流量的趋势。这两个衰减排名之间的7日相关性是核心。当相关性为正时，可能意味着成交量活跃度和资金流入或流出趋势趋于一致，表明趋势可能加强；负相关则可能预示着量价背离，可能出现反转。

    3. **振幅与收益率相关性的绝对值：** 因子引入了日内振幅（high - low）与当日收益率这二者排名的5日相关性的绝对值。这部分旨在捕捉市场波动的强度与价格变动方向之间的关联强度。高绝对值可能意味着市场在剧烈波动中展现出强烈的单边趋势，或者在波动中酝酿反转。

    最终的因子值是上述三部分指标的乘积，并取负。因子值越小（负值越大），表明：
    - 开盘跳空趋势可能出现反转或者强劲的延续信号。
    - 成交量变化与资金流动之间存在特定（正向或负向）的协同关系，驱动市场行为。
    - 市场波动与收益率变动方向之间存在强烈的关联性。

    **应用场景：**
    1. **短期反转与动量策略：** 结合开盘跳空、资金流和量价关系来识别短期内可能出现趋势反转或加速的交易机会。
    2. **市场情绪洞察：** 通过量价关系的动态变化，判断市场是处于高度亢奋、恐慌还是理性状态，辅助判断超买超卖。
    3. **日内交易信号辅助：** 虽然是日线因子，但其对开盘价和日内振幅的敏感性使其在日内交易策略中亦可作为辅助参考，帮助交易者判断开盘后的趋势延续或反转强度。
    """

    # Part 1: Open Gap Momentum Reversal Trend
    # 1. open / ts_delay(close, 1)
    open_gap = divide(data['open'], ts_delay(data['close'], 1))
    # 2. rank(open / ts_delay(close, 1))
    rank_open_gap = rank(open_gap)
    # 3. ts_delay(rank(open / ts_delay(close, 1)), 2)
    delayed_rank_open_gap = ts_delay(rank_open_gap, 2)
    # 4. ts_rank(ts_delay(rank(open / ts_delay(close, 1)), 2), 5)
    part1 = ts_rank(delayed_rank_open_gap, 5)

    # Part 2: Decayed Log Volume Delta and Decayed ADVM Correlation
    # 1. log(vol)
    log_vol = log(data['vol'])
    # 2. ts_delta(log(vol), 3)
    delta_log_vol = ts_delta(log_vol, 3)
    # 3. ts_decay_linear(ts_delta(log(vol), 3), 10)
    decayed_delta_log_vol = ts_decay_linear(delta_log_vol, 10)
    # 4. rank(ts_decay_linear(ts_delta(log(vol), 3), 10))
    rank_decayed_delta_log_vol = rank(decayed_delta_log_vol)

    # 5. adv(amount, 40)
    adv_amount_40 = adv(data['amount'], 40)
    # 6. ts_decay_linear(adv(amount, 40), 10)
    decayed_adv_amount_40 = ts_decay_linear(adv_amount_40, 10)
    # 7. rank(ts_decay_linear(adv(amount, 40), 10))
    rank_decayed_adv_amount_40 = rank(decayed_adv_amount_40)

    # 8. ts_corr(rank(ts_decay_linear(ts_delta(log(vol), 3), 10)), rank(ts_decay_linear(adv(amount, 40), 10)), 7)
    part2 = ts_corr(rank_decayed_delta_log_vol, rank_decayed_adv_amount_40, 7)

    # Part 3: Absolute Amplitude and Returns Correlation
    # 1. high - low
    amplitude = subtract(data['high'], data['low'])
    # 2. rank(high - low)
    rank_amplitude = rank(amplitude)
    # 3. rank(returns)
    rank_returns = rank(data['returns'])
    # 4. ts_corr(rank(high - low), rank(returns), 5)
    corr_amp_returns = ts_corr(rank_amplitude, rank_returns, 5)
    # 5. abs(ts_corr(rank(high - low), rank(returns), 5))
    part3 = abs(corr_amp_returns)

    # Final Factor Calculation
    # (-1 * Part1 * Part2 * Part3)
    factor = multiply(multiply(multiply(-1, part1), part2), part3)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
