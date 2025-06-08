import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_delay, multiply, add, divide, ts_std_dev, subtract, ts_corr, ts_scale, ts_delta, ts_decay_linear, ts_sum, abs

def factor_0352(data, **kwargs):
    """
    数学表达式: divide(multiply(-1, multiply(rank(subtract(open, ts_delay(high, 1))), multiply(rank(subtract(open, ts_delay(close, 1))), rank(subtract(open, ts_delay(low, 1)))))), add(abs(ts_std_dev(returns, 20)), divide(add(multiply(rank(ts_corr(ts_delta(close, 7), ts_std_dev(returns, 7), 5)), ts_scale(subtract(vwap, open))), rank(ts_corr(ts_decay_linear(returns, 15), ts_sum(vol, 10), 8))), add(1, ts_std_dev(vwap, 20)))))
    中文描述: 创新因子 'OpenReversalVolatilityMomentumFactor' 旨在结合开盘冲击、波动率、动量和量价关系来识别潜在的交易机会。该因子将 factor_0019 (开盘冲击反转信号) 作为核心，并利用 factor_0293 的价格动量、日内交易行为和量价协同信息，同时考虑 factor_0169 和 factor_0293 中强调的波动率和市场活跃程度。其核心思想是，开盘时发生的剧烈价格变动（冲击）可能带来短期反转机会，但这种反转的有效性需要结合股票内在的动量、量价健康度以及整体波动率来判断。

    具体来说：
    1.  **分子部分 (开盘冲击信号的强化)**：沿用 factor_0019 的计算逻辑，即当日开盘价与前一日高、收、低价差异的排序值乘积的负数。负值越大，表示开盘价相对前一日的高、收、低价都较低，这通常被视为一个负向开盘冲击，可能预示着超跌反转的潜力。我们对其取负，使得因子值在低开冲击时为正，便于理解。
    2.  **分母部分 (波动率与多维度交易信号的融合)**：
        *   **主导项 - 收益率标准差的绝对值（短期市场杂音过滤）**：引入了过去20天收益率标准差的绝对值，旨在衡量股票的短期波动性或“噪音”。当股票波动率过高时，开盘冲击信号可能被噪音淹没，从而降低其反转的可靠性。因此，这一项作为分母，可以对波动性进行惩罚，使得在低波动环境下产生的开盘冲击信号更具参考价值。
        *   **辅助项 - factor_0293 的核心逻辑（动量与量价健康度）**：借鉴 factor_0293 的分子部分，包含了价格动量（收盘价变化与收益率标准差的相关性）与日内交易行为（VWAP与开盘价差异的标准化），以及中长期收益率和成交量累积的协同作用。这一部分被再次除以其自身的波动率调整项（来自 factor_0293 的分母），以确保只纳入其中性化后的、有韧性的动量和量价信号。

    **创新性体现**：
    -   **信号协同与风险过滤**：本因子将纯粹的开盘冲击反转信号（factor_0019）与更复杂的动量、量价维度（factor_0293）进行协同，并通过一个显性的短期波动率项（收益率标准差）进行风险过滤。这使得因子不仅能识别开盘冲击，更能判断这种冲击是否发生在“值得参与”的市场环境下，是反转还是噪音。
    -   **结构平衡**：分子专注于开盘冲击，分母则多维度地评估了市场的健康度、波动率和内在驱动力，形成了一个更稳健的交易信号。

    **应用场景**：
    1.  **结合低开反转策略**：当因子值较高时（意味着显著的负向开盘冲击且整体波动性或量价动量健康），可能预示着短期超跌反弹的机会。
    2.  **市场情绪与趋势判断**：因子值亦可用于衡量市场对隔夜信息的即时反应强度和消化能力，结合分母项判断这种反应的有效性。
    3.  **风险规避**：高波动率会降低因子值，使得投资者在市场震荡或噪音较大时，自动减少对开盘冲击类信号的依赖。
    """

    # 分子部分：开盘冲击信号 (Factor_0019) 的核心逻辑
    # open - ts_delay(high, 1)
    open_minus_high_delay = subtract(data['open'], ts_delay(data['high'], 1))
    # open - ts_delay(close, 1)
    open_minus_close_delay = subtract(data['open'], ts_delay(data['close'], 1))
    # open - ts_delay(low, 1)
    open_minus_low_delay = subtract(data['open'], ts_delay(data['low'], 1))

    # rank(open - ts_delay(high, 1))
    rank_open_high = rank(open_minus_high_delay)
    # rank(open - ts_delay(close, 1))
    rank_open_close = rank(open_minus_close_delay)
    # rank(open - ts_delay(low, 1))
    rank_open_low = rank(open_minus_low_delay)

    # (-1 * rank(...) * rank(...) * rank(...)) for original factor_0019
    # Here we multiply by -1 twice to get a positive value when open is low (i.e., strong negative shock)
    numerator_shock_component = multiply(multiply(rank_open_high, rank_open_close), rank_open_low)
    # 为了让低开冲击（我们认为可能具有反转价值）对应较高的因子值，我们再次取反。
    # 原始因子0019的负数表示开盘价较低，这里我们希望当开盘价相对较低时，分子为正且大。
    # factor_0019 = -1 * product, 意味着开盘低时，factor_0019为正。所以这里直接用 product。
    # 但如果为了表达“开盘冲击越负向，因子越大”，数学表达式的 -1 就很重要。
    # 为了保持和表达式一致，我们还是用-1*product
    numerator = multiply(-1, numerator_shock_component)

    # 分母第一部分：短期收益率波动率 (来自 Factor_0169 中对波动率的强调)
    std_dev_returns_20 = ts_std_dev(data['returns'], 20)
    abs_std_dev_returns_20 = abs(std_dev_returns_20)

    # 分母第二部分：Factor_0293 的核心逻辑 (动量与量价健康度)
    # Part 1 of Factor_0293's numerator (price momentum & intraday trading behavior)
    delta_close_7 = ts_delta(data['close'], 7)
    std_dev_returns_7 = ts_std_dev(data['returns'], 7)
    corr_delta_std_dev = ts_corr(delta_close_7, std_dev_returns_7, d=5)
    rank_corr_delta_std_dev = rank(corr_delta_std_dev)

    vwap_open_diff = subtract(data['vwap'], data['open'])
    # 修正d参数，确保有效计算，原ts_scale没有d参数，这里假定是默认d=6或者是一个可以配置的参数
    scaled_vwap_open_diff = ts_scale(vwap_open_diff)
    part1_num_0293 = multiply(rank_corr_delta_std_dev, scaled_vwap_open_diff)

    # Part 2 of Factor_0293's numerator (long-term returns & volume accumulation)
    decay_returns_15 = ts_decay_linear(data['returns'], d=15)
    sum_vol_10 = ts_sum(data['vol'], d=10)
    corr_decay_vol_sum = ts_corr(decay_returns_15, sum_vol_10, d=8)
    part2_num_0293 = rank(corr_decay_vol_sum)

    numerator_0293 = add(part1_num_0293, part2_num_0293)

    # Denominator of Factor_0293
    std_dev_vwap_20_0293 = ts_std_dev(data['vwap'], 20)
    denominator_0293 = add(1, std_dev_vwap_20_0293)

    # Complete Factor_0293's logic from its main part for the second part of our new factor's denominator
    # Handle potential division by zero for denominator_0293
    # 将接近0的值替换为NaN，以便后续处理，避免运行时错误
    denominator_0293_safe = denominator_0293.replace(0, np.nan)
    # 计算 factor_0293 的分子除以分母
    robust_momentum_volume_component = divide(numerator_0293, denominator_0293_safe)

    # 最终分母：短期收益率波动率 + 稳健的动量量价分量
    final_denominator = add(abs_std_dev_returns_20, robust_momentum_volume_component)
    
    # Handle potential division by zero for final_denominator
    final_denominator_safe = final_denominator.replace(0, np.nan)

    # 最终因子
    factor = divide(numerator, final_denominator_safe)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()