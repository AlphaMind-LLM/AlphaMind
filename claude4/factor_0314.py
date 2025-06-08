import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_rank, ts_std_dev, ts_delta, signed_power, adv, multiply, add, subtract, divide

def factor_0314(data, **kwargs):
    """
    数学表达式: multiply(subtract(divide(rank(ts_decay_linear(ts_corr(returns, ts_rank(vol, 5), 10), 10)), ts_std_dev(close, 5)), signed_power(ts_delta(vwap, 2), 2)), add(rank(mean_price_oscillation), rank(adv(amount, 10))))
    中文描述: VolWeightedReversalAlpha (成交量加权反转动量阿尔法) 旨在捕捉市场中潜在的短期反转信号，并结合了成交量、波动性、价格趋势以及日内价格波动的多维度信息。该因子通过对以下几个核心部分的整合实现创新性：

    1. **量价相关性衰减反转信号**: 因子分子第一部分 'rank(ts_decay_linear(ts_corr(returns, ts_rank(vol, 5), 10), 10))' 借鉴了 factor_0176 的核心思想，计算了收益率与成交量排名的线性衰减相关性，并进行排名。这部分用于识别近期量价配合下的动量或反转迹象。如果收益率与成交量排名呈正相关，且排名越高，代表量价同向性越强，可能预示动量延续；负相关则可能预示反转。但我们将其与 'ts_std_dev(close, 5)' 相除，引入了近期收盘价的波动性，旨在放大在低波动环境下反转信号的强度，或在面对高波动时对信号进行调整。低波动下，相似的量价反转信号可能更可靠。

    2. **VWAP趋势反向平方加权**: 'signed_power(ts_delta(vwap, 2), 2)' 借鉴了 factor_0206 中 VWAP 变化的思想，但做了创新处理。我们计算了过去2天VWAP变化的平方，并保留了其原始方向（通过 `signed_power` 函数）。这使得VWAP的剧烈变化（无论是上涨还是下跌）对因子有更大的影响，同时通过反向（取负号）来强调与市场共识（VWAP趋势）相反的交易信号，从而捕捉潜在的反转，而非延续动量。例如，当VWAP快速上涨时，我们认为其与反转信号的组合更有价值。

    3. **日内价格波动与成交额的综合驱动**: 'add(rank(mean_price_oscillation), rank(adv(amount, 10)))' 引入了日内价格波动的指标 'mean_price_oscillation'，其定义为 '(high - low) / (add(high, low) / 2 + 0.001)'，衡量日内价格的相对波动幅度。我们对这个波动幅度进行排名，并与过去10天平均成交额的排名进行相加。这部分旨在捕捉市场活跃度，即股票在日常交易中活跃程度以及随趋势而来的流动性。将这两者排名相加，可以综合衡量市场的交易活跃度和资金流入情况，为反转信号提供流动性和市场关注度的验证。

    **综合逻辑**：该因子试图在量价关系稳定的背景下，通过量价相关性识别潜在反转，并结合VWAP的短期反向加速趋势以及日内活跃度和长期成交额的共同推动来强化反转信号。一个高因子值可能表示股票在近期经历了特定的量价配合下的反转信号，且这种反转伴随着一定的市场波动性、VWAP反向趋势的增强以及活跃的市场交易。

    **应用场景**：
    * **短期反转策略**：寻找因子值极端高或低的股票，高值可能预示下跌后的反弹潜力或超涨后的回调风险。
    * **量价与波动性结合**：筛选出那些在特定波动环境下，量价关系呈现反转特征的股票。
    * **趋势逆行者**：识别与主流短期趋势（如VWAP变化）呈现反向加速态势，但同时伴随强劲成交和日内波动的股票，可能代表了资金对现有趋势的反向操作。
    """

    # 1. 量价相关性衰减反转信号部分 (参考 factor_0176)
    # ts_rank(vol, 5)
    ts_rank_vol_5 = ts_rank(data['vol'], d=5)
    # ts_corr(returns, ts_rank(vol, 5), 10)
    corr_returns_vol_rank = ts_corr(data['returns'], ts_rank_vol_5, d=10)
    # ts_decay_linear(corr_returns_vol_rank, 10)
    decay_corr_returns_vol_rank = ts_decay_linear(corr_returns_vol_rank, d=10)
    # rank(decay_corr_returns_vol_rank)
    ranked_decay_corr = rank(decay_corr_returns_vol_rank)

    # ts_std_dev(close, 5)
    close_std_dev = ts_std_dev(data['close'], d=5)
    # 避免除以零或非常小的数，增加一个epsilon
    close_std_dev = add(close_std_dev, 0.001)
    
    # divide(ranked_decay_corr, close_std_dev)
    first_term_numerator = divide(ranked_decay_corr, close_std_dev)

    # 2. VWAP趋势反向平方加权部分 (参考 factor_0206，并创新)
    # ts_delta(vwap, 2)
    delta_vwap = ts_delta(data['vwap'], d=2)
    # signed_power(delta_vwap, 2)
    vwap_signed_power = signed_power(delta_vwap, 2)

    # 3. 日内价格波动与成交额的综合驱动
    # mean_price_oscillation = (high - low) / (add(high, low) / 2 + 0.001)
    mean_price_oscillation_numerator = subtract(data['high'], data['low'])
    mean_price_oscillation_denominator = add(divide(add(data['high'], data['low']), 2), 0.001)
    mean_price_oscillation = divide(mean_price_oscillation_numerator, mean_price_oscillation_denominator)
    
    # rank(mean_price_oscillation)
    ranked_price_oscillation = rank(mean_price_oscillation)

    # adv(amount, 10)
    avg_daily_amount = adv(data['amount'], d=10)
    # rank(avg_daily_amount)
    ranked_avg_amount = rank(avg_daily_amount)
    
    # add(ranked_price_oscillation, ranked_avg_amount)
    second_term_denominator = add(ranked_price_oscillation, ranked_avg_amount)

    # 最终因子值计算
    # subtract(first_term_numerator, vwap_signed_power)
    term_combined_reversal = subtract(first_term_numerator, vwap_signed_power)
    
    # multiply(term_combined_reversal, second_term_denominator)
    factor = multiply(term_combined_reversal, second_term_denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()