import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_std_dev, ts_sum, add, multiply, divide, log, abs, ts_rank

def factor_0343(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_corr(rank(ts_delta(vwap, 5)), rank(ts_decay_linear(volume, 7)), 12), 6) + log(ts_std_dev(rank(add(high, close)), 10) / ts_sum(abs(ts_delta(volume, 1)), 5)))
    中文描述: 本因子旨在捕捉市场由价格动量与成交量流动性变化驱动的短期反转信号，并结合价格波动性与成交量变动幅度进行调整。因子前半部分通过计算过去5天vwap的差值的排名与过去7天成交量线性衰减的排名，然后计算这两个排名在过去12天内的相关性，并对该相关性在过去6天内进行时间排名后取负值。这旨在识别价格动量与成交量流动性之间的反向关系及其稳健性，捕捉市场超买或超卖的迹象。因子后半部分计算最高价与收盘价之和的排名在过去10天内的标准差，除以过去5天成交量绝对差值的总和，并取自然对数。这旨在捕捉加权价格的波动性，并将其与短期内成交量活跃度的变化幅度进行非线性关联，以识别市场异常波动模式。最后，将两部分相加。当因子值较低（负值较大）时，可能预示着价格动量与成交量流动性呈现强负相关且此关系是相对稳定的，同时加权后的价格波动性适中且成交量变化活跃度高，这可能暗示市场超卖或超买，存在短期反转。
    """

    # Part 1: Price Momentum & Volume Flow Relationship
    # Calculate rank(ts_delta(vwap, 5))
    rank_vwap_delta = rank(ts_delta(data['vwap'], d=5))

    # Calculate rank(ts_decay_linear(volume, 7))
    rank_decayed_volume = rank(ts_decay_linear(data['vol'], d=7))

    # Calculate ts_corr(rank_vwap_delta, rank_decayed_volume, 12)
    corr_part = ts_corr(rank_vwap_delta, rank_decayed_volume, d=12)

    # Calculate -1 * ts_rank(corr_part, 6)
    part1 = multiply(-1, ts_rank(corr_part, d=6))

    # Part 2: Volatility & Volume Change Amplitude
    # Calculate rank(add(high, close))
    rank_high_plus_close = rank(add(data['high'], data['close']))

    # Calculate ts_std_dev(rank(add(high, close)), 10)
    std_dev_rank_high_plus_close = ts_std_dev(rank_high_plus_close, d=10)

    # Calculate ts_sum(abs(ts_delta(volume, 1)), 5) (capturing volume change amplitude)
    sum_abs_delta_volume = ts_sum(abs(ts_delta(data['vol'], d=1)), d=5)

    # Calculate log(ts_std_dev(...) / ts_sum(...))
    # Add a small epsilon to the denominator to avoid log(0) or division by zero
    epsilon = 1e-6
    part2 = log(divide(std_dev_rank_high_plus_close, add(sum_abs_delta_volume, epsilon)))

    # Final Factor
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()