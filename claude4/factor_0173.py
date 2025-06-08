import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_rank, ts_std_dev, ts_delta, multiply, subtract

def factor_0173(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(close, ts_rank(vwap, 10), 5), 5)) - rank(ts_std_dev(ts_delta(open, 1), 10))) * rank((ts_corr(vol, returns, 5)))
    中文描述: AlphaReversalMomentumVolumeStability因子旨在捕捉价格趋势的潜在反转动量，并结合成交量与收益率的短期相关性来评估这种反转信号的可靠性。该因子由两部分组成并相乘。第一部分结合了收盘价与成交量加权平均价时间序列排名的相关性，以及开盘价日差的标准差：具体为，首先计算收盘价与过去10日成交量加权平均价时间序列排名在5日内的相关性，并进行5日线性衰减后进行排序；然后计算开盘价一日差分在10日内的标准差并排序，用前者的排序值减去后者的排序值。这部分旨在识别那些在价格行为上显示一定趋势（或反转）线索，同时开盘价波动相对稳定的股票。第二部分是过去5日量价相关性（成交量与收益率）的排序，旨在衡量交易量对价格变化的驱动或确认作用。整个因子通过结合量价关系、开盘价的波动性以及短期量价配合，旨在识别在量能支持下具有较高反转潜力的股票。高因子值可能预示着潜在的买入机会，可应用于短期趋势交易和超额收益策略。该因子在之前的版本中，IC均值不足0.01，但在不相关的基础上，增加成交量与收益率的相关性，旨在提供更多信息增量，提升因子的预测能力和稳定性。
    """

    # First part: (rank(ts_decay_linear(ts_corr(close, ts_rank(vwap, 10), 5), 5)) - rank(ts_std_dev(ts_delta(open, 1), 10)))
    # 1.1 Calculate ts_rank(vwap, 10)
    vwap_ts_rank_10 = ts_rank(data['vwap'], 10)
    # 1.2 Calculate ts_corr(close, vwap_ts_rank_10, 5)
    corr_close_vwap_rank = ts_corr(data['close'], vwap_ts_rank_10, 5)
    # 1.3 Calculate ts_decay_linear(corr_close_vwap_rank, 5)
    decay_corr = ts_decay_linear(corr_close_vwap_rank, 5)
    # 1.4 Rank decay_corr
    rank_decay_corr = rank(decay_corr, 2)

    # 1.5 Calculate ts_delta(open, 1)
    delta_open_1 = ts_delta(data['open'], 1)
    # 1.6 Calculate ts_std_dev(delta_open_1, 10)
    std_dev_delta_open = ts_std_dev(delta_open_1, 10)
    # 1.7 Rank std_dev_delta_open
    rank_std_dev_delta_open = rank(std_dev_delta_open, 2)

    # 1.8 Subtract the two ranked parts
    part1_factor = subtract(rank_decay_corr, rank_std_dev_delta_open)

    # Second part: rank((ts_corr(vol, returns, 5)))
    # 2.1 Calculate ts_corr(vol, returns, 5)
    corr_vol_returns = ts_corr(data['vol'], data['returns'], 5)
    # 2.2 Rank corr_vol_returns
    part2_factor = rank(corr_vol_returns, 2)

    # Combine the two parts by multiplying
    factor = multiply(part1_factor, part2_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data