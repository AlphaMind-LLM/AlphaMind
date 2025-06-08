import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_rank, adv, multiply

def factor_0156(data, **kwargs):
    """
    数学表达式: ((rank(ts_corr(ts_decay_linear(high, 15), ts_decay_linear(adv120, 15), 9)) < rank(ts_corr(ts_rank(close, 7), ts_rank(vol, 7), 5))) * -1)
    中文描述: DynamicSentimentTrend因子旨在捕捉市场情绪与趋势的动态变化，特别是价格极端表现和长期资金流的结合。该因子分为两部分进行比较：第一部分，它计算过去15天内，最高价的线性衰减序列与120日平均成交额的线性衰减序列之间的9日相关性排名。这里，衰减序列赋予近期数据更高权重，旨在捕捉短期内价格上涨（由最高价驱动）与长期资金活跃度（由adv120反映）的协同或背离。第二部分，它计算收盘价的7日时间排名与成交量的7日时间排名之间的5日相关性排名。这部分关注短期内价格变动和成交量活跃度之间的常规量价关系。最后，如果第一部分相关性的排名小于第二部分相关性的排名，则因子值为-1，否则为0。当因子值为-1时，可能预示着短期内由极端价格驱动的趋势与长期资金流的增强结合，同时短期量价关系相对稳定，这可能暗示着趋势的强化或潜在的突破。本因子可用于识别潜在的趋势延续或转折点，适用于趋势跟踪或反转策略。参数包括'd_decay_corr_long' (15) 控制衰减相关性计算周期，'d_corr_decay_window' (9) 控制衰减序列相关性窗口，'d_ts_rank_short' (7) 控制短期时间排名周期，以及'd_corr_ts_rank_window' (5) 控制短期时间排名相关性窗口。
    """

    # First part: Long-term sentiment and trend (High price and long-term volume)
    # Calculate adv120 (120-day average daily turnover)
    data['adv120'] = adv(data['vol'], 120)

    # Calculate linearly decaying series for high and adv120 over 15 days
    decay_high = ts_decay_linear(data['high'], d=15)
    decay_adv120 = ts_decay_linear(data['adv120'], d=15)

    # Calculate 9-day correlation between the decaying series
    corr_decay_long = ts_corr(decay_high, decay_adv120, d=9)

    # Rank the long-term correlation
    rank_corr_decay_long = rank(corr_decay_long)

    # Second part: Short-term price and volume relationship (typical momentum-volume)
    # Calculate 7-day time rank for close and volume
    ts_rank_close = ts_rank(data['close'], d=7)
    ts_rank_vol = ts_rank(data['vol'], d=7)

    # Calculate 5-day correlation between the time ranks
    corr_ts_rank_short = ts_corr(ts_rank_close, ts_rank_vol, d=5)

    # Rank the short-term correlation
    rank_corr_ts_rank_short = rank(corr_ts_rank_short)

    # Compare the ranks
    condition = (rank_corr_decay_long < rank_corr_ts_rank_short)
    factor = condition.astype(int) * -1

    # Clean up intermediate columns
    del data['adv120']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()