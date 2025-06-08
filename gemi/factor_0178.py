import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_rank, ts_arg_min, ts_sum, adv, multiply, divide, add, subtract, max

def factor_0178(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(rank(close), rank(adv(vol, 5)), 10), 7)) - rank(multiply(ts_rank(ts_arg_min(ts_corr(rank(open), rank(adv(amount, 20)), 20), 8), 5), ts_decay_linear(divide(max(high, low), adv(vol, 60)), 9))))
    中文描述: VolConcentration_PriceReversal_Indicator是一个综合性的量价因子，旨在捕捉市场资金的集中度、短期价格反转信号以及市场对极端价格行为的反应。该因子分为两部分计算。第一部分衡量短期价格与小型活跃成交量的相关性及衰减后的排名：计算过去10天收盘价排名与过去5天平均成交量排名之间的相关性，对其进行7日线性衰减后求排名。这部分旨在捕捉短期内价格变动是否与相对较小的、集中性成交量相匹配，可能反映了筹码的集中度。第二部分则结合了开盘价/成交额的长期相关性最小值位置的时间序列排名，以及极端价格与长期成交量的比率衰减池化：计算过去20天开盘价排名与过去20天平均成交额排名之间相关系数的最小值位置，对其进行5日时间序列排名，然后将此结果与（最高价和最低价中的较大值 / 过去60天平均成交量）进行9日线性衰减后的乘积。高因子值表示在短期内价格与集中成交量呈较强正相关（或负相关后的排名异动），同时开盘价与长期成交额相关性的极端点以及极端价格与长期成交量的比率的累积效应较弱。这可能预示着短期价格存在反转的可能性，或者市场资金正在悄然发生转移，从而导致以往的市场表征出现偏差，需要投资者警惕或寻找机会。应用场景包括：1. 短期反转策略：因子值极端时，可能指示市场情绪或资金流动的非理性，从而提供反转交易机会。2. 资金流向洞察：通过结合成交量和成交额的不同时间维度，辅助判断主力资金的介入或撤离。3. 风险预警：协助识别可能由资金集中或市场情绪偏离引发的短期风险。
    """

    # First Part: Short-term Price-Volume Concentration Component
    # 1. Calculate rank(close)
    rank_close = rank(data['close'])
    # 2. Calculate adv(vol, 5)
    adv_vol_5 = adv(data['vol'], d=5)
    # 3. Calculate rank(adv(vol, 5))
    rank_adv_vol_5 = rank(adv_vol_5)
    # 4. Calculate ts_corr(rank(close), rank(adv(vol, 5)), 10)
    corr_close_adv_vol = ts_corr(rank_close, rank_adv_vol_5, d=10)
    # 5. Calculate ts_decay_linear(... , 7)
    decay_corr_close_adv_vol = ts_decay_linear(corr_close_adv_vol, d=7)
    # 6. Calculate rank of the first component
    first_component = rank(decay_corr_close_adv_vol)

    # Second Part: Long-term Open Sentiment and Price-Volume Ratio Decay Component
    # 1. Calculate rank(open)
    rank_open = rank(data['open'])
    # 2. Calculate adv(amount, 20)
    adv_amount_20 = adv(data['amount'], d=20)
    # 3. Calculate rank(adv(amount, 20))
    rank_adv_amount_20 = rank(adv_amount_20)
    # 4. Calculate ts_corr(rank(open), rank(adv(amount, 20)), 20)
    corr_open_adv_amount = ts_corr(rank_open, rank_adv_amount_20, d=20)
    # 5. Calculate ts_arg_min(... , 8)
    arg_min_corr_open_adv_amount = ts_arg_min(corr_open_adv_amount, d=8)
    # 6. Calculate ts_rank(... , 5)
    ts_rank_arg_min = ts_rank(arg_min_corr_open_adv_amount, d=5)

    # 7. Calculate max(high, low)
    max_high_low = max(data['high'], data['low'])
    # 8. Calculate adv(vol, 60)
    adv_vol_60 = adv(data['vol'], d=60)
    # 9. Calculate divide(max(high, low), adv(vol, 60))
    price_vol_ratio = divide(max_high_low, adv_vol_60)
    # 10. Calculate ts_decay_linear(... , 9)
    decay_price_vol_ratio = ts_decay_linear(price_vol_ratio, d=9)

    # 11. Multiply the two sub-components of the second part
    second_component_raw = multiply(ts_rank_arg_min, decay_price_vol_ratio)
    # 12. Rank the second component
    second_component = rank(second_component_raw)

    # Final Factor Calculation
    factor = first_component - second_component

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
