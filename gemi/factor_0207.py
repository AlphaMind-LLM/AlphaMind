import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, add, multiply, ts_rank, ts_delta, adv, ts_delay

def factor_0207(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_corr(rank(ts_delta(close, 1)), ts_std_dev(vol, 10), 5), 15) + ts_rank(ts_corr(rank(ts_delta(vwap, 1)), rank(adv20), 5), 15)) * -1)
    中文描述: 该因子旨在捕捉价格动量与成交量波动性、成交均价动量与平均成交额之间的协同关系，并对其进行负向加权。具体来说，它首先计算日收益率（close-close_delay_1）的排名，然后计算该排名与过去10天成交量标准差的相关性，并对该相关性在过去15天内进行排名。同时，它计算VWAP日变化率的排名，以及过去20天平均成交额的排名，并计算这两个排名之间的相关性，之后同样对该相关性在过去15天内进行排名。最后，将这两项排名之和乘以-1。该因子试图识别那些在近期价格动量与成交量波动性之间，以及成交均价动量与平均成交额之间呈现强正相关性，并且这种相关性在近期表现较强（排名较高）的股票，通过负向加权，使低值代表更强的正向协同关系。这可能预示着价格趋势的持续或反转，可用于动量策略或反转策略的识别。
    """

    # 价格动量：ts_delta(close, 1)
    price_delta = ts_delta(data['close'], d=1)
    rank_price_delta = rank(price_delta)

    # 成交量波动性：ts_std_dev(vol, 10)
    vol_std_dev = ts_std_dev(data['vol'], d=10)
    
    # 第一部分：价格动量排名与成交量波动性标准差的相关性
    corr1 = ts_corr(rank_price_delta, vol_std_dev, d=5)
    ts_rank1 = ts_rank(corr1, d=15)

    # VWAP动量：ts_delta(vwap, 1)
    vwap_delta = ts_delta(data['vwap'], d=1)
    rank_vwap_delta = rank(vwap_delta)

    # 平均成交额：adv20
    adv20 = adv(data['vol'], 20)
    rank_adv20 = rank(adv20)

    # 第二部分：VWAP动量排名与平均成交额排名的相关性
    corr2 = ts_corr(rank_vwap_delta, rank_adv20, d=5)
    ts_rank2 = ts_rank(corr2, d=15)

    # 因子表达式：将两部分排名之和乘以-1
    factor = multiply(add(ts_rank1, ts_rank2), -1)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()