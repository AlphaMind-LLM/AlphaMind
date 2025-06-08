import inspect
from Deepseekv3.operators import sign, ts_delta, ts_corr, rank, ts_delay, multiply, add, subtract, ts_rank

def factor_0335(data, **kwargs):
    """
    数学表达式: (sign(ts_delta(vol, 3)) * ts_corr(high + low, close, 7)) - (ts_rank(rank(vwap - ts_delay(vwap, 1)), 5) * ts_rank(rank(open), 10))
    中文描述: 本因子旨在捕捉短期成交量变化方向与价格波动的一致性，同时结合VWAP动量排名与开盘价排名的关系，以识别市场动能的潜在转向。第一部分，通过计算过去3天成交量的变化方向，并与过去7天最高价与最低价均值和收盘价的相关性相乘，衡量成交量异动与价格真实波动的协同效应。这一部分借鉴了factor_0149中成交量方向和高低价与收盘价相关性的思想，但引入了更高和更低的价格信息，并调整了时间周期。第二部分，计算VWAP日内动量（VWAP减去前一日VWAP）的排名在过去5天的时序排名，反映了短期VWAP趋势的持续性。同时，计算开盘价排名在过去10天的时序排名，反映了开盘价的相对强度持续性。然后将这两个时序排名相乘。这一部分借鉴了factor_0149的VWAP动量思，以及factor_0003和factor_0061中对`rank`和`ts_rank`的有效应用。最后，将第一部分结果减去第二部分结果。高因子值可能预示着短期成交量与价格动量的一致性较强，且VWAP动能和开盘价的相对强度持续性出现背离（例如VWAP动能持续性强，但开盘价却相对弱势），这可能预示着市场顶部或底部形成，或者趋势的加速衰竭。反之，低因子值可能暗示市场信号的紊乱，或预示着反转机会。该因子可用于捕捉短期动量和反转的混合信号，尤其适用于识别趋势中的潜在转折点。
    """

    # 第一部分：成交量变化方向与高低均价-收盘价相关性
    # 1. 计算 ts_delta(vol, 3)
    delta_vol_3 = ts_delta(data['vol'], 3)
    # 2. 计算 sign(ts_delta(vol, 3))
    sign_delta_vol = sign(delta_vol_3)
    # 3. 计算 (high + low)
    high_low_sum = add(data['high'], data['low'])
    # 4. 计算 ts_corr(high + low, close, 7)
    corr_high_low_close_7 = ts_corr(high_low_sum, data['close'], 7)
    # 5. 将前两项相乘: (sign(ts_delta(vol, 3)) * ts_corr(high + low, close, 7))
    term1 = multiply(sign_delta_vol, corr_high_low_close_7)

    # 第二部分：VWAP动量排名时序排名 * 开盘价排名时序排名
    # 1. 计算 (vwap - ts_delay(vwap, 1))
    vwap_momentum = subtract(data['vwap'], ts_delay(data['vwap'], 1))
    # 2. 计算 rank(vwap - ts_delay(vwap, 1))
    rank_vwap_momentum = rank(vwap_momentum)
    # 3. 计算 ts_rank(rank(vwap - ts_delay(vwap, 1)), 5)
    ts_rank_vwap_momentum_5 = ts_rank(rank_vwap_momentum, d=5)

    # 4. 计算 rank(open)
    rank_open = rank(data['open'])
    # 5. 计算 ts_rank(rank(open), 10)
    ts_rank_open_10 = ts_rank(rank_open, d=10)

    # 6. 将两部分时序排名相乘: (ts_rank(rank(vwap - ts_delay(vwap, 1)), 5) * ts_rank(rank(open), 10))
    term2 = multiply(ts_rank_vwap_momentum_5, ts_rank_open_10)

    # 最终因子：两部分相减
    factor = subtract(term1, term2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()