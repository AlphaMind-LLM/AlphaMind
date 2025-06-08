import inspect
import numpy as np
from operators import add, ts_delta, ts_corr, ts_rank, ts_decay_linear, adv, multiply, subtract

def factor_0205(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_rank(ts_decay_linear(ts_corr(ts_delta(add(high, close), 3), ts_delta(vol, 3), 10.0), 15.0), 20.0), -1.0), ts_corr(ts_rank(vwap, 7.0), ts_rank(adv(vol, 7.0), 7.0), 12.0))
    中文描述: Adaptive Volume Price Divergence (AVPD) 因子旨在捕捉短期价格与成交量变动趋势的动态负相关性，并通过线性衰减和平滑处理，提升对市场非理性行为的捕捉灵敏度。该因子在优化前次因子基础上，进一步调整了价格变量和时间周期，以更精细地捕捉市场异动。左侧部分计算过去3天(最高价+收盘价)变化量与过去3天成交量变化量在过去10天内的相关性，然后对该相关性经过15天线性衰减处理，再对衰减后的值在过去20天进行时间序列排名，最后取负数。这部分旨在识别那些在短期内，价格大幅异动与成交量变动呈反向同步的股票，即价格急剧上涨时成交量却萎缩，或价格急剧下跌时成交量却异常放大，因子值越负（排名越靠前）可能代表这种“价量背离”现象越显著，暗示市场情绪的高度复杂性和潜在的非理性交易。右侧部分是成交量加权平均价和过去7天平均成交额在过去12天内的相关性。这部分旨在衡量短期内价量关系的联动强度，正相关表示价量同向，负相关表示价量反向。最终因子值是左侧（代表经过衰减平滑的短期价量反向协动性）减去右侧（代表短期价量联动强度），旨在突出那些在短期内出现显著价量背离且这种背离经过平滑处理后仍具有持续性的股票。应用场景：1. 异常行为捕捉：当因子值较高时（越负），可能预示着短期市场存在较强的不确定性或非理性行为，例如高位放量滞涨或缩量上涨，可能暗示市场对当前价格趋势的认可度不高，存在修正风险。2. 潜在反转信号：结合左侧的平滑逆相关信号和右侧的价量联动强度，如果出现高波动下的量价逆相关性（左侧负排名绝对值大）且短期价量相关性较低或为负（右侧值小或为负），可能预示着趋势的潜在反转或市场流动性出现问题。3. 风险识别：识别那些价格上涨但成交量不足，或者价格下跌但成交量异常放大的股票，可能预示着潜在的风险。相对于上次因子，本因子将价格指标改为(high+close)的delta，结合了盘中最高价和收盘价的综合变动，更全面地捕捉价格动态；同时，左侧部分增加了线性衰减和平滑处理，使其对瞬时噪音更鲁棒，提高了因子刻画“价量背离”现象的稳定性。右侧部分简化为短期价量相关性，旨在提供一个更直接的短期价量联动参考，而非长短期背离，以避免过于复杂的逻辑可能带来的噪声和不稳定。
    """

    # Left part: multiply(ts_rank(ts_decay_linear(ts_corr(ts_delta(add(high, close), 3), ts_delta(vol, 3), 10.0), 15.0), 20.0), -1.0)

    # 1. Calculate add(high, close)
    high_plus_close = add(data['high'], data['close'])

    # 2. Calculate ts_delta(add(high, close), 3)
    delta_high_plus_close = ts_delta(high_plus_close, d=3)

    # 3. Calculate ts_delta(vol, 3)
    delta_vol = ts_delta(data['vol'], d=3)

    # 4. Calculate ts_corr(delta_high_plus_close, delta_vol, 10.0)
    corr_delta_price_vol = ts_corr(delta_high_plus_close, delta_vol, d=10.0)

    # 5. Calculate ts_decay_linear(corr_delta_price_vol, 15.0)
    decayed_corr = ts_decay_linear(corr_delta_price_vol, d=15.0)

    # 6. Calculate ts_rank(decayed_corr, 20.0)
    ranked_decayed_corr = ts_rank(decayed_corr, d=20.0)

    # 7. Multiply by -1
    left_component = multiply(ranked_decayed_corr, -1.0)

    # Right part: ts_corr(ts_rank(vwap, 7.0), ts_rank(adv(vol, 7.0), 7.0), 12.0)

    # 1. Calculate adv(vol, 7.0)
    adv_vol_7 = adv(data['vol'], d=7.0)

    # 2. Calculate ts_rank(vwap, 7.0)
    ts_rank_vwap_7 = ts_rank(data['vwap'], d=7.0)

    # 3. Calculate ts_rank(adv_vol_7, 7.0)
    ts_rank_adv_7 = ts_rank(adv_vol_7, d=7.0)

    # 4. Calculate ts_corr(ts_rank_vwap_7, ts_rank_adv_7, 12.0)
    right_component = ts_corr(ts_rank_vwap_7, ts_rank_adv_7, d=12.0)

    # Final factor: subtract(left_component, right_component)
    factor = subtract(left_component, right_component)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
