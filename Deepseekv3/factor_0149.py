import inspect
from Deepseekv3.operators import sign, ts_delta, ts_corr, rank, ts_delay, multiply, add, subtract

def factor_0149(data, **kwargs):
    """
    数学表达式: ((sign(ts_delta(vol, 2)) * ts_corr(high, close, 5)) + rank(ts_delta(vwap - ts_delay(vwap, 1), 3)))
    中文描述: 本因子旨在捕捉短期成交量变化方向、高低价与收盘价的协同性以及VWAP价格动量的复合效应。首先，计算过去2天成交量的变化方向，并与过去5天最高价和收盘价的相关性相乘，以此衡量成交量异动与价格真实波动的关联。其次，计算VWAP与滞后一日VWAP的差值在过去3天的变化量，并对该变化量进行排序，反映了短期成交量加权平均价的动能趋势。最后，将两个部分相加，形成最终的因子值。该因子值较高可能预示着强烈的市场趋势协同（成交量与价格波动同向，且VWAP动能强劲），预示着股价在短期内可能延续当前趋势。反之，较低的因子值可能暗示市场信号的紊乱或趋势的衰竭。可以用于筛选短期趋势延续性较好的股票，作为动量策略的辅助信号，或者与其他反转因子结合，识别趋势反转的早期迹象。
    应用场景：
    1. 识别短期趋势延续性较好的股票，作为动量策略的辅助信号。
    2. 与反转因子结合，识别趋势反转的早期迹象。
    3. 用于短线交易择时，寻找可能继续上涨或下跌的标的。
    """
    # 第一部分：成交量变化方向与高低价-收盘价相关性
    # 1. 计算 ts_delta(volume, 2)
    delta_vol_2 = ts_delta(data['vol'], 2)
    # 2. 计算 sign(ts_delta(volume, 2))
    sign_delta_vol = sign(delta_vol_2)
    # 3. 计算 ts_corr(high, close, 5)
    corr_high_close_5 = ts_corr(data['high'], data['close'], 5)
    # 4. 将前两项相乘: (sign(ts_delta(vol, 2)) * ts_corr(high, close, 5))
    term1 = multiply(sign_delta_vol, corr_high_close_5)

    # 第二部分：VWAP动量变化排序
    # 1. 计算 ts_delay(vwap, 1)
    delayed_vwap_1 = ts_delay(data['vwap'], 1)
    # 2. 计算 (vwap - ts_delay(vwap, 1))
    vwap_diff = subtract(data['vwap'], delayed_vwap_1)
    # 3. 计算 ts_delta((vwap - ts_delay(vwap, 1)), 3)
    delta_vwap_diff_3 = ts_delta(vwap_diff, 3)
    # 4. 计算 rank(ts_delta((vwap - ts_delay(vwap, 1)), 3))
    rank_delta_vwap_diff = rank(delta_vwap_diff_3, rate=2)

    # 最终因子：两部分相加
    factor = add(term1, rank_delta_vwap_diff)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()