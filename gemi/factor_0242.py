import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_delta, ts_std_dev, ts_corr, sign, add, subtract

def factor_0242(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_delta(vwap - close, 9.2), 9.2), ts_std_dev(vol, 40)))) + (sign(ts_corr(high, ts_delta(low, 5), 12.8)))
    描述: VolPriceStdDevReversal因子旨在通过结合成交量加权平均价(VWAP)与收盘价的短期相对强度、成交量的波动性以及高低点价格变化之间的相关性，来捕捉潜在的市场反转机会。该因子由两大部分构成：

    第一部分深入分析价格的内部结构和成交量波动。它首先计算VWAP与收盘价之差的短期差分 (ts_delta(vwap - close, 9.2))，这反映了价格重心相对于收盘价的短期变化趋势。然后对这个差分应用线性衰减 (ts_decay_linear(..., 9.2))，赋予近期变化更大的权重，以捕捉短期动能的衰减或形成。同时，计算长期成交量的标准差 (ts_std_dev(vol, 40))，用以衡量成交量的活跃度和不确定性。将这两者相加，再进行排名，旨在识别那些VWAP与收盘价短期偏离且成交量波动较大的股票，这可能预示着趋势的脆弱性或反转的准备。

    第二部分则侧重于考察价格的极端点位和短期趋势反转信号。它计算最高价 (high) 与短期最低价变动 (ts_delta(low, 5)) 之间的长期相关性 (ts_corr(..., 12.8))，并取其符号。这部分用于判断市场在经历低点波动时，高价是否同步或反向变动。正相关可能意味着高低价同向运动，趋势延续；负相关则可能暗示高点抗拒低点变化，有反转迹象。

    最后，将第一部分的负排名与第二部分的符号相加。高因子值通常表明：1) VWAP与收盘价的相对强度具有负向衰减动能且伴随较高成交量波动性；2) 最高价与短期最低价变化的相关性呈现负值（如高点保持稳定或下跌，而低点持续下降，暗示潜在的超卖）。这可能预示着短期超卖后的反弹或上涨动能的见顶。

    应用场景:
    1. 捕捉短期反转：因子值由负转正或达到较高正值时，可能预示超卖反弹的买入机会；反之，若从正转负或达到较低负值，可能预示超买回调的卖出机会。
    2. 结合量价关系：通过纳入VWAP与收盘价的相对强度和成交量波动性，辅助判断当前价格趋势的健康度，避免陷入“无量上涨”或“无量下跌”的陷阱。
    3. 动能与波动率结合：适合识别那些在动能减弱或出现反转迹象时，伴随成交量异常波动的股票，为投资者提供更细致的入场/出场时机判断依据。
    """

    # 第一部分：VWAP与收盘价相对强度及成交量波动性
    # ts_delta(vwap - close, 9.2)
    vwap_minus_close_delta = ts_delta(subtract(data['vwap'], data['close']), d=9.2)
    # ts_decay_linear(vwap_minus_close_delta, 9.2)
    decayed_vwap_close_delta = ts_decay_linear(vwap_minus_close_delta, d=9.2)
    # ts_std_dev(vol, 40)
    vol_std_dev = ts_std_dev(data['vol'], d=40)
    # add(decayed_vwap_close_delta, vol_std_dev)
    combined_part1_raw = add(decayed_vwap_close_delta, vol_std_dev)
    # rank(combined_part1_raw)
    rank_part1 = rank(combined_part1_raw, rate=2)
    # (-1 * rank_part1)
    neg_rank_part1 = -1 * rank_part1

    # 第二部分：高低点价格变化相关性及其符号
    # ts_delta(low, 5)
    low_delta_5 = ts_delta(data['low'], d=5)
    # ts_corr(high, low_delta_5, 12.8)
    corr_high_low_delta = ts_corr(data['high'], low_delta_5, d=12.8)
    # sign(corr_high_low_delta)
    sign_part2 = sign(corr_high_low_delta)

    # 最终因子表达式
    factor = add(neg_rank_part1, sign_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
