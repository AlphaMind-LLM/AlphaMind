import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_min, ts_corr, ts_delta, add, ts_rank, adv, multiply, subtract

def factor_0212(data, **kwargs):
    """
    数学表达式: ((rank(ts_decay_linear(vwap - ts_min(close, 17.5), 9.2)) - rank(ts_corr(ts_delta(add(close, vwap), 5.7), ts_rank(adv(vol, 40), 7.1), 12.8))) * -1)
    描述: VolWeightedReversalMomentum因子旨在识别具有潜在反转动能的股票，此动能由量价关系和短期VWAP异动驱动。该因子结合了价格相对于长期低点的强度、成交量加权平均价的影响，以及不同时间尺度内价格变化与成交量活跃度之间的相关性。第一部分捕捉股价脱离近期低点的强度，通过计算成交量加权平均价(vwap)与长期收盘价最低点(ts_min(close, 17.5))的差值，并对其应用线性衰减排名。较大的差值和高排名表示在长期支撑位上方出现短期价格强势，暗示潜在的反转。第二部分评估价格变化与成交量活跃度的协同或背离。它计算收盘价和VWAP之和的短期差分(ts_delta(add(close, vwap), 5.7))与平均成交量(adv(vol, 40))排名之间的长期相关性(ts_corr(..., 12.8))，再对此相关性进行排名。高相关性通常意味着趋势延续，而低或负相关性可能预示趋势的反转或弱化。最终因子值为第一部分排名减去第二部分排名后的负数，即高因子值代表第一部分排名低（价格相对于低点强度弱）且第二部分排名高（价量趋势延续性强），这可能预示未来价格向下回归。反之，低因子值代表第一部分排名高（短期价格强度显著）且第二部分排名低（价量趋势存在反转迹象），可能预示未来价格向上反转。该因子试图捕捉超跌反弹或短期见顶回落的机会。

    应用场景:
    1. 结合短期反转策略：高因子值可能预示超买或趋势反转向下，可作为卖出信号；低因子值可能预示超卖或趋势反转向上，可作为买入信号。
    2. 量价背离分析：因子第二部分通过量价相关性评估趋势的健康度，可用于识别量价背离（如价涨量滞或价跌量增）。
    3. 风险管理辅助：当因子值极端时，可提示市场情绪过度，需警惕短期回调或反弹风险。
    """
    # 第一部分：价格相对于近期低点的强度与VWAP影响
    # vwap - ts_min(close, 17.5)
    vwap_minus_min_close = subtract(data['vwap'], ts_min(data['close'], d=17.5))
    # ts_decay_linear(vwap_minus_min_close, 9.2)
    decayed_price_strength = ts_decay_linear(vwap_minus_min_close, d=9.2)
    # rank(ts_decay_linear(vwap - ts_min(close, 17.5), 9.2))
    rank_part1 = rank(decayed_price_strength, rate=2)

    # 第二部分：价格变化与成交量活跃度相关性
    # add(close, vwap)
    close_plus_vwap = add(data['close'], data['vwap'])
    # ts_delta(add(close, vwap), 5.7)
    delta_price_sum = ts_delta(close_plus_vwap, d=5.7)
    # adv(vol, 40)
    adv_vol_40 = adv(data['vol'], d=40)
    # ts_rank(adv(vol, 40), 7.1)
    rank_adv_vol = ts_rank(adv_vol_40, d=7.1)
    # ts_corr(ts_delta(add(close, vwap), 5.7), ts_rank(adv(vol, 40), 7.1), 12.8)
    corr_price_vol = ts_corr(delta_price_sum, rank_adv_vol, d=12.8)
    # rank(ts_corr(ts_delta(add(close, vwap), 5.7), ts_rank(adv(vol, 40), 7.1), 12.8))
    rank_part2 = rank(corr_price_vol, rate=2)

    # 最终因子表达式：((rank_part1 - rank_part2) * -1)
    factor = multiply(subtract(rank_part1, rank_part2), -1)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
