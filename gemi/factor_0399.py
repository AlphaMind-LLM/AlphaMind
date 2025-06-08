import inspect
import numpy as np
from operators import ts_corr, rank, ts_decay_linear, subtract, add, sign, ts_delta, multiply, ts_rank, ts_min, divide, adv

def factor_0399(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_corr(rank(ts_delta(vwap, 3)), rank(ts_decay_linear(returns, 7)), 10), add(sign(ts_delta(vol, 5)), sign(ts_delta(amount, 5)))), divide(rank(vwap - ts_min(vwap, 15)), rank(ts_decay_linear(ts_corr(ts_rank(returns, 7), ts_rank(adv(amount, 60), 5), 10), 5))))
    中文描述: 本因子旨在捕捉市场中成交量加权平均价（VWAP）的短期动量与股票收益率动量之间的背离或协同关系，并融入了交易强度趋势和价格支撑阻力的考量。其核心思想是：当VWAP的短期趋势与近期收益率的动量表现出强相关性（指示趋势一致性），同时得到资金流动的双重确认时，表明市场对当前价格趋势的认可；而当这种趋势与VWAP偏离其近期低点强度的比值相对较高时，可能预示着短期内存在情绪过度或价格失稳的风险，从而识别潜在的反转或回调机会。该因子融合了以下创新元素：

    1.  **VWAP短期动量与收益率动量协同强化**：
        *   首先，计算过去3天VWAP的变化并进行横截面排名，捕捉VWAP的短期方向性动量。
        *   同时，计算过去7天收益率的线性衰减加权值并进行排名，强调近期收益率的动量。
        *   计算两者在过去10天内的相关性，以衡量VWAP动量与收益率动量的一致性。这种协同性越高，表示市场对当前价格趋势的认可度越高。

    2.  **交易强度趋势与资金流双重确认**：
        *   将过去5天的成交量变化方向与成交额变化方向的符号相加。这部分作为乘数，当成交量和成交额同向变化时，会放大因子信号，反之则削弱，用来确认市场交易强度对价格趋势的支撑作用。

    3.  **VWAP相对强弱与量价相关性时序衰减的比值反向验证**：
        *   计算VWAP与过去15天VWAP最小值的差值，并进行排名，以衡量当前VWAP相对于近期支撑位的强度。这部分借鉴了因子0093中的价格相对近期低点强度的思想。
        *   同时，计算收益率排名与近期平均成交额排名之间在过去10天内的相关性，并进行5天线性衰减加权，再进行排名。这部分反映了更长周期内的量价关系趋势稳定性和信息流强度。
        *   最终，将第一部分（VWAP短期动量与收益率动量协同并经资金流修正）的结果，减去第二部分的比值。如果VWAP的趋势很强（分子高）而长期量价相关性趋势稳定（分母低），可能意味着过度上涨，存在反转潜力。

    **应用场景：**
    *   **捕捉过度波动与潜在反转**：当因子值较高时，可能表明短期VWAP动量和收益率动量双重确认，且得到资金流的强力支撑，但同时VWAP相对于其短期地板价位的强度较高，而长期量价关系稳定性相对疲软，可能预示着价格存在回调风险。相反，较低的因子值可能指示存在超卖或反弹机会。
    *   **量价关系分析**：帮助分析师理解价格动量、资金流与价格支撑阻力之间的复杂交互作用，识别市场中的过热或过冷区域。
    *   **多因子模型组合**：可与其他基本面或技术因子结合，以提升策略的稳健性和预测能力。
    """

    # Factor 0158's first part inspiration: VWAP momentum and returns momentum correlation
    # Part 1.1: VWAP短期动量
    vwap_delta_rank = rank(ts_delta(data['vwap'], d=3))

    # Part 1.2: 收益率动量线性衰减
    returns_decay_rank = rank(ts_decay_linear(data['returns'], d=7))

    # Part 1.3: VWAP动量与收益率动量相关性
    corr_vwap_returns_momentum = ts_corr(vwap_delta_rank, returns_decay_rank, d=10)

    # Factor 0158's second part inspiration: 交易强度趋势与资金流双重确认
    # 过去5天的成交量变化方向
    sign_vol_delta = sign(ts_delta(data['vol'], d=5))
    # 过去5天的成交额变化方向
    sign_amount_delta = sign(ts_delta(data['amount'], d=5))
    # 将两者相加作为协同修正项
    synergy_multiplier = add(sign_vol_delta, sign_amount_delta)

    # 组合第一部分（VWAP及收益率动量协同）与交易强度修正
    numerator_part = multiply(corr_vwap_returns_momentum, synergy_multiplier)

    # Factor 0093 & 0071 inspiration: VWAP相对强弱与量价相关性
    # Part 2.1: VWAP相对于近期低点的强度
    vwap_minus_min_vwap = subtract(data['vwap'], ts_min(data['vwap'], d=15))
    rank_vwap_strength = rank(vwap_minus_min_vwap)

    # Part 2.2: 收益率排名与近期平均成交额排名相关性
    # Note: adv60 is not directly provided in factor_0071 code, but its description mentioned adv40. Here we use adv(amount, 60).
    # We need to make sure 'adv' operator exists or calculate 'adv60' manually if not.
    # Assuming adv is available and calculates average daily amount over 'd' days.
    adv60_val = adv(data['amount'], d=60)
    ts_rank_returns = ts_rank(data['returns'], d=7)
    ts_rank_adv60 = ts_rank(adv60_val, d=5)
    corr_returns_adv = ts_corr(ts_rank_returns, ts_rank_adv60, d=10)

    # Part 2.3: 对量价相关性进行线性衰减加权并排名
    decayed_corr_returns_adv_rank = rank(ts_decay_linear(corr_returns_adv, d=5))

    # 组合第二部分的比值
    denominator_part = divide(rank_vwap_strength, decayed_corr_returns_adv_rank)

    # 最终因子表达式
    factor = subtract(numerator_part, denominator_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
