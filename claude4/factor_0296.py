import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_delay, multiply, add, signed_power, log, divide, ts_rank, ts_decay_linear, adv, subtract, ts_sum

def factor_0296(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_delay(ts_corr(close, signed_power(ts_delta(log(vwap), 2.5), 0.5), 10), 1), ts_corr(returns, divide(vol, adv(vol, 20)), 15) ))) / ts_rank(ts_decay_linear(ts_delta(close, 5), 10), 5)
    中文描述: 本因子旨在捕捉市场中由价格动量、成交量活跃度以及VWAP价格趋势变化驱动的潜在反转机会。它融合了参考因子 factor_0159 的VWAP变化和动量反转思想，factor_0016 的成交量活跃度概念，以及 factor_0092 和 factor_0028 中的时间衰减与排名思想。具体而言，因子首先计算对数VWAP的2.5期差值，并进行0.5次方的符号幂变换，以放大其变动方向性。然后，计算收盘价与该变换后的VWAP动量之间的10期相关性，并将其滞后一天。这部分旨在捕捉成交量加权均价短期变化的持续性与价格之间的关系。同时，因子计算股票收益率与当日成交量相对20日平均成交量（成交量活跃度）之间的15期相关性。将这两部分相关性结果相加，并对其进行全市场排名，然后取负值，作为因子的分子。分母部分，因子计算收盘价的5期差值，并对其进行10期线性衰减后，最后计算其5期时间序列排名。因子值越小（负的绝对值越大），可能预示着强烈的短期反转趋势，表明前期价量关系的一致性或VWAP趋势出现反向信号，且价格短期变化相对活跃。应用场景：1. 短期反转策略：识别潜在的超买或超卖股票，用于构建短期买入弱势或卖出强势的策略。2. 市场情绪度量：因子结合了价格和成交量信息，可以间接反映市场对特定股票或行业的关注度和情绪变化。3. 综合多维度信息：结合了价格、成交量、收益率等多个维度进行综合评估，可用于多因子模型。
    """

    # 分子部分
    # 1. 计算 ts_delta(log(vwap), 2.5)
    log_vwap_delta = ts_delta(log(data['vwap']), 2.5)
    # 2. 计算 signed_power(log_vwap_delta, 0.5)
    signed_power_vwap_delta = signed_power(log_vwap_delta, 0.5)
    # 3. 计算 ts_corr(close, signed_power_vwap_delta, 10)
    corr_close_vwap_power = ts_corr(data['close'], signed_power_vwap_delta, 10)
    # 4. 计算 ts_delay(corr_close_vwap_power, 1)
    delayed_corr_close_vwap_power = ts_delay(corr_close_vwap_power, 1)

    # 5. 计算 adv(vol, 20)
    adv20_vol = adv(data['vol'], 20)
    # 6. 计算 divide(vol, adv20_vol)
    vol_to_adv_ratio = divide(data['vol'], adv20_vol)
    # 7. 计算 ts_corr(returns, vol_to_adv_ratio, 15)
    corr_returns_vol_ratio = ts_corr(data['returns'], vol_to_adv_ratio, 15)

    # 8. 将两部分相关性结果相加
    numerator_sum = add(delayed_corr_close_vwap_power, corr_returns_vol_ratio)
    # 9. 对和进行排名并取负
    numerator = -1 * rank(numerator_sum)

    # 分母部分
    # 1. 计算 ts_delta(close, 5)
    close_delta_5 = ts_delta(data['close'], 5)
    # 2. 计算 ts_decay_linear(close_delta_5, 10)
    decayed_close_delta = ts_decay_linear(close_delta_5, 10)
    # 3. 计算 ts_rank(decayed_close_delta, 5)
    denominator = ts_rank(decayed_close_delta, 5)

    # 最终因子值
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()