import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, add, divide, ts_delay, adv, ts_std_dev, ts_rank, ts_sum, multiply, subtract

def factor_0346(data, **kwargs):
    """
    数学表达式: multiply(ts_decay_linear(rank(multiply(multiply(ts_delta(high, 1), divide(ts_delta(high, 1), ts_delay(low, 1))), ts_corr(vwap, ts_sum(adv(vol, 5), 5), 5))), 8.0), subtract(rank(ts_std_dev(close, 10)), rank(ts_decay_linear(ts_corr(ts_rank(vwap, 3), ts_sum(vol, 10), 8.0), 10)))
    中文描述: 本创新因子“PriceVolumeDynamismRank”旨在捕捉股价的短期动态爆发力与资金流效率的协同作用，并通过结合收盘价波动率和VWAP趋势与成交量协同性进行风险调整。因子主体分为两大部分相乘。

    第一部分（瞬时动量与资金效率）：ts_decay_linear(rank(multiply(multiply(ts_delta(high, 1), divide(ts_delta(high, 1), ts_delay(low, 1))), ts_corr(vwap, ts_sum(adv(vol, 5), 5), 5))), 8.0)
    1.  **瞬时价格动量：** multiply(ts_delta(high, 1), divide(ts_delta(high, 1), ts_delay(low, 1)))：这部分创新性地将最高价的日变化与最高价相对于前一日最低价的变化比率相乘。ts_delta(high, 1)捕捉了最高价的瞬时增幅，而divide(ts_delta(high, 1), ts_delay(low, 1))则衡量了这种增幅占前一日低点的比例，双重衡量了价格上涨的强度和空间，旨在捕捉瞬间爆发力。
    2.  **短期资金效率：** ts_corr(vwap, ts_sum(adv(vol, 5), 5), 5)：计算成交量加权平均价(vwap)与过去5天平均成交额的5天总和(ts_sum(adv(vol, 5), 5))在5天内的相关性。这旨在捕捉价格重心（VWAP）的变动是否与短期资金的投入表现出高效协同，即资金流入是否有效地推动了价格。
    3.  **组合与衰减：** 将瞬时价格动量指标与短期资金效率相关性相乘，并对其结果进行全市场排名，然后进行8天的线性衰减加权。这强调了近期表现出强劲动量和高资金效率协同效应的股票。

    第二部分（市场风险与行为洞察）：subtract(rank(ts_std_dev(close, 10)), rank(ts_decay_linear(ts_corr(ts_rank(vwap, 3), ts_sum(vol, 10), 8.0), 10)))
    1.  **收盘价波动率排名：** rank(ts_std_dev(close, 10))：计算过去10天收盘价的标准差并进行全市场排名。收盘价的波动性可以视为市场不确定性或潜在超买/超卖情况的直接体现。排名靠前意味着波动大，可能预示着更高的风险或短期反转机会。
    2.  **VWAP趋势与成交量协同性线性衰减排名：**
        *   ts_rank(vwap, 3)：计算过去3天VWAP的趋势排名，旨在捕捉超短期的交易重心和买卖力量对比。VWAP排名靠前可能意味着短期价格强势且得到成交量的支撑。
        *   ts_sum(vol, 10)：计算过去10天成交量的总和，用于衡量短期市场活跃度和股票受关注程度。
        *   ts_corr(..., ..., 8.0)：计算VWAP趋势排名与10天成交量总和在8天内的相关性。这旨在捕捉交易重心与总成交量之间的配合稳定性和质量。稳定的正相关可能意味着VWAP的良好趋势得到了持续的资金认可。
        *   ts_decay_linear(..., 10)：对上述相关性进行10天线性衰减加权，强调近期相关性的重要性。
        *   rank(...)：对线性衰减后的相关性再进行全市场排名。
    3.  **两者之差：** 将收盘价波动率排名减去VWAP趋势与成交量协同性线性衰减后的排名。这个差值旨在筛选出那些短期波动较大，但VWAP和成交量匹配关系健康的股票（差值为负，意味着VWAP-成交量相关性排名相对靠前）；或者波动较小，但VWAP和成交量匹配关系较弱的股票（差值为正）。此部分旨在提供风险调整和行为层面的洞察。

    **组合效应：**
    本因子通过将两部分结果相乘，旨在寻找那些具备短期价格爆发力、资金推动效率良好，同时在波动性和VWAP趋势-成交量协同性之间展现特定关系的股票。例如，当第一部分值较大（动量与资金效率强劲），且第二部分为负值（波动较大但VWAP趋势-成交量匹配良好，可能预示健康的反弹或超跌），因子值可能指示股票具有较强的持续上涨潜力或反转动能。

    **应用场景：**
    1.  **短期情绪与趋势捕捉：** 识别价格瞬时爆发力与资金流的有效联动，同时考虑市场波动，有助于捕捉短期强势股和潜在反转机会。
    2.  **动量与风险结合策略：** 因子值可作为构建风险调整型动量或反转策略的重要输入。
    3.  **价量关系深度分析：** 提供了一个从动量、资金效率、波动率和趋势协同等多个维度综合评估股价行为的工具。

    **参数介绍：**
    -   ts_delta(high, 1)：最高价变化的时间窗口为1天，捕捉瞬时变化。
    -   ts_delay(low, 1)：最低价的滞后周期为1天，用于计算涨幅比率。
    -   adv(vol, 5)：计算平均成交额的窗口期为5天。
    -   ts_sum(..., 5)：平均成交额总和的周期为5天。
    -   ts_corr(..., ..., 5)：vwap与资金效率相关性的窗口期为5天。
    -   ts_decay_linear(..., 8.0)：第一部分线性衰减的周期为8天。
    -   ts_std_dev(close, 10)：收盘价标准差计算的窗口期为10天。
    -   ts_rank(vwap, 3)：VWAP趋势排名的周期为3天，反映短期交易重心。
    -   ts_sum(vol, 10)：成交量总和的周期为10天。
    -   ts_corr(..., ..., 8.0)：VWAP趋势与成交量协同性相关性的窗口期为8天。
    -   ts_decay_linear(..., 10)：第二部分线性衰减的周期为10天。
    """

    # 第一部分：瞬时动量与资金效率
    # 瞬时价格动量：multiply(ts_delta(high, 1), divide(ts_delta(high, 1), ts_delay(low, 1)))
    delta_high_1 = ts_delta(data['high'], 1)
    delay_low_1 = ts_delay(data['low'], 1)
    
    # 防止除以0或NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        price_ratio = divide(delta_high_1, delay_low_1)
    price_ratio = price_ratio.replace([np.inf, -np.inf], np.nan)

    instant_price_momentum = multiply(delta_high_1, price_ratio)

    # 短期资金效率：ts_corr(vwap, ts_sum(adv(vol, 5), 5), 5)
    adv_5 = adv(data['vol'], d=5)
    ts_sum_adv_5 = ts_sum(adv_5, d=5)
    short_term_capital_efficiency = ts_corr(data['vwap'], ts_sum_adv_5, d=5)

    # 组合与衰减
    combined_momentum_efficiency = multiply(instant_price_momentum, short_term_capital_efficiency)
    ranked_combined_momentum_efficiency = rank(combined_momentum_efficiency)
    decayed_ranked_momentum_efficiency = ts_decay_linear(ranked_combined_momentum_efficiency, d=8.0)

    # 第二部分：市场风险与行为洞察
    # 收盘价波动率排名：rank(ts_std_dev(close, 10))
    std_dev_close_10 = ts_std_dev(data['close'], d=10)
    ranked_std_dev_close = rank(std_dev_close_10)

    # VWAP趋势与成交量协同性线性衰减排名
    ts_rank_vwap_3 = ts_rank(data['vwap'], d=3)
    ts_sum_vol_10 = ts_sum(data['vol'], d=10)
    corr_vwap_vol = ts_corr(ts_rank_vwap_3, ts_sum_vol_10, d=8.0)
    decayed_corr_vwap_vol = ts_decay_linear(corr_vwap_vol, d=10)
    ranked_decayed_corr_vwap_vol = rank(decayed_corr_vwap_vol)

    # 两者之差
    risk_behavior_insight = subtract(ranked_std_dev_close, ranked_decayed_corr_vwap_vol)

    # 最终因子值：两部分相乘
    factor = multiply(decayed_ranked_momentum_efficiency, risk_behavior_insight)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
