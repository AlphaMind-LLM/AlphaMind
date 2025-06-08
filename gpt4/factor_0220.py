import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_max, indneutralize, multiply, subtract, adv, ts_decay_linear, abs, ts_rank, ts_delay

def factor_0220(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_decay_linear(ts_delta(indneutralize(vwap, IndClass.industry), 3), 12)), rank(ts_decay_linear(adv(vol, 60), 12)), 8) * abs(ts_corr(rank(close), rank(vol), 6)) * ts_rank(ts_delay(rank(ts_corr(rank(vwap), rank(volume), 7)), 2), 6))
    中文描述: DynamicSentimentReversalFlowFactor是一个创新的复合因子，旨在捕捉市场情绪反转、资金流向偏差以及量价关系动态变化。它基于以下几个核心机制：

    1. **行业中性化VWAP差值衰减与资金流动的相关性：** 首先，对成交量加权平均价（VWAP）进行行业中性化处理，以消除行业层面波动的影响，接着计算其3日的差值，并对该差值序列进行12日线性衰减，赋予近期差异更大的权重，再进行排名。这部分旨在捕捉行业调整后短期价格趋势的动量和其衰减效应。同时，计算60日平均成交额（adv60）的12日线性衰减并排名，以衡量中期内资金流量的趋势和强度。这两个衰减排名之间的8日相关性是因子的核心洞察点。当相关性为负时，意味着行业中性化后的短期价格趋势与资金流动存在背离，可能预示着超买/超卖状态的修正或市场情绪的变化（参考factor_0068的行业中性化和factor_0056的vwap偏离概念）。线性衰减和更长的周期参数旨在提高因子的稳健性并降低短期噪声的影响。

    2. **短期量价相关性的绝对值：** 因子引入了收盘价与成交量在6日窗口内的相关性排名的绝对值。这部分借鉴了factor_0049中对量价相关性的关注，不同之处在于我们取其绝对值，旨在捕捉量价之间无论是正相关还是负相关的“协同”或“背离”的强度，而不是单纯的反转信号。高绝对值可能意味着市场参与者行为的趋同，无论是追涨还是杀跌。

    3. **历史VWAP与成交量相关性排名的时序趋势：** 进一步地，因子纳入了基于成交量和VWAP的7日相关性排名，并取其2日滞后的6日时间排名。这借鉴了factor_0068和factor_0156中对时间排名的使用，旨在捕捉历史量价关系模式的延续性或突变性。通过观察这种历史相关性排名的时序变化，可以提供额外的信号，例如，如果过去量价相关性排名较高，现在却突然下降，可能意味着市场结构的变化。

    最终的因子值是上述三部分指标的乘积，并取负。因子值越小（负值越大），表明：
    - 行业中性化后的短期价格动量衰减与资金流量衰减之间呈现显著负相关，可能预示着超买或超卖状态的校正。
    - 短期内普遍存在强烈的量价协同或背离信号，可能进一步加强特定市场行为。
    - 历史量价相关性的趋势也支持当前的反转或修正预期，或者指示了市场结构的演变。

    **应用场景：**
    1. **宏观与微观结合的反转/趋势策略：** 寻找那些在行业调整后价格动量与资金流向出现背离、短期量价关系显示强信号，并且历史量价模式也支持修正或趋势延续的股票。这种综合考虑有助于在不同维度上验证信号的有效性。
    2. **市场情绪与资金流分析：** 用于识别市场情绪、资金流动与价格行为不匹配的情况，辅助判断市场顶部或底部，尤其适用于需要考虑行业因素和资金中长期流向的分析。
    3. **多因子模型集成：** 作为量价类因子加入多因子选股模型，与其他基本面、估值或另类数据因子结合，以提高模型预测能力和组合稳定性。尤其是与其他独立性高、IC表现良好的因子配合使用，有望提升整体策略的夏普比率和风险调整收益。

    **关键参数：**
    - `ts_delta(indneutralize(vwap, IndClass.industry), 3)`: VWAP差值周期为3天。
    - `ts_decay_linear(..., 12)`: 线性衰减周期为12天。
    - `adv(vol, 60)`: 60日平均成交额。
    - `ts_corr(..., 8)`: 衰减排名相关性计算周期为8天。
    - `ts_corr(rank(close), rank(vol), 6)`: 短期量价相关性周期为6天。
    - `ts_delay(rank(ts_corr(rank(vwap), rank(volume), 7)), 2)`: 历史量价相关性滞后2天，相关性周期为7天，时间排名窗口为6天。
    """
    # Part 1: Industry-neutralized VWAP delta decay rank and ADV decay rank correlation
    # 1. Indneutralize(vwap, IndClass.industry)
    data_indneutralize_vwap = indneutralize(data['vwap'], data['industry'])
    # 2. ts_delta(indneutralize(vwap, IndClass.industry), 3)
    data_ts_delta_vwap = ts_delta(data_indneutralize_vwap, 3)
    # 3. ts_decay_linear(ts_delta(indneutralize(vwap, IndClass.industry), 3), 12)
    data_decay_vwap_delta = ts_decay_linear(data_ts_delta_vwap, 12)
    # 4. rank(ts_decay_linear(ts_delta(indneutralize(vwap, IndClass.industry), 3), 12))
    rank_decay_vwap_delta = rank(data_decay_vwap_delta)

    # 5. adv(vol, 60)
    data['adv60'] = adv(data['vol'], 60)
    # 6. ts_decay_linear(adv(vol, 60), 12)
    data_decay_adv60 = ts_decay_linear(data['adv60'], 12)
    # 7. rank(ts_decay_linear(adv(vol, 60), 12))
    rank_decay_adv60 = rank(data_decay_adv60)

    # 8. ts_corr(rank(ts_decay_linear(ts_delta(indneutralize(vwap, IndClass.industry), 3), 12)), rank(ts_decay_linear(adv(vol, 60), 12)), 8)
    corr_decay_ranks = ts_corr(rank_decay_vwap_delta, rank_decay_adv60, 8)

    # Part 2: Absolute short-term price-volume correlation
    # 9. rank(close) and rank(vol)
    rank_close = rank(data['close'])
    rank_vol = rank(data['vol'])
    # 10. ts_corr(rank(close), rank(vol), 6)
    corr_close_vol = ts_corr(rank_close, rank_vol, 6)
    # 11. abs(ts_corr(rank(close), rank(vol), 6))
    abs_corr_close_vol = abs(corr_close_vol)

    # Part 3: Delayed rank of historical VWAP-volume correlation
    # 12. rank(vwap) and rank(volume)
    rank_vwap_part3 = rank(data['vwap'])
    rank_volume_part3 = rank(data['vol'])
    # 13. ts_corr(rank(vwap), rank(volume), 7)
    corr_vwap_vol_hist = ts_corr(rank_vwap_part3, rank_volume_part3, 7)
    # 14. rank(ts_corr(rank(vwap), rank(volume), 7))
    rank_corr_vwap_vol_hist = rank(corr_vwap_vol_hist)
    # 15. ts_delay(rank(ts_corr(rank(vwap), rank(volume), 7)), 2)
    delay_rank_corr_vwap_vol_hist = ts_delay(rank_corr_vwap_vol_hist, 2)
    # 16. ts_rank(ts_delay(rank(ts_corr(rank(vwap), rank(volume), 7)), 2), 6)
    ts_rank_delay_corr_hist = ts_rank(delay_rank_corr_vwap_vol_hist, 6)

    # Final Factor Calculation
    # (-1 * Part1 * Part2 * Part3)
    factor = multiply(multiply(multiply(-1, corr_decay_ranks), abs_corr_close_vol), ts_rank_delay_corr_hist)

    # Clean up intermediate columns
    del data['adv60']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()