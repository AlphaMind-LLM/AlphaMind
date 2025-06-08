import inspect
from Deepseekv3.operators import ts_scale, ts_corr, ts_rank, ts_decay_linear, adv, subtract, ts_delay, rank

def factor_0253(data, **kwargs):
    """
    数学表达式: rank(subtract(ts_scale(ts_corr(ts_rank(ts_decay_linear(subtract(high, low), 5), 5), ts_rank(adv(vol, 10), 5), 10)), ts_scale(ts_corr(vwap, ts_delay(close, 1), 20))))
    中文描述: 该因子旨在捕捉市场中的动量反转效率与波动率的自适应性。它结合了短期价格波动性与成交量的一致性，以及VWAP与短期收盘价的相关性，以评估市场效率与潜在反转。具体来说，因子首先计算过去5天高低价差的线性衰减排名（权重更靠近近期），并对其再进行5天排名，同时计算过去10天平均成交量在过去5天内的排名；然后，计算这两者在过去10天内的相关系数，以衡量短期价格波动与成交量的协同性，并将其标准化。接着，计算VWAP与1天前收盘价在过去20天内的相关性，并进行标准化，以捕捉短期量价关系的有效性。最后，将标准化后的波动性与成交量相关性减去标准化后的VWAP与短期收盘价相关性，并对最终结果进行全局排序。该因子值较高的股票可能预示着短期内价格波动和成交量行为协调，同时短期量价关系健康，可能存在价格修正或反转的潜力。应用场景包括：1. **动量反转和波动率适应性策略**：筛选出短期内波动性与成交量配合良好，且短期量价关系健康的股票，预期其价格可能出现效率提升或反转。2. **市场情绪探测**：通过波动率与成交量以及VWAP与收盘价的相关性，判断市场交易的活跃度和有效性。3. **风险管理辅助**：因子值极端可能提示市场过度反应或即将出现的趋势反转。
    """

    # 参考 factor_0037 和 factor_0225 捕捉短期价格波动性和反转信号
    # 使用线性衰减的日内高低价差，更关注近期波动
    price_range = subtract(data['high'], data['low'])
    decayed_price_range = ts_decay_linear(price_range, d=5)
    # 对衰减后的波动率进行排名，并再排名一次，强调短期内波动性变化的相对位置
    rank_decayed_price_range = ts_rank(decayed_price_range, d=5)

    # 参考 factor_0042 和 factor_0225 捕捉成交量趋势，并做排名
    adv10 = adv(data['vol'], d=10)
    rank_adv10 = ts_rank(adv10, d=5)

    # 结合波动率排名与成交量排名，计算其相关性，衡量量价配合度，并标准化
    # 窗口期设为10天，捕捉中短期的协同性
    corr_volatility_volume = ts_corr(rank_decayed_price_range, rank_adv10, d=10)
    scaled_corr_volatility_volume = ts_scale(corr_volatility_volume)

    # 参考 factor_0102 捕捉短期量价相关性，但使用更短的延迟和窗口期，强调效率
    delay_close_1 = ts_delay(data['close'], 1)
    corr_vwap_delay_close = ts_corr(data['vwap'], delay_close_1, 20)
    scaled_corr_vwap_delay_close = ts_scale(corr_vwap_delay_close)

    # 将两部分结合：波动率与成交量协同性 - 短期量价关系效率
    # 这种相减的逻辑旨在寻找那些波动性与成交量高度匹配，但短期量价关系可能暂时偏离均值的股票，预期其后续会向均值回归或效率优化。
    combined_strength = subtract(scaled_corr_volatility_volume, scaled_corr_vwap_delay_close)

    # 最终对结果进行全局排序
    factor = rank(combined_strength)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
