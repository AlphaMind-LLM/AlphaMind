import inspect
import numpy as np
from operators import *

def factor_0370(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_rank(ts_corr(ts_delta(close, 1), ts_std_dev(vol, 10), 8), 5), ts_rank(ts_decay_linear(ts_corr(indneutralize(vwap, IndClass.sector), adv(vol, 20), 4), 9), 6)))) + (rank(multiply(ts_corr(open, ts_delay(vwap, 3), 12), divide(subtract(high, low), add(ts_std_dev(amount, 10), 0.001))))) 
    描述: AdaptiveTrendReversalFlow Alpha 因子旨在捕捉短期价格动量与成交量波动、行业中性化资金流以及日内交易行为的复合信号，并结合了动量反转和资金流反转的理念。该因子由两部分加和构成。第一部分（综合反转信号）：首先计算短期价格变化（收盘价的日变化）与成交量波动性（10日成交量标准差）在8天内的相关性，然后对该相关性进行5天时间序列排名。同时，计算行业中性化VWAP与20日平均成交额在4天内的相关性，对其进行9天线性衰减，再取6天时间序列排名。将这两部分的排名结果相加，最后取负排名。这部分旨在捕捉市场中动量与成交量配合不佳（即可能出现反转）以及行业中性化资金流的异常（可能预示反转机会）的股票。我们综合了之前几次迭代中表现较好的反向信号，通过加和排名并取负，试图放大这些反转信号的预测能力。借鉴了factor_0057和原有AdaptiveMomentumFlowSkewAlpha中对时间序列操作和负排名的应用，并强化了多种反转信号的聚合。第二部分（日内行为与流动性偏差）：计算开盘价与3日滞后VWAP在12天内的相关性，并将其乘以日内高低价差与10日成交额标准差之比，最后对结果进行排名。这部分旨在捕捉开盘行为对未来趋势的指示作用，同时考量日内价格波动相对于短期成交额波动性的强度，识别在特定流动性环境下，日内价格行为的偏离。高低价差/成交额标准差的比值可以视为一种“效率”指标，即单位流动性波动所引起的价格波动幅度。融合了factor_0122对ts_corr和ts_delay的应用，并引入了原始factor_0004对开盘价异动的关注，调整了波动性衡量指标为成交额标准差，以更精细地捕捉流动性偏差。最终，因子值越高，可能表示股票在价格动量、日内行为偏斜以及行业中性化资金流上呈现出更积极的驱动信号，预示着潜在的上涨机会，特别是从反转的角度进行捕捉；反之，较低的因子值可能预示着动能不足、潜在的流动性风险或回调风险。
    """

    # 第一部分：综合反转信号
    # 1.1 动量与成交量波动相关性及其排名
    delta_close = ts_delta(data['close'], 1)
    std_dev_vol = ts_std_dev(data['vol'], 10)
    corr_delta_close_std_vol = ts_corr(delta_close, std_dev_vol, 8)
    ts_rank_corr1 = ts_rank(corr_delta_close_std_vol, 5)

    # 1.2 行业中性化资金流反转信号
    ind_neutralized_vwap = indneutralize(data['vwap'], data['industry'])
    adv_vol = adv(data['vol'], 20)
    corr_ind_vwap_adv = ts_corr(ind_neutralized_vwap, adv_vol, 4)
    decay_corr_ind_vwap_adv = ts_decay_linear(corr_ind_vwap_adv, 9)
    ts_rank_decay_corr = ts_rank(decay_corr_ind_vwap_adv, 6)

    # 1.3 综合两部分并取负排名，以捕捉反转机会
    part1_combined = add(ts_rank_corr1, ts_rank_decay_corr)
    part1 = multiply(-1, rank(part1_combined, 2))

    # 第二部分：日内行为与流动性偏差
    # 2.1 开盘与滞后VWAP相关性
    delay_vwap_3 = ts_delay(data['vwap'], 3)
    corr_open_delay_vwap = ts_corr(data['open'], delay_vwap_3, 12)

    # 2.2 日内高低价差与成交额波动比值 (效率指标)
    high_low_diff = subtract(data['high'], data['low'])
    std_dev_amount = ts_std_dev(data['amount'], 10)
    # 避免除以零
    amount_ratio = divide(high_low_diff, add(std_dev_amount, 0.001))

    # 2.3 组合并排名
    part2_intermediate = multiply(corr_open_delay_vwap, amount_ratio)
    part2 = rank(part2_intermediate, 2)

    # 最终因子值：两部分加和
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
