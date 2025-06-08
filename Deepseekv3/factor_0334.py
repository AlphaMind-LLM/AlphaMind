import inspect
from Deepseekv3.operators import rank, ts_corr, ts_delta, ts_std_dev, ts_min, ts_max, ts_decay_linear, add, subtract, divide, ts_delay

def factor_0334(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_delta(open, 5)), rank(ts_std_dev(vwap, 15)), 10)) + (-1 * ts_corr(rank((close - ts_min(low, 20)) / (add(subtract(ts_max(high, 20), ts_min(low, 20)), 0.001))), rank(ts_decay_linear(turnover_ratio, 10)), 15)) - (ts_corr(rank(ts_delta(amount, 7)), rank(ts_delay(high, 3)), 8))
    中文描述: 该创新性因子结合了动量反转、超买超卖、波动率和成交量线性衰减，并引入了成交额变化与历史最高价的关联。它包含三部分加权求和，旨在识别那些短期开盘价动量、长期超买超卖信号、VWAP波动率、线性衰减换手率以及成交额变化与历史最高价形成特定配合的交易机会。因子值越高，可能预示着更好的买入机会或反转信号；因子值越低，可能预示着更好的卖出机会或趋势延续。

    第一部分：计算过去5天开盘价变化量的排名与过去15天成交量加权平均价标准差的排名的10日相关系数的负值。这部分旨在捕捉短期开盘价动量与VWAP波动率之间的反向关系。当开盘价趋势稳定（低波动）且动量较强时，因子值可能较高，预示趋势延续；反之，当VWAP波动剧烈且开盘价动量消失时，可能预示反转。引入开盘价动量和VWAP波动，能更全面地反映市场起始状态的反应和实际交易成本下的价格波动。

    第二部分：计算过去20天价格相对强度指标（类似随机指标KDJ中的K线变体，并增加了微小量避免除零）的排名与过去10天换手率线性衰减排名的15日相关系数的负值。这部分旨在识别超买超卖及其与市场活跃度（换手率）的配合情况。当价格处于超卖区域且线性衰减后的换手率萎缩时，负相关系数的负值（即正相关）会使因子值较高，可能预示反弹。线性衰减的换手率能够赋予近期交易活跃度更高的权重，更灵敏地捕捉流动性变化。

    第三部分：计算过去7天成交额变化量的排名与过去3天最高价排名在8天内的相关系数的负值。这部分旨在捕捉资金流入/流出与近期高位价格之间的关系。如果成交额显著变化（例如激增）但最高价却未同向大幅波动，可能预示着资金的异动或潜在的价格反转。该部分结合了成交额和历史高价，试图捕捉资金流向对价格顶部压力的影响。
    """

    # 第一部分
    # 计算 ts_delta(open, 5)
    delta_open_5 = ts_delta(data['open'], 5)
    # 计算 rank(ts_delta(open, 5))
    rank_delta_open_5 = rank(delta_open_5)

    # 计算 ts_std_dev(vwap, 15)
    std_dev_vwap_15 = ts_std_dev(data['vwap'], 15)
    # 计算 rank(ts_std_dev(vwap, 15))
    rank_std_dev_vwap_15 = rank(std_dev_vwap_15)

    # 计算 ts_corr(rank(ts_delta(open, 5)), rank(ts_std_dev(vwap, 15)), 10)
    corr_part1 = ts_corr(rank_delta_open_5, rank_std_dev_vwap_15, 10)
    # 计算 -1 * corr_part1
    term1 = -1 * corr_part1

    # 第二部分
    # 计算 ts_min(low, 20)
    min_low_20 = ts_min(data['low'], 20)
    # 计算 ts_max(high, 20)
    max_high_20 = ts_max(data['high'], 20)
    # 计算 (close - ts_min(low, 20))
    numerator_part2 = subtract(data['close'], min_low_20)
    # 计算 (ts_max(high, 20) - ts_min(low, 20))
    denominator_part2 = subtract(max_high_20, min_low_20)
    # 增加微小量避免除零错误
    denominator_part2_safe = add(denominator_part2, 0.001)
    # 计算 (close - ts_min(low, 20)) / (add(subtract(ts_max(high, 20), ts_min(low, 20)), 0.001))
    price_strength = divide(numerator_part2, denominator_part2_safe)
    # 计算 rank(price_strength)
    rank_price_strength = rank(price_strength)

    # 计算 ts_decay_linear(turnover_ratio, 10)
    decay_turnover_10 = ts_decay_linear(data['turnover_ratio'], 10)
    # 计算 rank(ts_decay_linear(turnover_ratio, 10))
    rank_decay_turnover_10 = rank(decay_turnover_10)

    # 计算 ts_corr(rank(price_strength), rank(ts_decay_linear(turnover_ratio, 10)), 15)
    corr_part2 = ts_corr(rank_price_strength, rank_decay_turnover_10, 15)
    # 计算 -1 * corr_part2
    term2 = -1 * corr_part2

    # 第三部分
    # 计算 ts_delta(amount, 7)
    delta_amount_7 = ts_delta(data['amount'], 7)
    # 计算 rank(ts_delta(amount, 7))
    rank_delta_amount_7 = rank(delta_amount_7)
    
    # 计算 ts_delay(high, 3)
    delay_high_3 = ts_delay(data['high'], 3)
    # 计算 rank(ts_delay(high, 3))
    rank_delay_high_3 = rank(delay_high_3)

    # 计算 ts_corr(rank(ts_delta(amount, 7)), rank(ts_delay(high, 3)), 8)
    corr_part3 = ts_corr(rank_delta_amount_7, rank_delay_high_3, 8)
    # 计算 -1 * corr_part3
    term3 = -1 * corr_part3 # 这里直接取负，与参考因子0081的加负操作一致

    # 组合三个部分
    factor = add(term1, term2)
    factor = add(factor, term3)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()