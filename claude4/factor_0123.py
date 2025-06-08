import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_max, multiply, divide, ts_delta, ts_decay_linear, ts_rank, add, subtract

def factor_0123(data, **kwargs):
    """
    数学表达式: (-1 * ts_max(rank(ts_corr(rank(volume), rank(vwap_delta_ratio_decay), 5)), 5)) * ts_rank(ts_decay_linear(ts_delta_pct_open_low_vwap, 8), 15)
    中文描述: 该因子旨在捕捉价格和成交量关系的动态变化，并识别潜在的短期反转机会。它结合了成交量和成交均价相关性、成交量放大与价格下跌的信号，并引入了基于开盘价、最低价和VWAP的复合价格变化率，以及对这些变化进行线性衰减和排名的处理。具体来说，因子第一部分计算过去5天成交量和经过开盘价、最低价加权及VWAP加权的动态成交均价相关性的排序，并取其5天内的最大值后取负，以识别负相关性最强的股票。第二部分计算一个复合价格变化率（由开盘价和最低价加权的平均价与VWAP加权的平均价之差的百分比变化），并对其进行8天线性衰减处理，然后计算其在过去15天内的排名。最终因子值为两部分的乘积，其中第一部分关注量价背离，第二部分捕捉价格变动的力度和方向。
    应用场景：
    1. 短线反转策略：寻找成交量与价格呈现强负相关，且价格变动显著的股票。
    2. 趋势判断辅助：结合量价背离信号和价格变化强度，辅助判断趋势的潜在反转点。
    3. 作为多因子模型的输入，与其他技术面和基本面因子结合，提升选股或择时能力。
    """

    # Factor 0049 的部分逻辑变体
    # 1. 计算 rank(volume)
    rank_volume = rank(data['vol'])

    # 创新的vwap_delta_ratio_decay
    # 我们可以基于factor_0063和factor_0072的思想，构建一个动态的vwap代表
    # Factor 0063启发：使用开盘价和最低价的加权平均
    weighted_avg_price_0 = add(multiply(data['open'], 0.178404), multiply(data['low'], (1 - 0.178404)))
    # Factor 0072启发：使用vwap变化率并进行衰减
    delta_vwap = ts_delta(data['vwap'], 4) # 稍微调整周期
    # 将两者结合起来，形成一个新的vwap代表，并进行衰减
    # 为了简单和创新，我们可以直接用类似0072的vwap变化率的衰减值作为第二个相关性输入
    vwap_decay_rate = ts_decay_linear(divide(delta_vwap, data['vwap']), 3) # vwap变化率的线性衰减

    # 对这个衰减值进行rank
    rank_vwap_decay_rate = rank(vwap_decay_rate)

    # 2. 计算 ts_corr(rank(volume), rank(rank_vwap_decay_rate), 5)
    ts_corr_rank_volume_rank_vwap_decay = ts_corr(rank_volume, rank_vwap_decay_rate, 5)

    # 3. 计算 rank(ts_corr(rank(volume), rank(vwap_delta_ratio_decay), 5))
    rank_ts_corr_innovative_vwap = rank(ts_corr_rank_volume_rank_vwap_decay)

    # 4. 计算 ts_max(rank(ts_corr(rank(volume), rank(vwap_delta_ratio_decay), 5)), 5)
    ts_max_rank_ts_corr_innovative_vwap = ts_max(rank_ts_corr_innovative_vwap, 5)

    # 第一部分因子：(-1 * ts_max(rank(ts_corr(rank(volume), rank(vwap_delta_ratio_decay), 5)), 5))
    factor_part1 = multiply(-1, ts_max_rank_ts_corr_innovative_vwap)

    # Factor 0042和0072的结合与创新
    # 捕捉量价齐跌 (0042) 或价格剧烈变化 (0072) 的信号
    # 构造成一个结合开盘价、最低价和vwap的复合价格指标
    # 使用开盘价和最低价加权的平均 + vwap 加权的平均
    # 效仿0072中 (open * 0.147155) + (low * (1 - 0.147155))
    open_low_weighted = add(multiply(data['open'], 0.15), multiply(data['low'], 0.85))
    # 将这个加权平均和VWAP结合，体现日内价格重心变化，作为观察标的
    composite_price = add(multiply(open_low_weighted, 0.5), multiply(data['vwap'], 0.5))

    # 计算复合价格相对于前一天的百分比变化，用ts_delta和divide实现
    ts_delta_composite_price = ts_delta(composite_price, 1) # 计算1周期变化
    ts_delta_pct_composite_price = divide(ts_delta_composite_price, data['pre_close']) # 相对前收盘价的变化，更具指示性

    # 对变化率进行线性衰减 (参考0072)
    decayed_delta_pct = ts_decay_linear(ts_delta_pct_composite_price, 8) # 8天线性衰减

    # 计算这个衰减值的排名 (参考0042的ts_rank)
    rank_decayed_delta_pct = ts_rank(decayed_delta_pct, 15) # 15天排名

    # 第二部分因子：ts_rank(ts_decay_linear(ts_delta_pct_open_low_vwap, 8), 15)
    factor_part2 = rank_decayed_delta_pct

    # 最终因子是两部分的乘积
    factor = multiply(factor_part1, factor_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
