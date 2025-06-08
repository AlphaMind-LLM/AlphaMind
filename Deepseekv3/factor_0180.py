import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_scale, ts_sum, subtract, multiply, ts_corr, ts_delay, add, rank, signed_power, ts_delta, ts_decay_linear, ts_std_dev


def factor_0180(data, **kwargs):
    """
    数学表达式: ts_scale(add(multiply(rank(ts_corr(ts_delta(vwap, 5), ts_decay_linear(vol, 15), 10)), signed_power(ts_sum(subtract(close, ts_delay(close, 7)), 7), 2)), multiply(ts_corr(rank(high), ts_corr(rank(vwap), ts_delay(close, 3), 90), 5), signed_power(ts_std_dev(returns, 15), 3))))
    中文描述: 该因子结合了多维度、多时间尺度的价量关系和动量信号，旨在捕捉市场中更深层次的微观结构和行为偏差。它由两部分加权求和并标准化构成，避免了简单的线性叠加，以提炼出更有效的信号。第一部分旨在捕捉价量配合下的短期动量强度：计算过去10天内，加权平均价在5日延迟后的变化与过去15天成交量线性衰减值的相关性，并进行排名；然后将此排名与过去7天收盘价累计动量（平方处理增强趋势）相乘，标准化。这部分旨在识别短期内价量协同的强势股。第二部分则着眼于市场微观结构与波动率的长期相关性：计算过去5天内，最高价排名与加权平均价和3天前收盘价在过去90天的相关性排名之间的相关性；然后将此结果与过去15天收益率标准差的三次方相乘（三次方可能放大波动率的影响），并整体标准化。这部分试图捕捉价格行为的复杂性与波动率之间的联系，以识别市场非线性特征。该因子通过引入多层相关性、非线性函数（signed_power）和衰减函数，以及对不同时间尺度的价量信息的综合考虑，期望能更全面地反映股票的潜在表现。

    应用场景：
    1. **捕捉复合动量与反转：** 因子结合了短期动量和长周期相关性，可以用于识别既有短期趋势强度，又在更长时间尺度上显示出特定价量行为模式的股票，可能捕捉到持续性动量或潜在反转信号。
    2. **量价行为分析：** 该因子深入挖掘了价格与成交量之间的非线性互动关系，特别是加入了成交量线性衰减和价格变化的多次函数，有助于发现传统指标难以捕捉的市场微观结构。
    3. **增强选股策略：** 可以作为多因子模型中的一个核心因子，与基本面、情绪等其他因子结合，构建更鲁棒的选股策略，例如，选择因子值较高且基本面前景良好的股票构建多头组合。
    4. **风险管理辅助：** 因子值的大幅波动可能预示着市场情绪或股票内在价值的剧烈变化，可作为风险监控的辅助指标。
    """

    # 第一部分: 短期价量协同动量
    # 1. 计算 ts_delta(vwap, 5)
    vwap_delta_5 = ts_delta(data['vwap'], d=5)

    # 2. 计算 ts_decay_linear(vol, 15)
    vol_decay_15 = ts_decay_linear(data['vol'], d=15)

    # 3. 计算 ts_corr(vwap_delta_5, vol_decay_15, 10)
    corr_part1 = ts_corr(vwap_delta_5, vol_decay_15, d=10)

    # 4. 计算 rank(corr_part1)
    rank_corr_part1 = rank(corr_part1)

    # 5. 计算 ts_delay(close, 7)
    close_delay_7 = ts_delay(data['close'], d=7)

    # 6. 计算 subtract(close, close_delay_7)
    close_momentum = subtract(data['close'], close_delay_7)

    # 7. 计算 ts_sum(close_momentum, 7)
    sum_close_momentum = ts_sum(close_momentum, d=7)

    # 8. 计算 signed_power(sum_close_momentum, 2)
    powered_sum_close_momentum = signed_power(sum_close_momentum, 2)

    # 9. 计算 multiply(rank_corr_part1, powered_sum_close_momentum)
    part1_raw = multiply(rank_corr_part1, powered_sum_close_momentum)
    part1 = ts_scale(part1_raw)

    # 第二部分: 市场微观结构与波动率的长期相关性
    # 1. 计算 rank(high)
    rank_high = rank(data['high'])

    # 2. 计算 ts_delay(close, 3)
    close_delay_3 = ts_delay(data['close'], d=3)

    # 3. 计算 rank(vwap)
    rank_vwap = rank(data['vwap'])

    # 4. 计算 ts_corr(rank_vwap, close_delay_3, 90)
    corr_vwap_close_delay = ts_corr(rank_vwap, close_delay_3, d=90)

    # 5. 计算 ts_corr(rank_high, corr_vwap_close_delay, 5)
    corr_part2_sub = ts_corr(rank_high, corr_vwap_close_delay, d=5)

    # 6. 计算 ts_std_dev(returns, 15)
    std_dev_returns_15 = ts_std_dev(data['returns'], d=15)

    # 7. 计算 signed_power(std_dev_returns_15, 3)
    powered_std_dev_returns = signed_power(std_dev_returns_15, 3)

    # 8. 计算 multiply(corr_part2_sub, powered_std_dev_returns)
    part2_raw = multiply(corr_part2_sub, powered_std_dev_returns)
    part2 = ts_scale(part2_raw)

    # 最终因子: 两部分相加并标准化
    factor = add(part1, part2)
    # factor = ts_scale(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
