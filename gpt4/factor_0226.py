import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, ts_min, multiply, divide
import numpy as np

def factor_0226(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_delta(ts_corr(close, ts_std_dev(close, 20), 10), 5))) * (rank(ts_decay_linear(vwap, 5)) / rank(ts_corr(ts_rank(volume, 5), ts_min(low, 10), 10)))
    中文描述: 该因子结合了价格动量、波动性、成交量和VWAP，旨在捕捉市场情绪的短期反转以及量价关系的变动。其核心思想是，当价格与波动性的相关性出现明显变化时，结合VWAP的衰减趋势和成交量与最低价的特定关系，可以识别出具备反转潜力的股票。 具体而言：

    1. `ts_corr(close, ts_std_dev(close, 20), 10)`：计算过去10天收盘价与过去20天收盘价标准差（代表波动性）的相关性。该项旨在衡量价格趋势与波动性之间的同步性，高相关性可能表示趋势的稳固性，低相关性或负相关性可能预示趋势的脆弱或反转。
    2. `ts_delta(..., 5)`：计算上述相关性在5天内的变化。这能够捕捉相关性的短期变化率，识别出动量变化。
    3. `-1 * rank(...)`：对上述变化率进行负向排序，意味着变化率越小（即相关性下降或负向变化越明显），因子值越大。这旨在识别潜在的反转机会，例如当价格趋势与波动性的正相关性显著减弱或变为负相关时，可能预示动量反转。
    4. `rank(ts_decay_linear(vwap, 5))`：对过去5天VWAP的线性衰减值进行排序。VWAP的衰减有助于强调近期成交加权价格的重要性，并捕捉其短期趋势。
    5. `rank(ts_corr(ts_rank(volume, 5), ts_min(low, 10), 10))`：计算过去10天基于5日成交量排名与10日最低价的相关性，并对其进行排序。这项旨在衡量成交量活跃度与价格底部支撑之间的关系，高相关性可能意味着在低位有资金介入，或成交量放大数据。<br>

    **应用场景：**

    *   **捕捉短期反转机会：** 当因子值较高时，可能表示：市场动能面临反转（价格与波动性相关性减弱），同时成交加权价格呈现特定衰减趋势，且成交量与底部支撑存在特定联动，预示股票可能处于超买/超卖状态，有望发生短期反转。
    *   **量价关系异动监测：** 该因子能反映价格、波动、成交量和交易成本（VWAP）之间的复杂动态关系，可用于识别传统指标难以捕捉的量价异动。
    *   **结合基本面或情绪因子：** 可与基本面因子（如盈利能力、增长率）或市场情绪因子结合使用，增强选股的稳健性和准确性，例如，寻找基本面良好但短期面临超跌反弹或超涨回调的股票。
    """

    # Factor 0009 & 0007 的元素启发：使用rank和ts_delta捕捉变化和反转
    # Factor 0094 & 0071 的元素启发：使用ts_corr, ts_sum, ts_rank, ts_decay_linear 和量价元素

    # Part 1: 捕捉价格动量与波动性同步性的变化（借鉴 factor_0007 的 delta 和 rank 的思想）
    # 计算过去20天收盘价的标准差 (波动性)
    close_std_dev = ts_std_dev(data['close'], 20)
    # 计算收盘价与波动性的10天相关性
    corr_close_volatility = ts_corr(data['close'], close_std_dev, 10)
    # 计算相关性的5天变化量
    delta_corr_close_volatility = ts_delta(corr_close_volatility, 5)
    # 对变化量进行负向排序，以便于反转捕捉
    rank_delta_corr = multiply(-1, rank(delta_corr_close_volatility, rate=2))

    # Part 2: 结合VWAP和成交量与最低价的关系（借鉴 factor_0094 和 factor_0071 的结构和元素）
    # 对VWAP进行5天线性衰减，并排序
    decay_vwap = ts_decay_linear(data['vwap'], 5)
    rank_decay_vwap = rank(decay_vwap, rate=2)

    # 计算5天成交量排名
    rank_volume = ts_rank(data['vol'], 5)
    # 计算10天最低价
    min_low = ts_min(data['low'], 10)
    # 计算成交量排名与最低价的10天相关性
    corr_rank_volume_min_low = ts_corr(rank_volume, min_low, 10)
    # 对相关性进行排序
    rank_corr_rank_volume_min_low = rank(corr_rank_volume_min_low, rate=2)

    # 避免除以零
    denominator = rank_corr_rank_volume_min_low.replace(0, np.nan) # replace 0 with NaN to handle division by zero
    # 第二部分的组合：(rank(ts_decay_linear(vwap, 5)) / rank(ts_corr(ts_rank(volume, 5), ts_min(low, 10), 10)))
    combo_part2 = divide(rank_decay_vwap, denominator)

    # 最终因子计算：两个部分的乘积
    factor = multiply(rank_delta_corr, combo_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
