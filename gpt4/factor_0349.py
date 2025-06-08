import inspect
import os
import sys
import numpy as np
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, ts_max, multiply, divide, add

def factor_0349(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_delta(ts_corr(high, ts_std_dev(volume, 10), 5), 3))) * (rank(ts_decay_linear(ts_rank(vwap, 5), 8)) / rank(ts_corr(rank(amount), ts_max(low, 20), 15)))
    中文描述: VolPriceMomentumReversalSignal（成交量价格动量反转信号因子）旨在捕捉市场中价格动量、交易量波动、成交加权平均价趋势以及成交额与价格底部支撑的复合关系，以识别潜在的短期反转机会。该因子结合了对高价与成交量标准差相关性变化的负向排序，以及成交加权平均价的线性衰减排位与成交额排名和最低价最大值相关性的比值。其核心思想是，当高价与成交量波动之间的相关性发生显著变化（特别是负向变化），同时，成交加权价格趋势显示出衰减信号，并且成交额与价格底部支撑之间存在特定联动时，预示着市场情绪可能达到极端，具备反转潜力。

    具体而言：
    1. `ts_corr(high, ts_std_dev(volume, 10), 5)`：计算过去5天最高价与过去10天成交量标准差的相关性。该项旨在衡量价格向上动量与成交量波动之间的同步性。高相关性可能表示在价格上涨过程中有高成交量波动配合，而低相关性或负相关性可能预示动量不足或市场共识开始瓦解。
    2. `ts_delta(..., 3)`：计算上述相关性在3天内的变化。这能够捕捉短期内，价格与成交量波动关系的变化率。
    3. `-1 * rank(...)`：对上述变化率进行负向排序。变化率越小（即相关性下降或负向变化越明显），因子值越大，这旨在识别潜在的反转机会，例如当最高价与成交量波动的正相关性显著减弱或变为负相关时，可能预示价格动量反转。
    4. `rank(ts_decay_linear(ts_rank(vwap, 5), 8))`：对过去5天成交量加权平均价（VWAP）的排名，再进行8天的线性衰减，并进行排序。VWAP的排名和衰减有助于突出近期成交加权价格的相对强度及其趋势的持续性。
    5. `rank(ts_corr(rank(amount), ts_max(low, 20), 15))`：计算过去15天成交额排名与过去20天最低价的最大值之间的相关性，并进行排序。该项旨在衡量市场活跃度与价格底部（抵抗区）之间的关系。高相关性可能意味着在特定价格区域有大量资金活动，形成强支撑或阻力。

    **应用场景：**
    *   **寻找短期反转信号：** 当因子值较高时，可能预示着价格动量和成交量配合关系发生逆转，同时有成交加权价格趋势和成交额与价格底部支撑的配合，表明股票可能处于超买/超卖区域，有望发生短期反转。
    *   **分析市场情绪的转变：** 该因子通过量价关系的多维度交叉验证，有助于识别市场情绪从单边趋势向反转过渡的迹象。
    *   **与其他因子组合：** 可与基本面因子（如估值、盈利增长）或宏观经济因子结合，以提高选股的准确性和鲁棒性，例如，寻找那些基本面健康但短期内因市场情绪而超调的股票。
    """

    # 参考 factor_0039 和 factor_0226 的价格波动和量价相关性部分
    # Part 1: 捕捉最高价与成交量波动同步性的变化反转信号
    # 1. 计算过去10天成交量的标准差 (波动性)
    vol_std_dev = ts_std_dev(data['vol'], 10)
    # 2. 计算最高价与成交量波动性的5天相关性
    corr_high_vol_std = ts_corr(data['high'], vol_std_dev, 5)
    # 3. 计算相关性的3天变化量
    delta_corr_high_vol_std = ts_delta(corr_high_vol_std, 3)
    # 4. 对变化量进行负向排序，以捕捉反转
    part1_signal = multiply(-1, rank(delta_corr_high_vol_std, rate=2))

    # 参考 factor_0095 和 factor_0186 的VWAP、成交量、市值、低价、衰减和排序元素
    # Part 2: 结合VWAP趋势和成交额与最低价的关系
    # 1. 计算VWAP的5天排名
    rank_vwap_5 = ts_rank(data['vwap'], 5)
    # 2. 对VWAP排名进行8天线性衰减，并进行排序
    decay_rank_vwap = ts_decay_linear(rank_vwap_5, 8)
    rank_decay_rank_vwap = rank(decay_rank_vwap, rate=2)

    # 3. 计算成交额的排名
    rank_amount = rank(data['amount'])
    # 4. 计算过去20天最低价的最大值
    max_low_20 = ts_max(data['low'], 20)
    # 5. 计算成交额排名与最低价最大值的15天相关性
    corr_rank_amount_max_low = ts_corr(rank_amount, max_low_20, 15)
    # 6. 对相关性进行排序
    rank_corr_rank_amount_max_low = rank(corr_rank_amount_max_low, rate=2)

    # 避免除以零：将分母中接近零的值替换为NaN，然后用一个小的epsilon来避免除零错误
    epsilon = 1e-6
    denominator = add(rank_corr_rank_amount_max_low, epsilon) # Add epsilon to avoid division by zero

    # 第二部分的组合：(rank(ts_decay_linear(ts_rank(vwap, 5), 8)) / rank(ts_corr(rank(amount), ts_max(low, 20), 15)))
    combo_part2 = divide(rank_decay_rank_vwap, denominator)

    # 最终因子计算：两个部分的乘积
    factor = multiply(part1_signal, combo_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
