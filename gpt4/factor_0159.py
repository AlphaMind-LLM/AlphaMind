import inspect
import numpy as np
from operators import ts_std_dev, rank, ts_corr, ts_rank, ts_delta, ts_sum, add, multiply, subtract

def factor_0159(data, **kwargs):
    """
    数学表达式: ((ts_std_dev(returns, 5) * rank(ts_corr(open, close, 10))) + (0 - (1 * rank(ts_rank(ts_delta(vwap, 3), 5))))) * (ts_sum(ts_delta(vol, 5), 10))
    中文描述: 本创新性因子（PriceMomentumVwapEfficiency）旨在捕捉市场价格波动的效率、日内价格开合的协同性，并结合成交量的变动趋势。因子融合了以下核心维度：

    1.  **价格波动效率与动量（Price Volatility Efficiency & Momentum）**： 通过计算过去5天收益率的标准差，并乘以过去10天开盘价与收盘价相关性的排名。收益率标准差衡量价格波动的幅度，而开合价相关性则反映了日内交易的连贯性与市场共识，高相关性可能意味着更有效的价格发现。这部分借鉴了Factor_0077对相关性排名和Factor_0148对动量捕捉的思路。
    2.  **VWAP效率反转（VWAP Efficiency Reversal）**： 引入对VWAP（成交量加权平均价）变化率的排名并取负。VWAP被认为是衡量交易效率的重要指标。`ts_delta(vwap, 3)` 捕捉VWAP的短期变化率，`ts_rank(..., 5)` 进一步排名标准化。对其取负排名（`0 - (1 * rank(...))`），旨在捕捉VWAP变化率“过高”或“过低”后的潜在反转，类似于Factor_0055和Factor_0099中对某些指标进行反向操作以发现反转信号的策略。
    3.  **成交量趋势动能（Volume Trend Momentum）**： 最后乘以过去10天内，每日成交量较5天前变化的累积和。这一部分旨在捕捉成交量的持续性变化，反映市场资金流动的趋势。成交量的持续放大或萎缩往往伴随着价格趋势的形成或结束。这部分是对Factor_0148中量价协同的拓展，加入了对成交量变化率的趋势考量。

    **创新性：**
    *   **多层次量价信息整合**： 突破了简单的价格与成交量关系的线性组合，深度挖掘了价格波动幅度、日内开合价协调性以及成交量变化趋势的复杂非线性关系。
    *   **反转与趋势信号融合**： 通过对VWAP效率的反向处理，在捕捉价格波动与日内协同趋势的同时，加入了对过度效率的潜在反转信号的捕捉，使得因子在兼顾趋势的同时，也能识别出超买超卖后的回调机会。
    *   **时序与截面结合**： 因子内部既有时间序列的波动和变化率计算，也加入了截面排名，从而在不同维度上进行信息整合。

    **应用场景：**
    *   **捕捉复合市场信号**： 适用于识别那些价格波动有效、日内交易活跃度高且成交量呈现明确趋势的股票，这些股票可能即将进入或处于某一趋势阶段，或在趋势中孕育反转。
    *   **量化选股与择时**： 因子值较高可能预示股票处于强势阶段或即将迎来反弹；因子值较低则可能预示弱势或回调风险。可用于构建多空策略或识别潜在的交易机会。
    *   **市场情绪与效率考量**： 因子能隐式反映市场情绪的效率，例如VWAP效率反转部分可能提示市场是否存在过热或过冷。
    """

    # 1. 价格波动效率与动量部分
    # 计算过去5天收益率的标准差
    returns_std_dev_5 = ts_std_dev(data['returns'], d=5)
    # 计算过去10天开盘价与收盘价的相关性
    corr_open_close_10 = ts_corr(data['open'], data['close'], d=10)
    # 对相关性进行排名
    rank_corr_open_close = rank(corr_open_close_10)
    # 计算第一部分乘积
    part1 = multiply(returns_std_dev_5, rank_corr_open_close)

    # 2. VWAP效率反转部分
    # 计算VWAP的3天变化率
    delta_vwap_3 = ts_delta(data['vwap'], d=3)
    # 对VWAP变化率进行5天排名
    rank_ts_delta_vwap = ts_rank(delta_vwap_3, d=5)
    # 对排名取负数
    part2 = subtract(0, multiply(1, rank_ts_delta_vwap))

    # 3. 成交量趋势动能部分
    # 计算成交量5天变化率
    delta_vol_5 = ts_delta(data['vol'], d=5)
    # 计算成交量变化率的10天累积和
    sum_delta_vol_10 = ts_sum(delta_vol_5, d=10)

    # 组合第一部分和第二部分，然后乘以第三部分
    # 注意：根据经验和前次因子评估结果，为了降低相关性并将复杂信号进行更有效的非线性整合，我们考虑对前两部分加和后，再与第三部分进行乘法运算。
    # 这里引入add，而不是直接将part1和part2相加
    combined_part1_2 = add(part1, part2)
    factor = multiply(combined_part1_2, sum_delta_vol_10)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
