import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, ts_sum, adv, ts_delta, ts_std_dev, rank, ts_arg_min, add, divide, multiply, indneutralize

def factor_0387(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_decay_linear(ts_corr(indneutralize(ts_delta(close, 5), IndClass.sector), ts_sum(adv(vol, 20), 10), 10), 15), 7)) * ((ts_delta(vwap, 3) + ts_std_dev(returns, 5)) / (rank(ts_arg_min(low, 30)) + 1)))
    描述: TrendReversalVolatilitySignal因子旨在通过综合考虑行业中性化的价格动量、成交量活跃度、短期波动性和历史低点位置，捕捉市场中潜在的短期反转或趋势延续机会。该因子由两部分相乘构成，旨在放大兼具特定价格形态和量价关系异动的股票信号。

    **因子构成及逻辑：**

    **第一部分 (行业中性化动量与活跃度关联):**
    借鉴并融合了 `factor_0292` 和 `factor_0067` 的思路，并引入了行业中性化。首先，计算过去5天收盘价变化的差值 (`ts_delta(close, 5)`)，用于衡量短期价格动量，并对其进行行业中性化处理 (`indneutralize(..., IndClass.sector)`)，以突出个股在行业内的相对动量。同时，计算过去20日平均成交量 (`adv(vol, 20)`) 在10天窗口下的累积和 (`ts_sum(adv(vol, 20), 10)`)，反映更长时间窗口内的成交活跃度。接着，计算行业中性化价格动量与此成交活跃度在10天窗口下的相关性 (`ts_corr(..., 10)`)。该相关性结果再经过15天线性衰减处理 (`ts_decay_linear`)，赋予近期数据更高权重，从而反映最新市场情绪和量价配合强度。最后，对衰减后的相关性序列在过去7天内进行时间序列排名 (`ts_rank`)。这一部分因子值越高，表示股票的近期行业中性化价格动量与成交活跃度之间的正相关性越强，并且这种强关联性是近期形成的，可能预示着趋势的持续或力量加强。

    **第二部分 (短期波动与极值位置):**
    借鉴并改进了 `factor_0292` 和 `factor_0072` 的部分逻辑。该部分表达式为 `((ts_delta(vwap, 3) + ts_std_dev(returns, 5)) / (rank(ts_arg_min(low, 30)) + 1))`。
    *   `ts_delta(vwap, 3)` 衡量了短期（3天）成交量加权平均价的变化，捕捉近期交易情绪和资金流向的变化。
    *   `ts_std_dev(returns, 5)` 衡量短期（5天）收益率波动幅度，代表短期风险或不稳定程度。
    *   `rank(ts_arg_min(low, 30))` 创新性地使用了 `ts_arg_min(low, 30)` 的排名。`ts_arg_min(low, 30)` 给出过去30天内最低价出现的时间位置。对其进行排名，可以捕捉最低点位置的相对情况。如果排名靠前，说明最低点是近期形成的，可能意味着价格接近底部并可能反弹；如果排名靠后，说明最低点出现地比较早，可能意味着价格已经反弹一段时间。分母 `(rank(ts_arg_min(low, 30)) + 1)` 使得当最低点位置排名越靠前（越接近近期），分母值越小，从而放大整个第二部分的值，反之亦然。这样设计旨在，当价格低点是近期形成的（可能处于超跌），短期成交量加权价变化和波动率的影响被适当放大，以捕捉潜在的反转信号；当价格低点较远（可能处于反弹中），短期价格波动的影响则相对减弱。

    **创新点：**
    1.  **行业中性化价格动量：** 在第一部分引入 `indneutralize` 对 `ts_delta(close, 5)` 进行处理，使得因子更能捕捉个股在行业中的相对价格动量表现，去除行业普涨普跌的影响，提高因子的特异性。
    2.  **交易情绪与历史低点结合：** 第二部分通过 `ts_delta(vwap, 3)` 反映短期交易情绪，并结合 `ts_std_dev(returns, 5)` 衡量波动，再创新性地引入 `ts_arg_min(low, 30)` 的排名，旨在识别那些短期波动性较强、且近期可能形成阶段性底部的股票。
    3.  **时间窗口和操作符的混合使用：** 综合运用了 `ts_sum` (累积活跃度)，`ts_corr` (量价配合)，`ts_decay_linear` (时间衰减加权)，`ts_rank` (时间序列排名)，`ts_delta` (价格变化)，`ts_std_dev` (波动性)，`ts_arg_min` (极值位置) 和 `rank` (分位数排名) 等多种算子，精细刻画市场状态。

    **因子作用：**
    该因子综合考量了行业中性化价格动量与成交活跃度的配合、市场情绪的衰减效应以及短期交易情绪波动与历史极值位置的关系。第一部分用于识别那些近期行业内相对强势、量价配合良好、趋势可能持续或加强的股票；第二部分则在短期价格变动和波动性的基础上，加入历史低点位置的考量，旨在对短期反转或持续上涨的信号进行定性。两者相乘，旨在放大那些同时满足特定量价特征、短期波动特征和潜在底部信号的股票。

    **应用场景：**
    1.  **短期趋势跟踪与反转策略：** 识别价格动量强劲且成交活跃、同时短期内表现出特定波动形态的股票，或者寻找那些有望从低点反弹的股票。
    2.  **量价配合分析：** 作为量价关系与价格行为的复合考量，筛选出具有独立上涨潜力或超跌反弹潜力的股票。
    3.  **多因子模型组合：** 作为识别市场异动和挖掘超额收益的补充因子，与其他因子结合使用，提高组合多样性和鲁棒性。

    **参数介绍：**
    *   `vol`: 成交量。
    *   `close`: 收盘价。
    *   `vwap`: 成交量加权平均价。
    *   `low`: 最低价。
    *   `returns`: 收益率。
    *   `IndClass.sector`: 行业分类信息，用于行业中性化。
    *   `adv(vol, 20)`: 20日平均成交量。
    *   `ts_sum(..., 10)`: 10日滚动求和。
    *   `ts_delta(close, 5)`: 5日前收盘价差。
    *   `ts_corr(..., 10)`: 10日时间窗口下的相关性。
    *   `ts_decay_linear(..., 15)`: 15日线性衰减。
    *   `ts_rank(..., 7)`: 7日时间序列排名。
    *   `ts_delta(vwap, 3)`: 3日前成交量加权平均价差。
    *   `ts_std_dev(returns, 5)`: 5日收益率标准差。
    *   `ts_arg_min(low, 30)`: 过去30天最低价出现的位置。
    *   `rank(...)`: 分位数排名。
    """

    # --- 第一部分: 行业中性化动量与活跃度关联 ---

    # 1. 计算 ts_delta(close, 5)
    delta_close_5 = ts_delta(data['close'], d=5)

    # 2. 行业中性化 indneutralize(ts_delta(close, 5), IndClass.sector)
    # 假设 data['industry'] 包含了行业分类信息，对应 IndClass.sector
    # 需要根据实际数据字段调整，这里假设存在 'industry' 字段
    indneutralized_delta_close = indneutralize(delta_close_5, data['industry'] if 'industry' in data.columns else None)

    # 3. 计算 adv(vol, 20)
    adv_20 = adv(data['vol'], d=20)

    # 4. 计算 ts_sum(adv(vol, 20), 10)
    ts_sum_adv_10 = ts_sum(adv_20, d=10)

    # 5. 计算 ts_corr(indneutralized_delta_close, ts_sum_adv_10, 10)
    corr_momentum_vol = ts_corr(indneutralized_delta_close, ts_sum_adv_10, d=10)

    # 6. 计算 ts_decay_linear(corr_momentum_vol, 15)
    decayed_corr = ts_decay_linear(corr_momentum_vol, d=15)

    # 7. 计算 ts_rank(decayed_corr, 7)
    part1_factor = ts_rank(decayed_corr, d=7)

    # --- 第二部分: 短期波动与极值位置 ---

    # 1. 计算 ts_delta(vwap, 3)
    delta_vwap_3 = ts_delta(data['vwap'], d=3)

    # 2. 计算 ts_std_dev(returns, 5)
    std_dev_returns_5 = ts_std_dev(data['returns'], d=5)

    # 3. 计算分子: (ts_delta(vwap, 3) + ts_std_dev(returns, 5))
    numerator_part2 = add(delta_vwap_3, std_dev_returns_5)

    # 4. 计算 ts_arg_min(low, 30)
    ts_arg_min_low_30 = ts_arg_min(data['low'], d=30)

    # 5. 计算 rank(ts_arg_min(low, 30))
    rank_ts_arg_min_low_30 = rank(ts_arg_min_low_30)

    # 6. 计算分母: (rank(ts_arg_min(low, 30)) + 1)
    # 确保分母不会为0或太小，加一个epsilon
    denominator_part2 = add(rank_ts_arg_min_low_30, 1.0)
    denominator_part2_safe = add(denominator_part2, 1e-6)

    # 7. 计算第二部分因子值
    part2_factor = divide(numerator_part2, denominator_part2_safe)

    # --- 最终因子: 两部分相乘 ---
    factor = multiply(part1_factor, part2_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()