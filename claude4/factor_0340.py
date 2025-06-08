import inspect
import numpy as np
from operators import rank, ts_std_dev, ts_corr, signed_power, ts_delta, divide, reverse, ts_delay, ts_decay_linear, add, sign, subtract, ts_max, ts_min, adv, multiply

def factor_0340(data, **kwargs):
    """
    数学表达式: (multiply(rank(ts_std_dev(ts_corr(rank(close), rank(vol), 8), 6)), signed_power(ts_delta(vwap, 4), 3.5))) + (divide(reverse(ts_delay(ts_decay_linear(returns, 25), 5)), add(1, ts_std_dev(returns, 35)))) + (multiply(sign(subtract(ts_max(high, 8), ts_min(low, 8))), divide(vol, adv(vol, 20))))
    中文描述: 自适应趋势反转成交量因子（AdaptiveTrendReversalVolume）旨在通过多维度信号捕捉股票的潜在趋势反转机会和其背后支撑的成交量健康度。该因子在吸收前几次反馈的基础上，进一步优化了VWAP动量捕捉的灵敏度，提升了风险调整的稳健性，并引入了价格波动范围与成交量活跃度的协同验证，以期生成更稳定、更具解释力的预测信号。

    因子构成及创新点：
    本因子由三部分加权求和而成，旨在从不同维度捕捉股票特性：

    1.  **量价波动与VWAP超线性动量融合 (Primary Component):** `(multiply(rank(ts_std_dev(ts_corr(rank(close), rank(vol), 8), 6)), signed_power(ts_delta(vwap, 4), 3.5)))`
        *   **量价波动性 (`rank(ts_std_dev(ts_corr(rank(close), rank(vol), 8), 6))`):** 借鉴 `factor_0309`，通过计算收盘价和成交量排名在过去8天的相关性，再计算其过去6天的标准差的排名。相比之前的窗口期，略微延长窗口（相关性8天，标准差6天）旨在更平滑地捕捉量价关系的持续性波动，而非短期噪音，从而更稳定地识别量价异动信号。对其进行 `rank` 排名以进行标准化。
        *   **VWAP超线性动量强化 (`signed_power(ts_delta(vwap, 4), 3.5)`):** 这部分是前次反馈的重要优化点。`ts_delta(vwap, 4)` 捕捉过去4天VWAP的变化。我们将幂次从3调整到3.5（或更高的奇数幂，如3或5），使其对VWAP的微小变化更加敏感，同时保持其方向性。这意味着VWAP每一点微小的变化都会被放大到一个更显著的信号。3.5次幂在保持与VWAP方向一致的同时，提供比整数幂更精细的非线性放大，更突出那些VWAP变化非常强劲的股票，捕捉市场交易成本线极端快速移动的信号，预示着更强的动能或潜在的急剧反转。
        *   通过乘积结合这两部分，旨在更精确地筛选出那些量价关系健康且VWAP呈现出极端强劲动量的股票，从而提升信号强度和纯度。

    2.  **风险调整后的延迟衰减收益 (Secondary Component):** `(divide(reverse(ts_delay(ts_decay_linear(returns, 25), 5)), add(1, ts_std_dev(returns, 35))))`
        *   **延迟且衰减收益 (`reverse(ts_delay(ts_decay_linear(returns, 25), 5))`):** 创新性地引入了`reverse`和`ts_delay`操作。首先，`ts_decay_linear(returns, 25)`计算过去25天收益率的线性衰减和，给予近期收益更高权重，窗口期从20天延长至25天，以获取更长期的趋势信息并进一步平滑数据。接着，`ts_delay(..., 5)`将其延迟5天，这旨在利用“反转效应”：过去一段时间表现较好的股票，在经历短暂“冷却期”后可能会出现回调。最后，通过`reverse`取负号，意味着我们寻找那些“过去延迟5天看，线性衰减收益出现显著的负向变化”的股票，即短期超涨（或超跌）后进行均值回归的潜力。
        *   **风险调整 (`add(1, ts_std_dev(returns, 35))`):** 将风险调整窗口从30天扩展到35天，使用过去35天收益率标准差 `ts_std_dev(returns, 35)` 进行风险规避。更长的窗口确保了对股票中长期波动风险更全面、更稳定的衡量。该创新之处在于，它筛选的不是简单的高收益，而是那些在经过风险调整后，从“过去短暂高光”回归到“更合理水平”的股票，从而识别出潜在的反转买入或高位卖出机会。

    3.  **价格波动范围与成交量活跃度协同验证 (Auxiliary Component):** `(multiply(sign(subtract(ts_max(high, 8), ts_min(low, 8))), divide(vol, adv(vol, 20))))`
        *   **价格波动范围(`sign(subtract(ts_max(high, 8), ts_min(low, 8)))`):** 引入了基于价格极值的波动范围信号。`ts_max(high, 8)` 计算过去8天最高价的最大值，`ts_min(low, 8)` 计算过去8天最低价的最小值。两者的差值 `subtract(...)` 反映了过去8天股票的最大波动范围。对其取 `sign` 符号，其目的是：如果近期价格波动范围显著扩大（正值），通常预示着不确定性或趋势的酝酿；反之则市场相对平静。这部分旨在捕捉价格行为上的“异常波动”。
        *   **长期成交量活跃度 (`divide(vol, adv(vol, 20))`):** 计算当前成交量与过去20天平均成交量 `adv(vol, 20)` 的比值。窗口期从15天调整到20天，以获取更加稳定和长期的平均成交量水平，反映当前资金介入的强弱和持续性。这弥补了短期成交量活跃度可能受瞬时事件影响的不足，更侧重于长期资金的趋势。
        *   通过乘积结合两者，旨在验证当价格波动放大（或缩小）时，是否有持续的长期成交量活跃度与之匹配。例如，当价格波动剧烈且成交量显著放大，可能预示着趋势的确认或反转的临近；如果波动剧烈但成交量萎缩，则可能意味着假信号。

    应用场景：
    1.  **增强型趋势跟踪与反转策略:** 因子在捕捉VWAP强劲动量和量价健康度的同时，结合了基于时间衰减和延迟的收益反转信号，以及价格波动与长期成交量的配合，能够更全面地识别真假突破和趋势持续性或反转机会。
    2.  **风险收益优化组合构建:** 通过更精细的风险调整（更长的波动率窗口）和对延迟收益的考量，筛选出风险调整后表现更稳健、且具备长期投资价值的标的。
    3.  **市场情绪与主力资金动态分析:** 因子对成交量和VWAP的深度利用，以及价格波动范围的引入，能辅助投资者判断市场是具备较强的上攻动能、还是处于震荡或下跌趋势，以及资金的参与程度。
    4.  **多因子模型的重要补充:** 该因子通过创新的组合和权重，提供了不同于现有因子的独特视角，可增强多因子模型的预测能力和多样性，降低模型对单一类型因子的依赖。

    参数说明：
    - `close`: 收盘价。
    - `vol`: 成交量。
    - `vwap`: 成交量加权平均价。
    - `high`: 最高价。
    - `low`: 最低价。
    - `returns`: 日收益率。
    - `rank(x)`: 对x进行排序。
    - `ts_corr(x, y, d)`: 计算x和y在过去d天内的相关性。
    - `ts_std_dev(x, d)`: 计算x在过去d天内的标准差。
    - `signed_power(x, y)`: 计算x的y次方，并保留x的符号。
    - `ts_delta(x, d)`: 计算x与d天前x的差值。
    - `ts_decay_linear(x, d)`: 计算x在过去d天内的线性衰减加权和。
    - `ts_delay(x, d)`: 计算x在d个周期前的数值。
    - `reverse(x)`: 对x取负。
    - `adv(x, d)`: 计算d天平均值（此处用于成交量）。
    - `sign(x)`: 返回x的符号。
    - `ts_max(x, d)`: 计算x在过去d个周期内的最大值。
    - `ts_min(x, d)`: 计算x在过去d个周期内的最小值。
    """

    # 第一部分：量价波动与VWAP超线性动量融合
    # 1.1 量价波动性捕捉: rank(ts_std_dev(ts_corr(rank(close), rank(vol), 8), 6))
    rank_close = rank(data['close'])
    rank_vol = rank(data['vol'])
    corr_close_vol = ts_corr(rank_close, rank_vol, 8)
    std_dev_corr = ts_std_dev(corr_close_vol, 6)
    ranked_std_dev_corr = rank(std_dev_corr)

    # 1.2 VWAP超线性动量强化 signed_power(ts_delta(vwap, 4), 3.5)
    delta_vwap = ts_delta(data['vwap'], 4)
    signed_power_vwap = signed_power(delta_vwap, 3.5)

    # 1.3 第一部分融合项
    part1_fusion = multiply(ranked_std_dev_corr, signed_power_vwap)

    # 第二部分：风险调整后的延迟衰减收益
    # 2.1 延迟且衰减收益: reverse(ts_delay(ts_decay_linear(returns, 25), 5))
    decay_returns_25 = ts_decay_linear(data['returns'], 25)
    delayed_decay_returns = ts_delay(decay_returns_25, 5)
    reversed_delayed_decay_returns = reverse(delayed_decay_returns)

    # 2.2 风险调整: add(1, ts_std_dev(returns, 35))
    std_dev_returns_35 = ts_std_dev(data['returns'], 35)
    denominator_part2 = add(1, std_dev_returns_35)

    # 2.3 第二部分融合项
    part2_fusion = divide(reversed_delayed_decay_returns, denominator_part2)

    # 第三部分：价格波动范围与成交量活跃度协同验证
    # 3.1 价格波动范围: sign(subtract(ts_max(high, 8), ts_min(low, 8)))
    ts_max_high_8 = ts_max(data['high'], 8)
    ts_min_low_8 = ts_min(data['low'], 8)
    range_high_low = subtract(ts_max_high_8, ts_min_low_8)
    sign_range_high_low = sign(range_high_low)

    # 3.2 长期成交量活跃度: divide(vol, adv(vol, 20))
    adv_vol_20 = adv(data['vol'], 20)
    volume_ratio_long = divide(data['vol'], adv_vol_20)

    # 3.3 第三部分融合项
    part3_fusion = multiply(sign_range_high_low, volume_ratio_long)

    # 最终因子值
    factor = add(part1_fusion, add(part2_fusion, part3_fusion))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
