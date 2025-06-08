import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_decay_linear, adv, ts_rank, ts_std_dev, add, divide, multiply, sign, subtract

def factor_0369(data, **kwargs):
    """
    数学表达式: (multiply(rank(ts_decay_linear(vwap, 5)), ts_rank(ts_corr(ts_delta(close, 2), adv(vol, 20), 10), 5))) / (add(ts_std_dev(returns, 60), 1)) * (sign(ts_corr(high, low, 5)))
    中文描述: 本创新因子 SmartPriceVolumeMomentumFactor 旨在结合量价关系、日内价格波动和长期稳定性，挖掘兼具动量趋势和内部稳健性的优质资产。其核心思想在于：捕捉 VWAP 的短期衰减趋势、价格变化与长期成交量的相关性，并结合长期收益率波动率进行风险调整，同时引入高低价相关性作为内部一致性指标。高因子值预示着股票在价格动量方面表现良好，且其动量得到成交量支持，同时在日内波动上显示出一定的一致性，且经过波动率调整后具有更好的风险收益特征。

    具体构建逻辑如下：
    1.  **成交量加权平均价（VWAP）的短期衰减线性排名**：
        *   `ts_decay_linear(vwap, 5)`：对 VWAP 进行 5 日线性衰减处理。这使得近期 VWAP 对结果的影响更大，能够捕捉到近期成交量加权平均价的趋势性变化。
        *   `rank(...)`：对衰减后的 VWAP 进行排名。将其标准化到 0-1 之间，用于与其他部分组合。这一部分旨在捕捉近期市场交易的主流价格动向，并强调了最新交易价格的重要性。

    2.  **价格变化与长期成交量相关性的时序排名**：
        *   `ts_delta(close, 2)`：计算收盘价的 2 日变化量，捕捉短期价格动量。
        *   `adv(vol, 20)`：计算 20 日平均成交量，作为衡量市场活跃度的长期指标。与 `factor_0231` 中的 `adv(vol, 20)` 保持一致，用于衡量市场对价格变化的响应程度。
        *   `ts_corr(ts_delta(close, 2), adv(vol, 20), 10)`：计算短期价格变化与长期平均成交量之间的 10 日相关性。这部分旨在捕捉量价配合的稳定趋势，即价格变化是否得到持续的交易活跃度支持。与 `factor_0231` 中 `ts_corr(rank(ts_decay_linear(close, 10)), adv(vol, 20), 10)` 相比，直接使用 `ts_delta(close, 2)` 强调了动量方向，而不再是排名后的价格，且简化了衰减处理，旨在捕捉更直接的量价协同。
        *   `ts_rank(..., 5)`：对该相关性进行 5 日时序排名。这有助于识别相关性趋势的强度和持续性，而不是简单的一个瞬时值，类似于 `factor_0231` 的处理方式，但窗口期更短，强调近期趋势。

    3.  **长期波动率和近期高低价相关性符号调整**：
        *   `ts_std_dev(returns, 60)`：使用过去 60 日的日收益率标准差作为分母进行调整，并加 1 防止除以 0。这借鉴了 `factor_0231` 和 `factor_0130` 中波动率调整的思路，但采用了中等期（60日）波动率，以平衡短期噪音和长期稳定性，确保因子值的可比性和风险中性。
        *   `sign(ts_corr(high, low, 5))`：引入近 5 日最高价和最低价相关性的符号来调整最终因子的方向和大小。这是一个创新点，高低价相关性反映了日内价格波动的内在结构；当高低价呈正相关时，说明日内波动趋势一致，可能预示着强劲的单边行情或高波动性状态。如果相关性为正（符号为 1），则因子值方向保持不变；如果为负（符号为 -1），则因子值反向。这旨在筛选出那些不仅有动量，且日内价格波动内部一致性高的标的。

    **创新点**：
    *   **VWAP衰减趋势的引入**：直接对 VWAP 进行衰减排名，更直观地捕捉了近期有成交量支持的价格趋势，而非仅仅是收盘价或高低价中值。
    *   **改良的量价关系衡量**：使用 `ts_delta(close, 2)` 捕获短期价格动量，直接与 `adv(vol, 20)` 进行相关性分析，简化了价格端的处理，更关注价格变动的直接量化支撑。
    *   **高低价相关性符号调整**：创新性地引入 `sign(ts_corr(high, low, 5))` 作为乘数，此部分借鉴了 `factor_0231` 的符号调整，但其计算逻辑不同。此符号调整旨在衡量日内价格波动的内在一致性。当高低价变化趋于一致时（相关性高），说明市场力量主导单边走势，使得因子信号更具指向性。
    *   **平衡的波动率调整**：采用 60 日的收益率标准差，既考虑了长期风险，又避免了过长的周期可能带来的滞后性。

    **应用场景**：
    *   **动量跟踪策略**：因子值较高的股票可能显示出强劲的、有持续成交量支持的上升趋势，可用于构建动量多头策略。
    *   **风险量化与管理**：通过波动率调整，筛选出单位风险下收益潜力更大的标的。因子值的异常变化也可作为市场情绪或风险水平变化的信号。
    *   **多因子组合构建**：作为一个结合了价格动量、量价关系和内部波动一致性的综合因子，可与其他基本面、情绪或技术因子结合，增强模型的预测能力和稳健性。
    """

    # 1. 成交量加权平均价（VWAP）的短期衰减线性排名
    decay_linear_vwap = ts_decay_linear(data['vwap'], d=5)
    rank_decay_linear_vwap = rank(decay_linear_vwap, rate=2)

    # 2. 价格变化与长期成交量相关性的时序排名
    delta_close = ts_delta(data['close'], d=2)
    adv_vol = adv(data['vol'], d=20)
    corr_delta_close_adv_vol = ts_corr(delta_close, adv_vol, d=10)
    ts_rank_corr = ts_rank(corr_delta_close_adv_vol, d=5)

    # 3. 长期波动率和近期高低价相关性符号调整
    std_dev_returns = ts_std_dev(data['returns'], d=60)
    denominator = add(std_dev_returns, 1)

    corr_high_low = ts_corr(data['high'], data['low'], d=5)
    sign_corr_high_low = sign(corr_high_low)

    # 组合计算
    numerator = multiply(rank_decay_linear_vwap, ts_rank_corr)
    
    # Ensure denominator is not zero before division
    # Replacing NaN with 1 to avoid division by 0 during initial calculation and then letting division handle potential NaNs from other parts
    denominator_safe = np.where(denominator == 0, np.nan, denominator) # Use np.where to handle potential 0 values where add(std_dev_returns, 1) could be 1 for very stable assets.
    
    factor_val = multiply(divide(numerator, denominator_safe), sign_corr_high_low)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor_val
    return data.sort_index()
