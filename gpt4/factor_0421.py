import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_std_dev, ts_sum, add, multiply, divide, log, abs, ts_rank, ts_min, ts_delay, adv, subtract

def factor_0421(data, **kwargs):
    """
    数学表达式: subtract(ts_rank(ts_decay_linear(ts_delta(ts_corr(vwap, close, 15), 3), 10), 7), multiply(ts_std_dev(rank(add(high, low)), 12), divide(ts_min(abs(returns), 7), ts_delay(adv(vol, 25), 2))))
    中文描述: DynamicVolatilityFlowTrend 因子旨在更稳定和有效地捕捉市场中的趋势、波动性及资金流动状况。该因子在先前尝试的基础上进行了进一步的参数和逻辑优化，特别是增强了对量价协同变化的敏感度，并细化了在不同市场流动性下波动和极端收益的影响评估。

    **核心思想：**
    1.  **动态量价趋势捕捉 (左侧部分):**
        -   `ts_corr(vwap, close, 15)`: 计算过去15天VWAP与收盘价的相关性。该相关性衡量了市场交易在成交量加权平均价和收盘价上的价格一致性。高相关性可能意味着市场共识强，趋势方向明确。窗口从10天扩大到15天，旨在捕捉更稳健的中期趋势共识。参数 `vwap_close_corr_d = 15`。
        -   `ts_delta(ts_corr(vwap, close, 15), 3)`: 计算上述相关性在过去3天的变化量。这反映了市场共识或趋势强度的方向和速度变化。参数 `corr_delta_d = 3`。
        -   `ts_decay_linear(..., 10)`: 对相关性变化量进行10天线性衰减处理。赋予近期变化更大的权重，同时平滑短期噪音，旨在强调最新的市场趋势动态。窗口从8天扩大到10天，以适应更稳定的衰减。参数 `decay_d = 10`。
        -   `ts_rank(..., 7)`: 对衰减后的量价趋势指标进行7天时间序列排名。标准化其在近期历史上的相对强度，使其在不同股票间更具可比性，并减少极端值影响。窗口从6天扩大到7天。参数 `rank_d = 7`。

    2.  **波动率与资金活跃度修正 (右侧部分):**
        -   `ts_std_dev(rank(add(high, low)), 12)`: 计算过去12天`high`与`low`之和（代表日内波动区间）排名的标准差。捕捉股票在同类市场中的相对波动特性，减少绝对价格的影响，窗口调整为12天。参数 `volatility_rank_add_d = 12`。
        -   `ts_min(abs(returns), 7)`: 计算过去7天日收益率绝对值的最小值。这旨在捕捉市场在短期内极其平静或经历了剧烈波动后迅速稳定下来的信号。使用绝对值，避免了收益率正负方向的影响，更纯粹地关注“平静”状态。窗口调整为7天。参数 `returns_abs_min_d = 7`。
        -   `ts_delay(adv(vol, 25), 2)`: 计算过去25天平均成交量（反映流动性和交易活跃度）并滞后2天。滞后处理确保信息可用性，并提供更具前瞻性的流动性视角。`adv`窗口扩大到25天，以获取更稳定的流动性指标。参数 `adv_d = 25`，`delay_d = 2`。
        -   `divide(ts_min(abs(returns), 7), ts_delay(adv(vol, 25), 2))`: 将短期极端“平静”（收益率绝对值最小值）与滞后交易活跃度（流动性）进行比值。当分子小（市场平静）且分母大（流动性好）时，比值小，可能意味着市场在健康流动性背景下进入了蓄力期；反之，若分子小但分母也小（低流动性下的平静），则暗示市场缺乏活力。
        -   `multiply(ts_std_dev(rank(add(high, low)), 12), divide(...))`: 将日内波动区间排名标准差与上述“平静/流动性”比值相乘。形成一个综合修正项。当市场波动性适中且在良好流动性下出现平静时，修正项可能不会过大影响左侧信号；但在高波动性或低流动性环境下，修正项可能显著影响因子解释。

    **创新性与期望改进：**
    -   **稳健的量价趋势指标：** `ts_corr(vwap, close, 15)`更长时间窗口的相关性旨在识别更稳健的市场共识和趋势，配合差分和衰减，捕捉其动态变化。
    -   **“平静”与“流动性”的交互修正：** 右侧修正项创新性地使用`ts_min(abs(returns), 7)`来量化市场的“平静”程度，并将其与滞后流动性指标`ts_delay(adv, 25)`相结合。这使得因子能够更精确地在**市场异常平静或流动性变化**的关键时刻进行修正，避免在低波动高流动性下忽视潜在趋势，或在高波动低流动性下错误判断风险。
    -   **全面参数优化：** 所有的参数D值都进行了细致调整，旨在优化因子在不同市场阶段的敏感度和稳定性，以期提升IC均值和IR表现，降低噪音，使信号更具实战价值。

    **应用场景：**
    -   **捕捉中期趋势与反转：** 因子值较高可能指示稳健的量价协同趋势，伴随较为有利的市场环境（例如健康流动性下的“平静”期），适合趋势跟踪。因子值快速下降或负值可能预示趋势减弱或面临反转风险，尤其是在波动率上升或流动性恶化时。
    -   **风险识别：** 修正项能够帮助识别在波动率较高或流动性不佳时，市场是否处于“虚假平静”或蓄力状态。
    -   **多因子策略组件：** 作为核心因子，可与其他基本面、技术或情绪因子结合，提升复杂模型的预测能力和收益稳定性。
    """

    # Left part: Dynamic Volume-Price Trend Capture
    # ts_corr(vwap, close, 15)
    corr_vwap_close = ts_corr(data['vwap'], data['close'], 15)
    # ts_delta(ts_corr(vwap, close, 15), 3)
    delta_corr = ts_delta(corr_vwap_close, 3)
    # ts_decay_linear(ts_delta(ts_corr(vwap, close, 15), 3), 10)
    decayed_delta_corr = ts_decay_linear(delta_corr, 10)
    # ts_rank(ts_decay_linear(ts_delta(ts_corr(vwap, close, 15), 3), 10), 7)
    left_part = ts_rank(decayed_delta_corr, 7)

    # Right part: Volatility and Liquidity Correction
    # add(high, low)
    high_plus_low = add(data['high'], data['low'])
    # rank(add(high, low))
    rank_high_plus_low = rank(high_plus_low)
    # ts_std_dev(rank(add(high, low)), 12)
    std_dev_rank_high_plus_low = ts_std_dev(rank_high_plus_low, 12)

    # abs(returns)
    abs_returns = abs(data['returns'])
    # ts_min(abs(returns), 7)
    min_abs_returns = ts_min(abs_returns, 7)

    # adv(vol, 25)
    adv_vol_25 = adv(data['vol'], 25)
    # ts_delay(adv(vol, 25), 2)
    delayed_adv_vol = ts_delay(adv_vol_25, 2)
    # Handle potential division by zero for delayed_adv_vol
    epsilon = 1e-6
    denominator = add(delayed_adv_vol, epsilon)

    # divide(ts_min(abs(returns), 7), ts_delay(adv(vol, 25), 2))
    ratio_calm_liquidity = divide(min_abs_returns, denominator)

    # multiply(ts_std_dev(rank(add(high, low)), 12), divide(...))
    right_part = multiply(std_dev_rank_high_plus_low, ratio_calm_liquidity)

    # Final factor calculation: subtract(left_part, right_part)
    factor = subtract(left_part, right_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
