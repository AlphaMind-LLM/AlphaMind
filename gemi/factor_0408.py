import inspect
import numpy as np
from operators import rank, ts_rank, ts_delta, signed_power, ts_corr, ts_decay_linear, ts_std_dev, add, subtract, multiply, divide, abs

def factor_0408(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_rank(signed_power(ts_delta(add(vwap, pre_close), 15), 4), 20), -1), multiply(ts_decay_linear(ts_corr(returns, ts_delta(amount, 10), 40), 25), 0.5), abs(ts_std_dev(divide(abs(subtract(high, low)), open), 12))))
    中文描述: VolPriceMomentumFundingResilience因子旨在捕捉市场中短期价格与成交量的复合动态，结合了更长周期和更敏感的价格反转动能、深度资金流动协同和波动率的鲁棒韧性。该因子由三部分构成：

    1.  **深度价格反转动能：** `multiply(ts_rank(signed_power(ts_delta(add(vwap, pre_close), 15), 4), 20), -1)`。
        -   `add(vwap, pre_close)`：结合了成交量加权平均价(VWAP)和前一日收盘价，更全面地反映市场平均成本和价格延续性的结合。这可以更好地捕捉价格重心和历史支撑阻力位。
        -   `ts_delta(..., 15)`：计算（VWAP+Pre_Close）的15日变化量，捕捉中短期价格合力的变化速度。窗口期延长至15天，旨在平滑短期噪音，提取更稳健的趋势信号。
        -   `signed_power(..., 4)`：对变化量进行四次方并保留符号，极大化放大趋势反转的信号。相比于平方，这种操作对微小的变化更敏感，对强烈趋势的逆转信号识别更强。
        -   `ts_rank(..., 20)`：计算过去20天该信号的排名，以相对强度衡量当前动能所处的历史位置。窗口期进一步延长，旨在捕捉更具持续性和历史对比意义的排名信号。
        -   `multiply(..., -1)`：对排名结果取负，使得价格短期表现越差（或超涨越明显），反转势能越大，该部分值越高，以捕捉反转机会。

    2.  **增强资金深入协同性：** `multiply(ts_decay_linear(ts_corr(returns, ts_delta(amount, 10), 40), 25), 0.5)`。
        -   `ts_delta(amount, 10)`：计算过去10天成交额的日变化量，关注资金流入流出的速度和强度，相比7天窗口期，10天能捕获更稳定且具惯性的资金动向。
        -   `ts_corr(returns, ts_delta(amount, 10), 40)`：计算过去40天收益率与成交额10日变化量的相关性。相比35天窗口期，40天提供更长期的量价协同信号，有助于识别深层次的资金推动。
        -   `ts_decay_linear(..., 25)`：对上述相关性进行25天的线性衰减加权，赋予近期量价关系更大的权重，并进一步延长衰减期，平滑短期噪音，使信号更具弹性。
        -   `0.5`：赋予该项权重，相比0.6，进一步略微降低了资金协同部分的权重，以平衡其他部分的影响，同时防止单一维度的过强信号。

    3.  **波动幅度的鲁棒与开盘价韧性：** `abs(ts_std_dev(divide(abs(subtract(high, low)), open), 12))`。
        -   `abs(subtract(high, low))`：计算日内振幅的绝对值。
        -   `divide(..., open)`：将日内振幅归一化。通过除以开盘价 (open) 而非Pre_close或VWAP，可以更直接地衡量日内波动相对于开盘价格的变化比例，减少日内交易或其他复杂计算带来的潜在噪音。开盘价是当日交易的起点，对波动的归一化具有基准意义。
        -   `ts_std_dev(..., 12)`：计算归一化日内波幅在过去12天的标准差，反映日内波动率的稳定性和韧性。窗口期再次延长，旨在探测更稳定的波动模式。
        -   `abs(...)`：对标准差结果取绝对值，强调其数值大小。

    最终因子通过将这三部分进行加总后进行排名。创新之处在于：1) 价格反转部分使用前一日收盘价结合VWAP，并进一步使用四次方和更长的窗口期，追求更深层次和敏感的反转信号；2) 资金协同部分调整了成交额变化量的周期和相关性的周期，并再次调整权重和衰减期，旨在捕捉更具持续性的资金流信号而不过分依赖；3) 波动韧性部分将归一化基准从前一收盘价改为开盘价，并延长了标准差的周期，以提供更具鲁棒性且规避日内VWAP扰动的波动率信号。这样设计的因子能够更全面、灵敏且具有更高置信度地识别价格-成交量-波动率之间的复杂关系，以期获得更稳定的超额收益。

    应用场景：
    1.  **识别深层趋势转变信号：** 因子高值指示股票在价格动能、资金支持和波动模式上均出现积极变化，可能预示短期反转买入机会或回调卖出机会，且信号的置信度更高。
    2.  **筛选具备健康量价结构的优质标的：** 因子综合考虑了长期与短期量价关系，有助于识别那些价格变动得到资金有效支持，并且波动模式健康的股票。
    3.  **波动率控制与风险管理：** 波动韧性部分有助于衡量股票在价格调整或上涨过程中，其内部波动的稳定程度，辅助风险管理和策略优化。
    4.  **多策略复合构建：** 作为综合性因子，可与基本面、情绪类因子结合，构建多维度增强型策略，尤其适合中短线交易。
    """

    # 1. 深度价格反转动能
    vwap_pre_close_sum = add(data['vwap'], data['pre_close'])
    delta_vwap_pre_close = ts_delta(vwap_pre_close_sum, d=15)
    signed_power_delta = signed_power(delta_vwap_pre_close, y=4)
    rank_signed_power = ts_rank(signed_power_delta, d=20)
    part1_momentum = multiply(rank_signed_power, -1)

    # 2. 增强资金深入协同性
    delta_amount = ts_delta(data['amount'], d=10)
    corr_returns_delta_amount = ts_corr(data['returns'], delta_amount, d=40)
    decayed_corr = ts_decay_linear(corr_returns_delta_amount, d=25)
    part2_funding_synergy = multiply(decayed_corr, 0.5)

    # 3. 波动幅度的鲁棒与开盘价韧性
    abs_daily_range = abs(subtract(data['high'], data['low']))
    normalized_abs_daily_range = divide(abs_daily_range, data['open'])
    std_dev_normalized_range = ts_std_dev(normalized_abs_daily_range, d=12)
    part3_volatility_resilience = abs(std_dev_normalized_range)

    # 最终因子组合：将三部分相加，然后进行最终排名
    factor_combined_sum = add(add(part1_momentum, part2_funding_synergy), part3_volatility_resilience)
    factor = rank(factor_combined_sum)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
