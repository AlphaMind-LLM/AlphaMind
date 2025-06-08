import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, signed_power, subtract, add

def factor_0258(data, **kwargs):
    """
    数学表达式: subtract(ts_decay_linear(rank(ts_corr(ts_delta(close, 1), rank(vol), 5)), 5), ts_rank(signed_power(ts_delta(add(vwap, close), 3), 0.75), 10))
    中文描述: AlphaTrendDivergence因子结合了短期价格动量、成交量结构变化以及综合价格重心的非线性波动，旨在识别市场趋势的潜在转折点和资金流动的细微变化。该因子分为两个核心部分：

    第一部分 (Alpha Trend): 首先计算收盘价的1日变化量 (ts_delta(close, 1))，这反映了股票的即时价格动能。接着，对成交量进行全局排名 (rank(vol))，以突出相对活跃的股票，并平滑成交量的瞬时波动。然后，计算这两者在过去5个交易日内的相关性 (ts_corr(ts_delta(close, 1), rank(vol), 5))，旨在捕获价格变化与成交量协同作用的程度。最后，对计算出的相关性进行5日线性衰减 (ts_decay_linear(..., 5))，这意味着近期的数据点被赋予更高的权重，从而使因子对最新的市场动态更敏感。衰减后的结果再进行全局排名 (rank(...))。

    第二部分 (Divergence Pulse): 这一部分聚焦于更加全面的价格重心动态。它首先计算成交量加权平均价(vwap)和收盘价(close)之和的3日变化量 (ts_delta(add(vwap, close), 3))，这个‘综合价格’能够更好地代表股票的整体交易区间和价值中枢的变动。为了放大强烈的波动信号，并压缩微小的波动，我们对这个变化量应用有符号幂次运算 (signed_power(..., 0.75))。这里选择0.75次幂，介于0.5和1之间，旨在在增强显著波动的同时，维持一定的线性关系，避免过度放大噪音。最后，对处理后的结果进行10日时间序列排名 (ts_rank(..., 10))，以衡量综合价格重心的非线性动量的相对强度和持续性。

    最终组合: 将第一部分（Alpha Trend）的结果减去第二部分（Divergence Pulse）的结果 (subtract(..., ...))。较高的因子值表明，尽管短期价格和成交量可能协同呈现某种趋势（如放量上涨），但综合价格重心的非线性动量相对较弱或出现相反的信号。这可能预示着当前趋势的内在支撑不足，或者市场正在经历资金流动的微妙变化，可能导致趋势逆转或盘整。相反，较低的因子值可能意味着综合价格重心动量强劲，但短期价格和成交量协同性出现背离，暗示隐藏的买卖压力。

    应用场景：
    1. 趋势反转识别：当因子值达到极端（高或低）时，可以作为潜在的短期或中期趋势反转信号。
    2. 资金流向洞察：通过结合vwap和close，更全面地反映市场价格重心，帮助判断资金的真实意图。
    3. 交易信号增强：可与其他确认性指标结合，作为多因子模型中的补充因子，用于更精准地把握入场和出场时机，尤其是在趋势性市场中。
    4. 风险管理：识别“虚假繁荣”或“被低估”的市场状态，辅助风险控制和仓位调整。
    """

    # 第一部分 (Alpha Trend):
    # 1. 计算收盘价1日变化量
    delta_close = ts_delta(data['close'], d=1)
    
    # 2. 对成交量进行全局排名
    rank_vol = rank(data['vol'])
    
    # 3. 计算价格变化量与成交量排名之间的5日相关性
    corr_price_vol_rank = ts_corr(delta_close, rank_vol, d=5)
    
    # 4. 对相关性进行5日线性衰减
    decayed_corr = ts_decay_linear(corr_price_vol_rank, d=5)

    # 5. 对衰减后的相关性进行全局排名
    alpha_trend_part = rank(decayed_corr)

    # 第二部分 (Divergence Pulse):
    # 1. 计算 (vwap + close)
    vwap_plus_close = add(data['vwap'], data['close'])
    
    # 2. 计算 (vwap + close) 的3日变化量
    delta_vwap_plus_close = ts_delta(vwap_plus_close, d=3)
    
    # 3. 对变化量进行有符号幂次处理 (0.75次方)
    signed_power_delta_composite = signed_power(delta_vwap_plus_close, 0.75)
    
    # 4. 对处理后的进行10日时间序列排名
    divergence_pulse_part = ts_rank(signed_power_delta_composite, d=10)

    # 最终因子：Alpha Trend 减去 Divergence Pulse
    factor = subtract(alpha_trend_part, divergence_pulse_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()