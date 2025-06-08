import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, signed_power, subtract

def factor_0298(data, **kwargs):
    """
    数学表达式: subtract(rank(ts_corr(ts_delta(close, 3), ts_rank(amount, 15), 10)), ts_decay_linear(signed_power(ts_delta(vwap, 2), 0.75), 10))
    中文描述: PriceMomentumVwapDivergence因子旨在通过分析价格短期动量与成交额的协同效应，以及成交量加权平均价的非线性动量衰减，来识别市场趋势的健康度与潜在的转折点。

    **价格-成交额协同部分 (Price-Amount Synergy):**
    1. `ts_delta(close, 3)`: 计算收盘价的3日变化量，捕捉较短期的价格动量。
    2. `ts_rank(amount, 15)`: 对成交额进行15日时间序列排名，平滑成交额数据并突出其相对强度，反映资金参与的持续性。
    3. `ts_corr(ts_delta(close, 3), ts_rank(amount, 15), 10)`: 计算3日收盘价变化与15日成交额排名在过去10天内的相关性。高（正或负）相关性表明价格动量得到了成交额的有效支持，例如放量上涨或放量下跌。
    4. `rank(...)`: 对上述相关性结果进行全局横截面排名，标准化协同强度，便于不同股票间的比较。这一部分旨在量化价格动量与资金活跃度之间的协同效应，识别健康的趋势。

    **VWAP非线性动量衰减部分 (VWAP Nonlinear Momentum Decay):**
    1. `ts_delta(vwap, 2)`: 计算成交量加权平均价(vwap)的2日变化量，反映短期内资金加权平均价格的移动方向。
    2. `signed_power(..., 0.75)`: 对vwap变化量进行有符号幂次处理，幂次为0.75。这**创新性地**介于线性动量（幂次为1）和传统的平方根（幂次为0.5）之间，目的是在放大强动量信号的同时，避免0.5次方的过度压缩，更好地捕捉中等强度的vwap动量。该操作保留原符号，放大高波动信号，但相比0.5次方的开方操作，对大数值的放大程度减弱，对小数值的压缩程度也减弱，旨在平滑极端波动。
    3. `ts_decay_linear(..., 10)`: 对处理后的vwap动量进行10日线性衰减处理，赋予近期数据更高的权重，使其更能反映当前资金重心的变化趋势。

    **最终组合:**
    因子通过`subtract()`函数，将“价格-成交额协同”的排名减去“VWAP非线性动量衰减”的结果。其核心创新点在于：
    - **异构动量耦合**：结合了传统价格动量与创新性处理的vwap动量，从不同视角捕捉市场力量。
    - **VWAP动量非线性处理**：采用了0.75的幂次对vwap变化量进行处理，相比0.5的幂次更温和，能更细致地识别中等强度的资金流向信号，避免过度放大或压缩，使得因子对市场变化的响应更加敏感和精确。
    - **协同与衰减的对比**：通过对比价格动量与成交额的协同强度以及VWAP动量的衰减情况，判断市场趋势的内在质量。若价格-成交额协同性较高但VWAP动量衰减较慢，可能意味着趋势健康且资金持续流入；反之，若协同性较差或VWAP动量衰减加速，则可能预示趋势潜在的疲软或逆转。

    **应用场景：**
    1. **趋势强度与持续性评估:** 因子值较高可能预示着股票在价格和成交额共同推动下形成健康趋势，且资金重心变化持续有力，暗示趋势的稳定和延续。
    2. **潜在趋势转折探测:** 因子值异常低，例如价格与成交额协同性差，同时vwap动量衰减加速，可能暗示当前趋势动能耗尽，市场可能临近反转。
    3. **资金流向健康度分析:** 通过因子判断是价格虚高（低协同性）还是有真实资金推动（高协同性），辅助投资者做出更明智的决策。
    4. **多因子模型集成:** 可作为多因子模型中的一个模块，识别那些资金流入明确、价格动能与量能匹配、且VWAP动量健康的优质股票。
    """

    # 价格-成交额协同部分
    delta_close = ts_delta(data['close'], d=3)
    ts_rank_amount = ts_rank(data['amount'], d=15)
    corr_price_amount = ts_corr(delta_close, ts_rank_amount, d=10)
    rank_price_amount_synergy = rank(corr_price_amount)

    # VWAP非线性动量衰减部分
    delta_vwap = ts_delta(data['vwap'], d=2)
    signed_power_delta_vwap = signed_power(delta_vwap, 0.75)
    decayed_vwap_momentum = ts_decay_linear(signed_power_delta_vwap, d=10)

    # 最终因子组合
    factor = subtract(rank_price_amount_synergy, decayed_vwap_momentum)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data