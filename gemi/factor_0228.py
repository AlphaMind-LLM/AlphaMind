import inspect
import numpy as np
from operators import rank, ts_rank, divide, subtract, add, multiply, ts_decay_linear, ts_sum, ts_std_dev

def factor_0228(data, **kwargs):
    """
    数学表达式: (-1 * rank(multiply(ts_rank(divide(subtract(close, open), add(subtract(high, low), 0.001)), 5), ts_decay_linear(divide(ts_sum(vol, 60), add(ts_std_dev(close, 60), 0.001)), 10))))
    中文描述: PriceMomentumQualityTrend 因子旨在捕捉短期价格动能、中长期成交量强度与波动率之间的协同关系，并强调近期趋势的有效性。其核心思想是，当短期日内价格爆发力强劲（由特异化价格能量比衡量），并且这种爆发力伴随着中长期（60天）内成交量总和相对于其收盘价波动性呈现线性衰减趋势时，表明市场可能处于一种由量能驱动、且风险可控的健康或潜在趋势延续状态。因子值越高（负值越小），表示短期爆发力、中长期量能强度与低波动性之间的正向协同越显著。

    **计算逻辑：**
    1.  **价格能量比的时序排名 (ts_rank(divide(subtract(close, open), add(subtract(high, low), 0.001)), 5))**：
        *   这部分沿用了 `factor_0124` 中的“价格能量比”概念，即 `(close - open) / ((high - low) + 0.001)`，旨在衡量当日价格波动中主要涨跌幅的占比。将其进行5日时间序列排名，以突出近期价格日内动能的相对强度和稳定性。这代表了短期价格爆发力。
    2.  **量能强度波动比的线性衰减 (ts_decay_linear(divide(ts_sum(vol, 60), add(ts_std_dev(close, 60), 0.001)), 10))**：
        *   **量能强度波动比 (divide(ts_sum(vol, 60), add(ts_std_dev(close, 60), 0.001)))**：计算过去60天的累计成交量除以过去60天的收盘价标准差。这个比率旨在衡量中长期（60天）的成交量强度（通过累计成交量）相对于其价格波动性。较高的比率可能意味着在相对较低的波动下有显著的成交量支撑，代表稳定的趋势和资金流入。
        *   **线性衰减 (ts_decay_linear(..., 10))**：对上述量能强度波动比进行10天的线性衰减加权。这强调了近期成交量驱动的稳定趋势的重要性，即我们更关注最近10天内这种稳定趋势的持续性。分母中加0.001是为了避免除以零。
    3.  **综合与排名反转**：
        *   将步骤1的价格能量比时序排名与步骤2的线性衰减后的量能强度波动比进行**乘积**。乘积操作旨在寻找短期价格爆发力与中长期量能强度及低波动率的共同发生。
        *   最后，对乘积结果进行**全市场横截面排名并取负**。取负操作使得因子值越大（负值越小），代表其信号越强，即短期价格动能、中长期量能强度与低波动性之间的协同作用越显著。

    **应用场景：**
    *   **量价共振趋势捕捉**：用于筛选那些短期内有价格爆发力，且中长期成交量活跃、波动率较低的股票，可以作为趋势跟踪和资金流入策略的有效指标。
    *   **价值发现与动量**：结合了传统动量因子未充分考虑的量能质量，有助于识别更可持续的动量股票。
    *   **风险规避的量化投资**：因子中包含了波动率考量，可在追求收益的同时控制风险。
    """

    # 1. 价格能量比的时序排名
    # (close - open)
    close_minus_open = subtract(data['close'], data['open'])

    # (high - low) + 0.001
    high_minus_low_plus_001 = add(subtract(data['high'], data['low']), 0.001)

    # (close - open) / ((high - low) + 0.001)
    price_energy_ratio = divide(close_minus_open, high_minus_low_plus_001)

    # ts_rank(price_energy_ratio, 5)
    ts_rank_price_energy = ts_rank(price_energy_ratio, d=5)

    # 2. 量能强度波动比的线性衰减
    # ts_sum(vol, 60)
    ts_sum_vol_60 = ts_sum(data['vol'], d=60)

    # ts_std_dev(close, 60)
    ts_std_dev_close_60 = ts_std_dev(data['close'], d=60)

    # add(ts_std_dev(close, 60), 0.001) - 避免除以零
    ts_std_dev_close_60_plus_epsilon = add(ts_std_dev_close_60, 0.001)

    # divide(ts_sum(vol, 60), add(ts_std_dev(close, 60), 0.001))
    volume_volatility_ratio = divide(ts_sum_vol_60, ts_std_dev_close_60_plus_epsilon)

    # ts_decay_linear(volume_volatility_ratio, 10)
    decayed_volume_volatility_ratio = ts_decay_linear(volume_volatility_ratio, d=10)

    # 3. 综合与排名反转
    # multiply(ts_rank_price_energy, decayed_volume_volatility_ratio)
    intermediate_result = multiply(ts_rank_price_energy, decayed_volume_volatility_ratio)

    # -1 * rank(intermediate_result)
    factor = multiply(-1, rank(intermediate_result))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data