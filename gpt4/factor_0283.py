import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, signed_power, multiply, divide

def factor_0283(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_delta(ts_corr(close, ts_std_dev(high, 20), 10), 5))) * (rank(ts_decay_linear(vwap, 5)) / (1 + signed_power(ts_corr(rank(vol), ts_delta(close, 5), 10), 2)))
    中文描述: 该因子旨在捕捉价格动量反转与成交量加权动能的协同效应。它结合了收盘价与最高价波动性的相关性变化、VWAP的线性衰减趋势，以及成交量排名与短期收盘价变化的非线性相关性。其核心思想是，当价格与波动性的关联性出现显著反转信号时，结合成交量加权平均价的近期趋势和成交量活跃度与价格短期变化之间的非线性关系，以识别具有更强、更稳定的反转潜力股票。

    具体而言：
    1. `ts_corr(close, ts_std_dev(high, 20), 10)`: 计算过去10天收盘价与过去20天最高价标准差（代表高点波动性）的相关性。这里采用最高价的波动性，旨在更敏感地捕捉多头情绪或压力的极端变化，而非仅仅是收盘价的平均波动性。高相关性可能表示价格上涨伴随波动性增加（或下跌伴随波动性减少），低相关性或负相关性可能预示趋势的转折。
    2. `ts_delta(..., 5)`: 计算上述相关性在5天内的变化。这能够捕捉相关性的短期变化率，识别出动量变化的拐点。
    3. `-1 * rank(...)`: 对上述相关性变化率进行负向排序。变化率越小（即相关性下降或负向变化越明显），因子值越大，这旨在识别潜在的反转机会，例如当价格趋势与高点波动性的正相关性显著减弱或变为负相关时，可能预示动量反转。
    4. `rank(ts_decay_linear(vwap, 5))`: 对过去5天VWAP的线性衰减值进行排序。VWAP的衰减有助于强调近期成交加权价格的重要性，并捕捉其短期趋势，反映了资金介入的成本变化。
    5. `ts_delta(close, 5)`: 计算过去5天收盘价的变化，代表短期价格动量。
    6. `ts_corr(rank(vol), ts_delta(close, 5), 10)`: 计算过去10天基于成交量排名与5日收盘价变化的相关性。这项旨在衡量成交量活跃度与价格短期动量之间的关系。强正相关可能意味着成交量放量时伴随强劲上涨，反之则可能在下跌时放量，反映了资金对短期趋势的态度。
    7. `(1 + signed_power(..., 2))`: 对`ts_corr`项使用`signed_power`函数进行平方（保留符号），并加1作为分母。`signed_power`提高了相关性绝对值的敏感度，使得更强的量价偏离（无论是正相关还是负相关）在分母中产生更大的影响，从而在最终因子值中起到“抑制”作用。加1是为了避免分母为零，同时确保分母始终为正。

    **应用场景：**
    *   **捕捉增强型反转机会：** 因子值较高时，可能表示动量反转信号明确（价格与高点波动性相关性减弱），同时VWAP趋势有利，且成交量与短期价格动能之间存在非线性关联的偏离（例如，在价格下跌时成交量显著放大或缩小，预示资金异动）。这可能预示股票处于超卖或超买状态，有望发生更显著的短期反转。
    *   **高阶量价关系异动监测：** 该因子深入挖掘了价格、波动性、成交量的复杂动态，特别是引入了最高价波动性和成交量与短期价格动量之间的非线性关系，能够识别传统指标难以捕捉的、更微妙的量价异动。
    *   **结合市场环境判断：** 在市场处于震荡或情绪化阶段，该因子可能表现更佳，因为它侧重于捕捉动能衰竭和资金流动的细微变化。
    """

    # Part 1: 捕捉价格动量与最高价波动性同步性的变化
    # 计算过去20天最高价的标准差 (波动性), 使用最高价的波动性可能更好地捕捉抵抗压力或上涨动能
    high_std_dev = ts_std_dev(data['high'], 20)
    # 计算收盘价与最高价波动性的10天相关性
    corr_close_high_volatility = ts_corr(data['close'], high_std_dev, 10)
    # 计算相关性的5天变化量
    delta_corr_close_high_volatility = ts_delta(corr_close_high_volatility, 5)
    # 对变化量进行负向排序，以便于反转捕捉
    rank_delta_corr = multiply(-1, rank(delta_corr_close_high_volatility, rate=2))

    # Part 2: 结合VWAP和成交量与短期价格动量的非线性关系
    # 对VWAP进行5天线性衰减，并排序
    decay_vwap = ts_decay_linear(data['vwap'], 5)
    rank_decay_vwap = rank(decay_vwap, rate=2)

    # 计算短期价格动量：5天收盘价变化
    delta_close = ts_delta(data['close'], 5)
    # 计算成交量排名
    rank_volume = rank(data['vol'], rate=2)
    # 计算成交量排名与短期收盘价变化的10天相关性
    corr_rank_volume_delta_close = ts_corr(rank_volume, delta_close, 10)
    
    # 使用signed_power将相关性平方化并保持符号，然后加1作为分母，增强对强相关性的抑制作用
    # signed_power(x, 2) 相当于 x * abs(x)
    denominator_component = signed_power(corr_rank_volume_delta_close, 2)
    denominator = 1 + denominator_component # 避免分母为0，且确保分母始终为正

    # 组合第二部分：rank(ts_decay_linear(vwap, 5)) / (1 + signed_power(ts_corr(rank(vol), ts_delta(close, 5), 10), 2))
    combo_part2 = divide(rank_decay_vwap, denominator)

    # 最终因子计算：两个部分的乘积
    factor = multiply(rank_delta_corr, combo_part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
