import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_delta, ts_rank, ts_std_dev, add, ts_min, divide, ts_corr, ts_scale, abs, signed_power, multiply

def factor_0309(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_decay_linear(vwap, 5))) * (divide(ts_rank(divide(ts_std_dev(high, 20), add(ts_min(ts_std_dev(close, 20), 5), 1e-6)), 10), add(1, ts_scale(abs(ts_corr(rank(free_mv), ts_delta(close, 5), 10)), 5))) + divide(ts_rank(ts_corr(rank(vol), ts_decay_linear(close, 5), 10), 5), add(1, ts_scale(abs(ts_delta(ts_rank(ts_corr(rank(vol), ts_delta(close, 5), 10), 5), 5)), 5))))
    中文描述: MomentumReversalVolatilityDispersionFusion（动量反转波动率分散融合因子）旨在更稳定高效地捕捉市场动量反转、波动率结构异动以及量价关系深层背离的协同效应。该因子沿用了VWAP的近期趋势、高点波动率与收盘价波动率的相对强度、流通市值与短期价格动量的协同关系，并强化了成交量与衰减收盘价趋势相关性的变化信号。其核心思想是，当VWAP显示出价格超跌或上涨动能衰竭时，结合高点波动率相对于整体波动率的放大效应（可能预示市场情绪极端化），并通过流通市值与短期价格动量之间的非线性相关性进行调节，并进一步通过量价协同效应的变化信号进行强化，以识别具有更强、更稳定的反转潜力或趋势延续的股票。相较于前一版本，本因子对分母部分的`signed_power`改用`ts_scale(abs(...))`进行标准化，旨在提高分母的平滑性和稳定性，减少极端值的影响，从而提升整体因子的鲁棒性。

    具体而言：
    1. `-1 * rank(ts_decay_linear(vwap, 5))`: 对过去5天VWAP的线性衰减值进行负向排序。VWAP的衰减有助于强调近期成交加权价格的重要性，并捕捉其短期趋势，反映了资金介入的成本变化。负向排序使得VWAP下降越显著（或上升势头减弱），因子值越大，旨在捕捉潜在的反转信号。这一部分与参考因子factor_0302和factor_0283的第一部分类似，强调了利用VWAP趋势作为反转信号的核心。
    2. `ts_std_dev(high, 20)`: 计算过去20天最高价的标准差，捕捉高点波动性，反映多头情绪或压力的极端变化。
    3. `ts_min(ts_std_dev(close, 20), 5)`: 计算过去20天收盘价标准差在过去5天内的最小值，代表收盘价的稳健波动率下限，用于衡量整体波动率的健康度。添加一个小常数1e-6避免除零。
    4. `divide(ts_std_dev(high, 20), add(ts_min(ts_std_dev(close, 20), 5), 1e-6))`: 高点波动率与稳健收盘价波动率的比值，该比值越高，表示在相对稳定的波动背景下，高点波动更为显著，暗示市场可能存在恐慌或过度乐观情绪。这一部分借鉴了factor_0302和factor_0283对波动率的运用。
    5. `ts_rank(..., 10)`: 对波动率比值在10天内进行排名，量化其相对强度，排名越高，高点波动率的相对重要性越大。
    6. `ts_corr(rank(free_mv), ts_delta(close, 5), 10)`: 计算过去10天基于流通市值排名与5日收盘价变化的相关性。衡量不同市值股票的活跃度与价格短期动量之间的关系。`ts_scale(abs(...), 5)` 对其绝对值进行5天标准化，并加1作为分母，相比`signed_power`，`ts_scale`可以提供更平滑的调节，减少极端值的影响，从而确保分母在0到2之间，且始终为正，提高因子的鲁棒性。它更强调了“市值效应”与价格动量之间强关联时因子强度的平滑调节。
    7. `ts_corr(rank(vol), ts_decay_linear(close, 5), 10)`: 创新性地引入成交量排名与5天线性衰减收盘价的相关性。线性衰减收盘价能更好地反映近期价格趋势和其强弱，与成交量排名相关性可以捕捉量能对近期价格趋势的支持或背离。例如，价格上涨但成交量与衰减价格趋势的相关性下降，可能预示上涨乏力。这部分结合了factor_0026（量价关系）和factor_0283（量价相关性）的思路，并引入了`ts_decay_linear(close, 5)`来平滑价格趋势。
    8. `ts_delta(ts_rank(ts_corr(rank(vol), ts_delta(close, 5), 10), 5), 5)`: 这是一个关键的“量价协同变化”信号的进一步优化。首先计算的成交量排名与短期收盘价相关性，然后对其进行5天周期内的`ts_rank`，最后再计算这个排名的5天变化量。当这个变化量为负且显著时（即量价协同的强度在下降），即使价格还在惯性运动，也可能预示着量能支撑的瓦解。与前一版本不同的是，此版本将该部分作为第二个加项的分母，且使用`ts_scale(abs(...), 5)`进行标准化，确保分母始终为正值并通过其大小来调节因子。当分母值小（强量价背离）时，该部分对因子贡献更大，从而更敏感地捕捉量价背离导致的反转信号。这部分结合了factor_0046中对VWAP变化的排名，以及factor_0026中对量价关系的判断。

    **核心创新点：**
    *   **分母结构的优化与标准化平滑：** 将原有多重负向排序和除法结合的方式，调整为两个主要加项，每个加项有其独立的强度调节分母。特别是将分母中的`signed_power`替换为`ts_scale(abs(...))`，旨在提高分母的平滑性和稳定性，减少极端值的影响，从而提升整体因子的鲁棒性。这种结构使得因子更具可解释性，并可能降低参数敏感性。
    *   **量价关系的多维度深化与稳健性提升：** 不仅考虑了成交量与收盘价变化的相关性，还在第二个加项中引入了成交量排名与线性衰减收盘价的相关性，进一步挖掘了量能对短期趋势支持力的变化，并使用其`ts_rank`变化量作为调节。通过`ts_scale`的应用，使信号更加平滑和稳定。
    *   **平衡反转与趋势延续的融合：** 因子第一部分（VWAP衰减）主要指向反转，而第二部分（波动率和量价关系）则通过调节机制，在捕捉异常的同时，也能量化资金动向对趋势强度的影响，使得因子能更好地适应不同市场阶段。

    **应用场景：**
    *   **捕捉增强型反转机会：** 因子值较高时，可能表示市场动量反转信号明确（VWAP趋势衰竭），同时高点波动率显著，流通市值与价格动量之间存在强联系，且量价协同效应正在减弱（预示现有趋势缺乏支撑），这可能预示股票处于超卖或超买状态，有望发生更显著的短期反转。
    *   **高阶量价关系异动监测：** 该因子深入挖掘了价格、波动性、流动性、成交量和衰减价格趋势的复杂动态，特别是引入了最高价波动与收盘价波动率的比值，以及成交量与衰减价格趋势相关性的变化，能够识别传统指标难以捕捉的、更微妙的量价异动。
    *   **结合市场环境判断：** 在市场处于震荡、情绪化或风格切换阶段，该因子可能表现更佳，因为它侧重于捕捉动能衰竭、资金流动、市值偏好以及量价背离的细微变化，从而为投资者提供更早期的预警或交易信号，且因子表达式结构优化后，预期在面对异常值时表现更稳定。
    """

    # Part 1: VWAP动量衰减与排名
    decay_linear_vwap = ts_decay_linear(data['vwap'], 5)
    part1_term = multiply(-1, rank(decay_linear_vwap))

    # Part 2: 波动率比值与流通市值-价格动量相关性的乘积

    # 2.1 波动率比值部分
    high_std_dev_20d = ts_std_dev(data['high'], 20)
    close_std_dev_20d = ts_std_dev(data['close'], 20)
    min_close_std_dev_5d = ts_min(close_std_dev_20d, 5)
    volatility_ratio = divide(high_std_dev_20d, add(min_close_std_dev_5d, 1e-6))
    ts_rank_volatility_ratio = ts_rank(volatility_ratio, 10)

    # 2.2 流通市值-价格动量相关性调节器 (使用ts_scale替代signed_power进行平滑稳定)
    rank_free_mv = rank(data['free_mv'])
    delta_close_5d = ts_delta(data['close'], 5)
    corr_free_mv_delta_close = ts_corr(rank_free_mv, delta_close_5d, 10)
    # 将signed_power替换为ts_scale
    regulator_denominator_1 = add(1, ts_scale(abs(corr_free_mv_delta_close), 5))
    
    term_a = divide(ts_rank_volatility_ratio, regulator_denominator_1)

    # Part 3: 量价协同变化增强项

    # 3.1 成交量排名与线性衰减收盘价的相关性
    rank_vol = rank(data['vol'])
    decay_linear_close_5d = ts_decay_linear(data['close'], 5)
    corr_rank_vol_decay_close = ts_corr(rank_vol, decay_linear_close_5d, 10)
    ts_rank_corr_rank_vol_decay_close = ts_rank(corr_rank_vol_decay_close, 5)

    # 3.2 量价协同强度变化的调节器 (使用ts_scale替代signed_power进行平滑稳定)
    corr_rank_vol_delta_close = ts_corr(rank_vol, delta_close_5d, 10)
    ts_rank_corr_rank_vol_delta_close = ts_rank(corr_rank_vol_delta_close, 5)
    delta_ts_rank_corr = ts_delta(ts_rank_corr_rank_vol_delta_close, 5)
    # 将signed_power替换为ts_scale
    regulator_denominator_2 = add(1, ts_scale(abs(delta_ts_rank_corr), 5))

    term_b = divide(ts_rank_corr_rank_vol_decay_close, regulator_denominator_2)

    # 最终因子计算：Part1 乘以 (Term A + Term B)
    factor = multiply(part1_term, add(term_a, term_b))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
