import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, ts_min, multiply, divide, abs, add, reverse

def factor_0251(data, **kwargs):
    """
    数学表达式: multiply(ts_decay_linear(ts_delta(ts_corr(rank(open), ts_std_dev(close, 20), 10), 5), 5), divide(ts_corr(ts_rank(volume, 5), ts_delta(high, 5), 10), add(abs(ts_corr(rank(low), ts_delta(vwap, 5), 10)), reverse(ts_std_dev(returns, 10)))))
    中文描述: 本创新因子旨在通过结合开盘价、收盘价的波动性、成交量趋势、以及价格波动特性，寻找市场情绪潜在的短期反转机会和趋势的稳定性。其核心思想是，当开盘价与收盘价波动性相关性发生变化时，结合成交量与高点的关系以及低点与交易成本波动性，以识别市场动能的转变。

    **因子构成：**
    该因子由两部分乘积构成：

    **第一部分：开盘价与收盘价波动性相关性的线性衰减变化**
    *   `ts_corr(rank(open), ts_std_dev(close, 20), 10)`：计算过去10天开盘价排名与过去20天收盘价标准差（衡量收盘价波动性）的相关性。该项旨在衡量开盘市场情绪与后续收盘价波动性之间的同步性。高相关性可能表示市场对开盘的预期与盘中实际波动相对一致，低相关性或负相关性可能预示着开盘与盘中波动之间的背离。
    *   `ts_delta(..., 5)`：计算上述相关性在5天内的变化。这能够捕捉开盘情绪与收盘波动性协同关系的短期变化率。
    *   `ts_decay_linear(..., 5)`：对上述变化率进行5天的线性衰减加权，强调近期数据的重要性。这一部分旨在捕捉开盘价与收盘价波动性之间关系的变化趋势，特别是当这种趋势出现衰减或反转时，可能预示市场对开盘信息的消化模式发生改变。

    **第二部分：成交量与高点波动相关的趋势，并结合低点与交易成本波动的信号**
    *   `ts_corr(ts_rank(volume, 5), ts_delta(high, 5), 10)`：计算过去10天基于5日成交量排名与过去5天最高价变化量（反映短期上涨阻力或冲高动能）之间的相关性。正相关可能表示成交量活跃时伴随高点不断创新高，趋势强劲；负相关可能意味着成交量活跃但冲高乏力或高点下移，动能不足。
    *   `abs(ts_corr(rank(low), ts_delta(vwap, 5), 10))`：计算过去10天最低价排名与过去5天成交加权平均价(VWAP)变化量（反映交易成本的短期波动）之间相关性的绝对值。这部分衡量了股价在触及低点时与交易成本波动的联动。较高的绝对值可能意味着低点形成伴随交易成本的剧烈波动，市场存在不确定性或剧烈博弈；较低的绝对值意味着低点形成时交易成本波动相对平稳，可能暗示有较强的底部支撑。
    *   `reverse(ts_std_dev(returns, 10))`：计算过去10天收益率标准差的负值。收益率标准差衡量价格波动性，取负值是为了将其转化为一个与稳定性正相关的指标。即波动性越小，该值越大，表示股价越稳定。
    *   `divide(ts_corr(...), add(abs(...), reverse(...)))`：将成交量与高点相关性除以低点与交易成本波动相关性（绝对值）和负向收益率波动率之和。这部分旨在放大：当成交量与高点趋势明确，同时低点与交易成本波动关系不显著（可能意味着有强支撑），以及短期收益率波动率较低（稳定性较高）时，因子值进一步增大。

    **组合效应：**
    本因子将“开盘-收盘波动性关系的短期变化趋势”与“量价趋势的稳定性”相结合。当第一部分的值较大（预示开盘与收盘波动性关系呈现特定变化趋势），同时第二部分的值也较大（预示成交量与高点动能明确，并伴随底部支撑稳定和低波动），本因子值会较高。这可能预示着股票具有较强的趋势延续性或从震荡中走出，或者其内部量价结构稳定，有利于捕捉潜在的趋势。

    **应用场景：**
    1.  **趋势跟踪与反转识别：** 适用于捕捉那些在市场情绪变化和成交量配合下形成明确价格动量，并伴随价格稳定性特征的股票。
    2.  **市场微观结构分析：** 能够反映开盘情绪、盘中交易成本、高低点波动以及成交量之间的复杂关系，为分析市场微观结构提供依据。
    3.  **多因子模型拓展：** 作为现有动量和量价因子的创新补充，为策略提供更丰富的维度，尤其是在波动性和情绪层面。

    **参数介绍：**
    *   `ts_corr(..., 10)`：相关性计算的窗口期为10天。
    *   `ts_std_dev(close, 20)`：收盘价标准差计算的窗口期为20天。
    *   `ts_delta(..., 5)`：相关性变化率的窗口期为5天。
    *   `ts_decay_linear(..., 5)`：线性衰减加权的周期为5天。
    *   `ts_rank(volume, 5)`：成交量排名计算的窗口期为5天。
    *   `ts_delta(high, 5)`：最高价变化量的窗口期为5天。
    *   `ts_delta(vwap, 5)`：VWAP变化量的窗口期为5天。
    *   `ts_std_dev(returns, 10)`：收益率标准差的窗口期为10天。
    """

    # 第一部分：开盘价与收盘价波动性相关性的线性衰减变化
    part1_corr = ts_corr(rank(data['open']), ts_std_dev(data['close'], 20), 10)
    part1_delta = ts_delta(part1_corr, 5)
    part1 = ts_decay_linear(part1_delta, 5)

    # 第二部分：成交量与高点波动相关的趋势，并结合低点与交易成本波动的信号
    part2_numerator = ts_corr(ts_rank(data['vol'], 5), ts_delta(data['high'], 5), 10)
    part2_denominator_term1 = abs(ts_corr(rank(data['low']), ts_delta(data['vwap'], 5), 10))
    part2_denominator_term2 = reverse(ts_std_dev(data['returns'], 10))
    part2_denominator = add(part2_denominator_term1, part2_denominator_term2)

    # 避免除以零
    part2_denominator = part2_denominator.replace(0, np.nan) # replace 0 with NaN to handle division by zero

    part2 = divide(part2_numerator, part2_denominator)

    # 最终因子计算：两个部分的乘积
    factor = multiply(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()