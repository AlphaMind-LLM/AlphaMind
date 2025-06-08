import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, multiply, divide, add, reverse, signed_power

def factor_0281(data, **kwargs):
    """
    数学表达式: multiply(ts_decay_linear(ts_delta(ts_corr(rank(close), ts_std_dev(returns, 10), 5), 3), 3), divide(ts_corr(ts_rank(vwap, 5), ts_delta(volume, 5), 10), add(signed_power(ts_corr(rank(low), ts_std_dev(high, 10), 10), 0.5), reverse(ts_std_dev(amount, 10)))))
    中文描述: 本创新因子旨在通过结合收盘价的排名、收益率的波动性变化趋势，与成交量加权平均价和成交量动量的联动，以及最低价与最高价波动性的非线性关系，来捕捉市场情绪的动态变化、价格趋势的稳定性和潜在的交易机会。其核心思想是，当收盘价与收益率波动性的相关性发生短期变化时，结合VWAP作为短期价格趋势代表与成交量的变化，以及最低价和高点波动性的非线性关系，以识别市场动能的转变。

    **因子构成：**
    该因子由两部分乘积构成：

    **第一部分：收盘价情绪与收益率波动性相关性的动态衰减变化**
    *   `ts_corr(rank(close), ts_std_dev(returns, 10), 5)`：计算过去5天收盘价排名与过去10天收益率标准差（衡量市场波动性）的相关性。该项旨在衡量收盘情绪与整体市场波动性之间的同步性。高相关性可能表示收盘情绪与市场波动性高度一致，低相关性或负相关性可能预示着收盘与市场波动性的背离。
    *   `ts_delta(..., 3)`：计算上述相关性在3天内的变化。这能够捕捉收盘情绪与波动性协同关系的短期变化率。
    *   `ts_decay_linear(..., 3)`：对上述变化率进行3天的线性衰减加权，强调近期数据的重要性。这一部分旨在捕捉收盘价与收益率波动性之间关系的变化趋势，特别是当这种趋势出现衰减或反转时，可能预示市场对收盘信息的消化模式发生改变。

    **第二部分：VWAP与成交量动能相关的趋势，并结合最低价与高点波动相关的非线性信号**
    *   `ts_corr(ts_rank(vwap, 5), ts_delta(volume, 5), 10)`：计算过去10天基于5日VWAP排名与过去5天成交量变化量（反映短期交易活跃度）之间的相关性。正相关可能表示交易成本增加与成交量同步活跃，趋势强劲；负相关可能意味着交易成本增加但成交量萎缩或成交量活跃但VWAP冲高乏力，动能不足。
    *   `signed_power(ts_corr(rank(low), ts_std_dev(high, 10), 10), 0.5)`：计算过去10天最低价排名与过去10天最高价标准差（反映高点波动性）之间相关性的符号幂（0.5次方）。引入`signed_power`函数（而非`abs`）是为了在保持相关性方向性的同时，对相关性的敏感度进行非线性调整，降低极端相关性的影响，同时允许负相关性保持其负号。这部分衡量了最低价与近期高点波动性的联动。较高的正值可能意味着低点形成伴随高点剧烈波动但两者方向一致，市场存在特定风险或机会；较低的负值可能意味着低点形成伴随高点剧烈波动但两者方向相反。
    *   `reverse(ts_std_dev(amount, 10))`：计算过去10天成交额标准差的负值。成交额标准差衡量交易活跃度，取负值是为了将其转化为一个与流动性稳定性正相关的指标。即成交额波动性越小，该值越大，表示市场稳定性越高。
    *   `divide(ts_corr(...), add(signed_power(...), reverse(...)))`：将VWAP与成交量动能相关性除以最低价与高点波动相关性（非线性处理）和负向成交额波动率之和。这部分旨在放大：当VWAP与成交量趋势明确，同时最低价与高点波动关系经过非线性处理后显示特定信号，以及短期成交额波动率较低（稳定性较高）时，因子值进一步增大。通过使用`signed_power`而非`abs`，我们期望能捕捉到更细微的市场动态，例如当低点和高点波动存在反向的、但幅度不大的相关性时，因子值会有更敏感的变化。

    **组合效应：**
    本因子将“收盘情绪与收益率波动性关系的短期变化趋势”与“VWAP量价趋势的稳定性与非线性波动关系”相结合。当第一部分的值较大（预示收盘与收益率波动性关系呈现特定变化趋势），同时第二部分的值也较大（预示VWAP与成交量动能明确，并伴随最低价与高点非线性信号以及低成交额波动），本因子值会较高。这可能预示着股票具有较强的趋势延续性或从震荡中走出，或者其内部量价结构稳定，有利于捕捉潜在的趋势。

    **应用场景：**
    1.  **趋势跟踪与反转识别：** 适用于捕捉那些在市场情绪变化和成交量配合下形成明确价格动量，并伴随价格稳定性特征的股票。
    2.  **市场微观结构分析：** 能够反映收盘情绪、盘中交易成本、高低点波动以及成交量之间的复杂关系，为分析市场微观结构提供依据。
    3.  **多因子模型拓展：** 作为现有动量和量价因子的创新补充，为策略提供更丰富的维度，尤其是在波动性和情绪层面。

    **参数介绍：**
    *   `ts_corr(..., 5)`：第一部分相关性计算的窗口期为5天。
    *   `ts_std_dev(returns, 10)`：收益率标准差计算的窗口期为10天。
    *   `ts_delta(..., 3)`：相关性变化率的窗口期为3天。
    *   `ts_decay_linear(..., 3)`：线性衰减加权的周期为3天。
    *   `ts_rank(vwap, 5)`：VWAP排名计算的窗口期为5天。
    *   `ts_delta(volume, 5)`：成交量变化量的窗口期为5天。
    *   `ts_corr(..., 10)`：第二部分相关性计算的窗口期为10天。
    *   `ts_std_dev(high, 10)`：最高价标准差的窗口期为10天。
    *   `ts_std_dev(amount, 10)`：成交额标准差的窗口期为10天。
    *   `signed_power(..., 0.5)`：非线性转换的幂次为0.5。
    """

    # 第一部分：收盘价情绪与收益率波动性相关性的动态衰减变化
    part1_corr = ts_corr(rank(data['close']), ts_std_dev(data['returns'], 10), 5)
    part1_delta = ts_delta(part1_corr, 3)
    part1 = ts_decay_linear(part1_delta, 3)

    # 第二部分：VWAP与成交量动能相关的趋势，并结合最低价与高点波动相关的非线性信号
    part2_numerator = ts_corr(ts_rank(data['vwap'], 5), ts_delta(data['vol'], 5), 10)
    part2_denominator_term1 = signed_power(ts_corr(rank(data['low']), ts_std_dev(data['high'], 10), 10), 0.5)
    part2_denominator_term2 = reverse(ts_std_dev(data['amount'], 10))
    part2_denominator = add(part2_denominator_term1, part2_denominator_term2)

    # 避免除以零
    # 为避免浮点数精度问题导致除以接近0的数值，设置一个小的阈值epsilon
    epsilon = 1e-9
    part2_denominator = part2_denominator.mask(part2_denominator.abs() < epsilon, np.nan) 

    part2 = divide(part2_numerator, part2_denominator)

    # 最终因子计算：两个部分的乘积
    factor = multiply(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
