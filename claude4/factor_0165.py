import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import sign, ts_delta, multiply, ts_corr, sqrt, subtract, ts_scale, add

def factor_0165(data, **kwargs):
    """
    数学表达式: (-1 * sign(ts_delta(vol, 1)) * ts_corr(sign(ts_delta(high, 1)), sign(ts_delta(low, 1)), 5)) + ts_scale(((high*low)^0.5 - vwap), 20)
    中文描述: 该因子结合了短期成交量变化方向、短期高低价变化相关性、以及长期价格波动幅度和成交均价的偏离。第一部分：计算成交量的日变化方向（sign(ts_delta(vol, 1))），并乘以-1进行反转，然后结合过去5天最高价和最低价日变化方向的相关性 (ts_corr(sign(ts_delta(high, 1)), sign(ts_delta(low, 1)), 5))。这一部分旨在捕捉成交量异动与极值价格路径之间短期（5天）的协调性或背离。例如，当成交量下降（因子值趋于负）且高低价变化方向趋于一致（相关性高）时，可能预示动能减弱或盘整。第二部分：计算每日最高价和最低价乘积的平方根，再减去当日的成交量加权平均价(((high * low)^0.5) - vwap)，并进行20天的标准化ts_scale。这一部分反映了价格波动幅度相对于成交均价的偏离程度，经过标准化后，削弱了绝对价格水平的影响，更侧重于波动性偏离的相对强度。最后将两部分相加，形成综合因子。该因子旨在识别那些短期成交量异动伴随价格波动模式变化，且长期波动偏离均值较大的股票。应用场景包括：1. 捕捉短期市场情绪与长期估值偏差共振的机会；2. 作为量价组合策略的筛选条件，识别可能存在反转或加速趋势的标的；3. 结合其他基本面因子，进行更深层次的价值发现。
    """

    # Factor 0011 的第一部分变体：成交量变化方向的信号
    delta_vol = ts_delta(data['vol'], 1)
    sign_delta_vol = sign(delta_vol)
    neg_sign_delta_vol = multiply(-1, sign_delta_vol)

    # 新增部分：高价和低价日变化方向的相关性
    sign_delta_high = sign(ts_delta(data['high'], 1))
    sign_delta_low = sign(ts_delta(data['low'], 1))
    corr_high_low_sign = ts_corr(sign_delta_high, sign_delta_low, 5) # 使用5天短期相关性

    # 结合第一部分和新增部分
    part1 = multiply(neg_sign_delta_vol, corr_high_low_sign)

    # Factor 0040 的变体：价格波动幅度相对于VWAP的偏离，并进行标准化
    high_low_product = multiply(data['high'], data['low'])
    sqrt_high_low_product = sqrt(high_low_product)
    deviation_from_vwap = subtract(sqrt_high_low_product, data['vwap'])
    part2 = ts_scale(deviation_from_vwap, 20) # 使用20天的标准化窗口

    # 最终因子：两部分的加和
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
