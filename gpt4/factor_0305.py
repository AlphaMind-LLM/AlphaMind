import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, ts_min, multiply, divide, abs, add, reverse, sign, subtract, adv, sigmoid

def factor_0305(data, **kwargs):
    """
    数学表达式: multiply(sign(ts_corr(ts_decay_linear(ts_delta(close, 10), 15), ts_rank(adv(vol, 5), 10), 10)), divide(rank(subtract(high, low)), add(abs(ts_corr(low, returns, 15)), sigmoid(ts_corr(vwap, total_mv, 20)))))
    中文描述: 本创新因子旨在捕捉价格动量与成交量趋势之间的背离或协同效应，并结合价格波动性与市场深度/情绪的相互影响，以识别潜在的市场反转或趋势延续信号。该因子由两部分乘积构成：

    **第一部分：衰减的价格动量与成交量趋势相关性的符号**
    *   `ts_delta(close, 10)`：计算过去10天收盘价的变化，反映中期价格动量。
    *   `ts_decay_linear(ts_delta(close, 10), 15)`：对上述中期价格动量进行15天的线性衰减加权，强调近期价格变化的重要性，同时弱化远期变化的影响，反映价格动量的持续性或衰竭。
    *   `adv(vol, 5)`：计算过去5天的平均成交额，作为短期流动性的代理指标。
    *   `ts_rank(adv(vol, 5), 10)`：计算过去10天短期平均成交额的排名，反映短期成交量的活跃程度和情绪。
    *   `ts_corr(ts_decay_linear(...), ts_rank(...), 10)`：计算衰减价格动量与短期成交量排名在过去10天内的相关性。当价格动量与成交量活跃度保持一致时，可能预示着趋势的健康发展；反之，若出现背离，可能预示动能的衰减或反转。
    *   `sign(...)`：取上述相关性的符号。正值表示价格动量与成交量趋势同向，负值表示反向。

    **第二部分：价格波动幅度与市场情绪/流动性耦合**
    *   `subtract(high, low)`：计算日内高低价差，反映当日价格波动幅度。
    *   `rank(...)`：对日内高低价差进行排名，将其标准化到0到1之间，方便不同股票之间的比较。
    *   `ts_corr(low, returns, 15)`：计算过去15天内最低价与每收益率之间的相关性。这旨在捕捉在价格触及低点时，其与收益率之间的关系，可能反映市场在低位的信心或担忧。
    *   `abs(...)`：取上述相关性的绝对值，确保其为正值。
    *   `ts_corr(vwap, total_mv, 20)`：计算过去20天内成交量加权平均价（VWAP）与总市值之间的相关性。VWAP反映了实际交易成本，而总市值反映了公司规模和市场注意力。此相关性可以衡量交易成本与公司规模之间的协同效应，可能间接反映市场对大市值股票的交易偏好或估值水平。
    *   `sigmoid(...)`：对上述VWAP与总市值相关性应用Sigmoid函数，将其值压缩到0到1之间，强调其变化的非线性特征，同时确保分母为正。
    *   `add(abs(ts_corr(low, returns, 15)), sigmoid(ts_corr(vwap, total_mv, 20)))`：将最低价与收益率相关性的绝对值与经过Sigmoid处理的“VWAP-总市值”相关性相加，作为分母。这部分旨在结合价格的敏感性与市场整体规模效应，形成一个衡量市场稳定性和情绪的综合指标。
    *   `divide(rank(subtract(high, low)), add(...))`：将日内高低价差排名除以波动性和市场情绪/规模效应的综合指标。当日内波动大且分母（波动或规模效应）相对较小（即波动剧烈，且低价与收益率的协同关系健康或VWAP与总市值呈现特定关系）时，此项值会较大。这可能预示着极端情绪或潜在反转。

    **组合效应：**
    本因子将“价格动量与成交量趋势”的符号（反映协同或背离）与“日内价格波动幅度以及市场敏感性、规模效应”的信号相结合。当第一部分揭示出特定的动量与成交量关系（例如动量背离，或强劲动量与成交量同步），同时第二部分的值也较高（表明日内波动强烈且市场基础指标配合），则因子值会较高。这可能预示着一个转折点，或者一个趋势的加速形成，尤其适用于捕捉需要量价配合的趋势信号。

    **应用场景：**
    1.  **趋势反转与确认：** 通过价格动量与成交量的背离关系，结合日内波动和市场敏感性，识别可能出现趋势反转的股票。
    2.  **市场情绪分析：** 结合成交额排名、VWAP与总市值相关性，反映市场在特定情况下的交易情绪和对不同市值股票的偏好。
    3.  **波动率与流动性策略：** 利用日内高低价差和低价与收益率、VWAP与总市值等相关性，构建针对波动率和市场流动性变化的交易策略。

    **参数介绍：**
    *   `ts_delta(close, 10)`：收盘价变化量的窗口期为10天。
    *   `ts_decay_linear(..., 15)`：线性衰减加权的周期为15天。
    *   `adv(vol, 5)`：平均成交额计算的窗口期为5天。
    *   `ts_rank(..., 10)`：成交额排名计算的窗口期为10天。
    *   `ts_corr(..., 10)`：第一部分相关性计算的窗口期为10天。
    *   `ts_corr(low, returns, 15)`：最低价与收益率相关性计算的窗口期为15天。
    *   `ts_corr(vwap, total_mv, 20)`：VWAP与总市值相关性计算的窗口期为20天。
    """

    # 第一部分：衰减的价格动量与成交量趋势相关性的符号
    price_delta = ts_delta(data['close'], 10)
    decayed_price_momentum = ts_decay_linear(price_delta, 15)
    adv_5 = adv(data['vol'], 5)
    volume_rank = ts_rank(adv_5, 10)
    corr_momentum_volume = ts_corr(decayed_price_momentum, volume_rank, 10)
    part1 = sign(corr_momentum_volume)

    # 第二部分：价格波动幅度与市场情绪/流动性耦合
    daily_range = subtract(data['high'], data['low'])
    ranked_daily_range = rank(daily_range)

    corr_low_returns = ts_corr(data['low'], data['returns'], 15)
    abs_corr_low_returns = abs(corr_low_returns)

    corr_vwap_total_mv = ts_corr(data['vwap'], data['total_mv'], 20)
    sigmoid_corr_vwap_total_mv = sigmoid(corr_vwap_total_mv)

    denominator = add(abs_corr_low_returns, sigmoid_corr_vwap_total_mv)
    denominator = denominator.replace(0, np.nan) # 避免除以零

    part2 = divide(ranked_daily_range, denominator)

    # 最终因子计算：两个部分的乘积
    factor = multiply(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data