import inspect
import os
import sys
import numpy as np

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import *

def factor_0372(data, **kwargs):
    """
    数学表达式: subtract(ts_corr(rank(ts_decay_linear(divide(subtract(close, open), add(high, low)), 10)), ts_delta(adv(vol, 20), 5), 15), multiply(ts_rank(ts_std_dev(returns, 30), 10), ts_min(ts_arg_max(vol, 60), 20)))
    中文描述: 本因子名为“协同动量波动因子”，旨在捕捉市场中价格动量、成交量活跃度与波动性之间的复杂协同关系。它结合了短期价格行为的衰减趋势、长期交易量平均差值、中长期收益率波动性以及成交量峰值位置，以识别市场状态的转换。

    计算逻辑：
    该因子由两个主要部分构成，并通过减法操作进行组合：

    1.  “价格-量协同趋势”部分：
        *   首先，计算每日收盘价与开盘价之差相对于当日最高价与最低价之和的比值，这可以视为一种反映日内价格动能和相对位置的指标。
        *   对这个比值进行10个周期的线性衰减，以平滑短期噪声并强调近期趋势。
        *   对衰减后的结果进行截面排名。
        *   同时，计算过去20日平均成交量（adv20）在5个周期前的差值，这反映了成交活跃度的变化。
        *   最后，计算衰减后的价格动能排名与20日平均成交量差值之间的15日时间序列相关性。这一部分旨在衡量价格的短期相对动能与成交量中期趋势变化之间的协同作用。

    2.  “波动-峰值抑制”部分：
        *   计算过去30日收益率的标准差，以反映股票的中长期波动性，并对该标准差进行10日时间序列排名。
        *   计算过去60日成交量最大值出现的相对索引位置（ts_arg_max），然后取该索引在过去20日内的最小值。这旨在识别近期成交量是否处于其长期较高水平之后，并反映潜在的成交量放量后的冷却或趋势逆转信号。
        *   将上述两个结果相乘。这一部分旨在通过结合波动性排名和成交量峰值抑制来筛选出那些高波动但成交量可能已趋于平稳的股票。

    最终因子值：
    因子最终值是“价格-量协同趋势”部分减去“波动-峰值抑制”部分。较高的因子值可能表明，股票在近期表现出积极的价格相对动能，并与成交量的稳定增长形成协同，同时可能伴随着波动性下降或成交量峰值过去，预示着潜在的上涨机会。较低的因子值则可能指向相反的市场信号。

    应用场景：
    *   趋势捕捉：当因子值持续上升时，可能表明价格动量与成交量形成正向协同，且市场波动性得到抑制，预示着趋势的稳定或强化。
    *   反转信号：极端高值或低值可能预示着短期超买超卖，特别是当“波动-峰值抑制”部分贡献较大时，可能暗示市场情绪或流动性发生反转。
    *   风险管理：结合因子值的变化趋势，可以辅助识别市场不确定性或潜在的调整风险。

    主要参数：
    *   `ts_decay_linear` 的周期：10 （用于价格动量衰减）
    *   `adv` 的周期：20（用于计算平均成交量）
    *   `ts_delta` 的周期：5（用于成交量变化）
    *   `ts_corr` 的周期：15（用于价格-量协同相关性）
    *   `ts_std_dev` 的周期：30（用于收益率波动性）
    *   `ts_rank` 的周期：10（用于波动性排名）
    *   `ts_arg_max` 的周期：60（用于成交量峰值位置）
    *   `ts_min` 的周期：20（用于成交量峰值位置的最小值）
    """

    # 1. 价格-量协同趋势部分
    # 计算 (close - open) / (high + low)
    price_momentum_ratio = divide(subtract(data['close'], data['open']), add(data['high'], data['low']))

    # 对价格动量比率进行10个周期的线性衰减
    decayed_price_momentum = ts_decay_linear(price_momentum_ratio, d=10)

    # 对衰减后的价格动量进行截面排名
    ranked_decayed_price_momentum = rank(decayed_price_momentum, rate=2)

    # 计算过去20日平均成交量
    adv20 = adv(data['vol'], d=20)

    # 计算adv20的5日差值
    delta_adv20 = ts_delta(adv20, d=5)

    # 计算衰减后的价格动量排名与delta_adv20的15日相关性
    price_vol_synergy = ts_corr(ranked_decayed_price_momentum, delta_adv20, d=15)

    # 2. 波动-峰值抑制部分
    # 计算过去30日收益率的标准差
    std_dev_returns_30 = ts_std_dev(data['returns'], d=30)

    # 对标准差进行10日时间序列排名
    ts_ranked_std_dev_returns = ts_rank(std_dev_returns_30, d=10)

    # 计算过去60日成交量最大值出现的相对索引位置
    arg_max_vol_60 = ts_arg_max(data['vol'], d=60)

    # 取该索引在过去20日内的最小值
    min_arg_max_vol = ts_min(arg_max_vol_60, d=20)

    # 将波动性排名与最小值相乘
    volatility_peak_suppression = multiply(ts_ranked_std_dev_returns, min_arg_max_vol)

    # 最终因子计算：价格-量协同趋势 减去 波动-峰值抑制
    factor = subtract(price_vol_synergy, volatility_peak_suppression)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
