import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, ts_delta, rank, log, signed_power, adv, add, multiply, divide, ts_std_dev, ts_min, ts_max, subtract, ts_delay

def factor_0336(data, **kwargs):
    """
    数学表达式: subtract(ts_decay_linear(rank(ts_corr(ts_std_dev(log(high), 5), ts_delta(vwap, 3), 10)), 10), multiply(ts_delay(rank(vwap), 3), signed_power(ts_rank(returns, 15), 0.5)))
    中文描述: VolatilityTrendDivergenceV2因子旨在通过结合短期高点波动率与成交量加权平均价趋势的协同性，以及滞后的价格重心排名与非线性收益动量，来识别市场趋势的强弱、持续性及其潜在的背离。该因子融合了 factor_0064 对量价关系的敏感性、factor_0196 对衰减排名和多信号融合的理念、factor_0072 对多维价格变化的捕捉、以及 factor_0258 对趋势与背离判定的逻辑，并针对以往因子IC不足的问题，调整了第一部分的乘法逻辑为减法，并调整了第二部分的加法为乘法，以更好地捕捉信号的差异性和组合效应。

    核心构成：

    第一部分（波动率-均价趋势协同）：
    1. `ts_std_dev(log(high), 5)`：计算过去5个交易日最高价对数收益率的标准差。捕捉短期高点波动率，反映价格上涨（或潜在下跌）的剧烈程度。
    2. `ts_delta(vwap, 3)`：计算过去3个交易日成交量加权平均价(vwap)的变化量，反映短期内市场实际交易重心的移动方向和强度。
    3. `ts_corr(..., ..., 10)`：计算过去10个交易日内上述两个指标的相关性。这部分试图捕捉价格波动率与VWAP趋势之间的协同关系。正相关可能意味着趋势得到资金确认，反之可能暗示背离。
    4. `rank(...)`：对相关性进行全局排名，标准化其强度以便于跨资产比较。
    5. `ts_decay_linear(..., 10)`：对排名后的相关性进行10日线性衰减，赋予近期数据更高权重，增强因子对最新市场结构的响应速度。

    第二部分（滞后价格重心与非线性收益动量）：
    1. `rank(vwap)`：对当前成交量加权平均价(vwap)进行全局排名，反映当前价格重心在市场中的相对位置。
    2. `ts_delay(..., 3)`：对vwap排名进行3日滞后。这意味着我们关注的是过去一定时期内价格重心的相对稳定或持续变动，平滑短期噪音。
    3. `ts_rank(returns, 15)`：计算过去15日收益率的时间序列排名，反映股票在不同时间段内的相对表现。
    4. `signed_power(..., 0.5)`：对收益率排名进行符号保持的0.5次方（平方根）操作。这能压缩极端值，使得信号更平滑，同时保持正负方向，对大波动不敏感，更注重持续性。
    5. `multiply(...)`：将滞后的vwap排名与处理后的收益率排名相乘，旨在捕捉当价格重心维持在一定水平且收益动量持续存在时的共振效应。

    最终因子组合：
    将第一部分的“波动率-均价趋势协同”结果减去第二部分的“滞后价格重心与非线性收益动量”结果。这种减法操作旨在识别两部分信号的差异或背离。
    - 当因子值较高时，可能意味着短期波动与交易重心变化高度协同（第一部分高），但滞后价格重心与非线性收益动量表现相对乏力（第二部分低）。这可能预示短期趋势强劲，但缺乏中长期支撑或动能，潜在的反转风险。
    - 当因子值较低时，可能意味着短期波动与交易重心协同性较弱（第一部分低），但滞后价格重心与非线性收益动量表现强劲（第二部分高）。这可能暗示短期噪音较多，但中长期趋势和内在动能强劲，是布局的潜在机会。

    应用场景：
    *   **趋势稳定性与反转识别：** 因子值的变化能够辅助判断当前趋势的稳定性，以及潜在的逆转点。
    *   **量价行为的深层分析：** 结合波动率、成交量、价格重心及收益动量，提供多维度视角，识别市场行为的内在逻辑。
    *   **多因子模型的补充：** 作为一个独特的组合因子，可与其他传统因子（如估值、成长）结合，提升策略的超额收益和风险调整后的表现。
    *   **市场情绪与资金流向监控：** 因子构成反映了市场参与者的行为模式和资金的真实动向。
    """

    # 第一部分（波动率-均价趋势协同）
    # 1. 计算过去5个交易日最高价对数收益率的标准差
    high_log_std_dev = ts_std_dev(log(data['high']), 5)

    # 2. 计算过去3个交易日vwap的变化量
    vwap_delta = ts_delta(data['vwap'], 3)

    # 3. 计算最高价波动率与vwap变化的相关性
    corr_high_vol_vwap_delta = ts_corr(high_log_std_dev, vwap_delta, 10)

    # 4. 对相关性进行全局排名
    rank_corr = rank(corr_high_vol_vwap_delta)

    # 5. 对排名后的相关性进行10日线性衰减
    part1 = ts_decay_linear(rank_corr, 10)

    # 第二部分（滞后价格重心与非线性收益动量）
    # 1. 对当前vwap进行全局排名
    rank_vwap = rank(data['vwap'])

    # 2. 对vwap排名进行3日滞后
    delayed_rank_vwap = ts_delay(rank_vwap, 3)

    # 3. 计算过去15日收益率的时间序列排名
    returns_ts_rank = ts_rank(data['returns'], 15)

    # 4. 对收益率排名进行符号保持的0.5次方操作
    signed_power_returns_rank = signed_power(returns_ts_rank, 0.5)

    # 5. 将滞后的vwap排名与处理后的收益率排名相乘
    part2 = multiply(delayed_rank_vwap, signed_power_returns_rank)

    # 最终因子：第一部分减去第二部分
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()