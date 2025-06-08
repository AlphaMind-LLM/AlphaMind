import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, ts_max, multiply, divide, add, subtract, sign

def factor_0406(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(high, ts_std_dev(volume, 10), 5)) * (1.0 - rank(ts_decay_linear(sign(returns), 5)))) / (ts_decay_linear(ts_std_dev(vwap, 20), 10) + 1e-6) * (-1 * rank(ts_delta(ts_corr(rank(amount), ts_max(low, 20), 15), 3)))
    中文描述: VolPriceTrendReversal（成交量价格趋势反转因子）旨在综合捕捉股价波动与成交量之间的关系、短期收益趋势反转信号，并结合成交额与价格底部支撑的动态变化。该因子融合了因子0349、0108和0039的关键思想，创新性地将高价与成交量波动率的相关性、收益方向的线性衰减、VWAP波动率标准化以及成交额与低价最大值的相关性变化相乘。具体而言：
    1. `rank(ts_corr(high, ts_std_dev(volume, 10), 5))`: 对过去5天最高价与过去10天成交量标准差的相关性进行排序。此部分借鉴了因子0349和0039，用于衡量价格上涨动力与成交量波动之间的同步性。高排位表示价格与波动性呈强正相关。
    2. `(1.0 - rank(ts_decay_linear(sign(returns), 5)))`: 这一部分借鉴了因子0108，通过对过去5天收益率方向（正负）进行线性衰减加权后的排名处理，识别短期趋势的衰竭或反转。当趋势衰竭时，该值趋近于1，有助于放大反转信号。
    3. 除以 `(ts_decay_linear(ts_std_dev(vwap, 20), 10) + 1e-6)`: 同样借鉴因子0108，用过去20天VWAP标准差的线性衰减值进行标准化，以对市场波动性进行调整。分母中加1e-6避免除零。
    4. 乘以 `(-1 * rank(ts_delta(ts_corr(rank(amount), ts_max(low, 20), 15), 3)))`: 此为创新点，将因子0349中通过成交额排名和最低价最大值相关性的变化来捕捉市场底部支撑变化的逻辑引入因子。对这个相关性的3天变化量进行负向排序，以便当成交额与价格底部支撑相关性显著下降时（可能预示支撑减弱或反转），因子值变大。

    **核心思想：** 当高价与成交量波动维持较强正相关（或正相关性强）、短期收益趋势出现衰竭或反转迹象，同时（创新点）成交额与低价最大值的关联强度发生显著负向变化（预示支撑动摇或阻力形成）时，该因子值会较高。被VWAP波动率标准化，使其对不同波动环境下的股票具有可比性。

    **应用场景：**
    *   **捕捉短期趋势反转：** 因子值较高时可能预示股价在量价配合良好后出现趋势衰竭或反转，同时市场下方支撑或上方阻力结构发生变化。
    *   **结合量价深度分析：** 因子结合了高价、成交量波动、收益趋势、VWAP波动以及成交额与最低价的多维信息，提供更全面的量价互动视角。
    *   **筛选交易机会：** 可用于识别那些在健康上涨/下跌周期后可能面临调整或反转的股票，寻找潜在的做多或做空机会。高波动性环境下的高因子值可能需要更谨慎的评估。
    *   **与其他策略叠加：** 可作为波段交易或短线交易策略的辅助信号，与动量、估值等因子结合构建复合策略。
    """

    # Part 1: 融合因子0349和0039中关于高价与成交量波动性的相关性
    vol_std_dev_10 = ts_std_dev(data['vol'], 10)
    corr_high_vol_std = ts_corr(data['high'], vol_std_dev_10, 5)
    rank_corr_high_vol_std = rank(corr_high_vol_std)

    # Part 2: 因子0108中的收益趋势衰竭或反转信号
    sign_returns = sign(data['returns'])
    decay_linear_sign_returns = ts_decay_linear(sign_returns, 5)
    rank_decay_linear_sign_returns = rank(decay_linear_sign_returns)
    trend_reversal_signal = subtract(1.0, rank_decay_linear_sign_returns)

    # Part 3: 因子0108中的VWAP波动率标准化
    std_dev_vwap_20 = ts_std_dev(data['vwap'], 20)
    decay_linear_std_dev_vwap = ts_decay_linear(std_dev_vwap_20, 10)
    # 避免除以零
    denominator = add(decay_linear_std_dev_vwap, 1e-6)

    # Part 4: 创新点：引入并加强因子0349中成交额与价格底部支撑的反转逻辑
    rank_amount = rank(data['amount'])
    max_low_20 = ts_max(data['low'], 20)
    corr_rank_amount_max_low = ts_corr(rank_amount, max_low_20, 15)
    delta_corr_rank_amount_max_low = ts_delta(corr_rank_amount_max_low, 3)
    # 对变化量进行负向排序，捕捉支撑或阻力反转
    reversal_support_resistance_signal = multiply(-1, rank(delta_corr_rank_amount_max_low))

    # 组合因子
    # 分子部分： (rank(ts_corr(high, ts_std_dev(volume, 10), 5)) * (1.0 - rank(ts_decay_linear(sign(returns), 5))))
    numerator = multiply(rank_corr_high_vol_std, trend_reversal_signal)

    # 最终因子计算： (Numerator / Denominator) * Reversal_Support_Resistance_Signal
    factor_term1 = divide(numerator, denominator)
    factor = multiply(factor_term1, reversal_support_resistance_signal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
