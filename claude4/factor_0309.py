import inspect
import numpy as np
from operators import add, subtract, multiply, divide, rank, signed_power, ts_delta, ts_corr, ts_sum, ts_std_dev, ts_scale, ts_decay_linear, sign, adv, ts_rank

def factor_0309(data, **kwargs):
    """
    数学表达式: divide(add(add(multiply(rank(ts_std_dev(ts_corr(rank(close), rank(vol), 7), 5)), signed_power(ts_delta(vwap, 3), 2)), multiply(sign(ts_delta(high, 5)), ts_rank(adv(amount, 15), 10))), rank(ts_corr(ts_decay_linear(returns, 20), adv(amount, 10), 8))), add(1, ts_std_dev(returns, 30)))
    中文描述: 创新因子VolPriceMomentumVolatilityFusion旨在深度捕捉市场中量价关系的动态变化、短期价格趋势的强度、成交量的健康活跃性以及风险调整后的收益-成交额协同性。该因子在已有因子的基础上，通过引入新的元素和调整参数，追求更高的信号纯度和稳定性，并最终通过收益率波动率进行风险调整，以筛选出更具投资价值的标的。

    因子构成及创新点：

    该因子由三大部分相加后，再除以波动率：

    1.  量价波动与短期VWAP动量融合（强化部分）：
        *   量价波动性捕捉：沿用`rank(ts_std_dev(ts_corr(rank(close), rank(vol), 7), 5))`，通过收盘价和成交量排名的相关性标准差的排名，有效识别量价关系的异常波动。延长窗口期（7天相关性，5天标准差）有助于平滑短期噪音，聚焦更持续的量价异动信号。
        *   VWAP动量细化与强度放大：使用`signed_power(ts_delta(vwap, 3), 2)`。`ts_delta(vwap, 3)`捕捉过去3天VWAP变化，而`signed_power(x, 2)`在保留方向的同时，以平方形式放大其变化幅度。这使得VWAP趋势越强劲，对因子的贡献越大，有效捕捉短期内由交易成本推动的价格动量，相比纯粹的符号或简单乘法，更能体现强度。

    2.  短期高点趋势与平均成交额排名的结合（新增部分）：
        *   `multiply(sign(ts_delta(high, 5)), ts_rank(adv(amount, 15), 10))`是新引入的组成部分。`sign(ts_delta(high, 5))`捕捉过去5天最高价的变化方向，判断短期市场是处于向上突破还是向下压制状态。`ts_rank(adv(amount, 15), 10)`则衡量过去15天平均成交额的10天时间排名，反映交易活跃度。两者的乘积旨在识别在活跃度高市场中，高点价格趋势的强弱，进一步验证市场共识及资金流入状态。这个部分弥补了仅关注量价异常波动，而忽视了高点趋势和持续成交量确认的维度。

    3.  风险调整后的收益率与成交额协同性（优化部分）：
        *   `rank(ts_corr(ts_decay_linear(returns, 20), adv(amount, 10), 8))`。`ts_decay_linear(returns, 20)`引入20天的线性衰减收益率，给予近期收益更高权重，同时兼顾中长期趋势。`adv(amount, 10)`使用10天平均成交额，使量能指标更具可比性。两者在8天窗口内的相关性排名，旨在识别在活跃交易背景下，收益率的稳定性和协同性。

    4.  更长周期波动率风险规避（参数优化）：
        *   最终分母`add(1, ts_std_dev(returns, 30))`。使用30天收益率标准差进行风险调整，相比之前更长的周期，能够更全面、更稳定地衡量股票的中长期波动风险，从而更有效地规避那些长期表现不稳定、风险较高的股票，进一步提升因子的稳健性。

    应用场景：

    1.  多维度强势股筛选：识别兼具异常量价信号、强劲短期动量、高点趋势确认和健康成交量支撑，以及收益率与成交额良好协同的股票。
    2.  风险收益优化组合构建：通过引入更全面的市场信号和更长期的波动率调整，筛选出在潜力驱动和风险控制之间取得更优平衡的投资标的。
    3.  市场情绪与资金流向分析：因子能辅助判断市场是具备较强的上攻动能、还是处于震荡或下跌趋势，同时结合成交量和VWAP，评估资金的参与程度和交易成本变化。

    参数说明：
    - `close`：收盘价。
    - `vol`：成交量。
    - `vwap`：成交量加权平均价。
    - `high`：最高价。
    - `returns`：日收益率。
    - `amount`：成交额。
    - `rank(x)`：对x进行排序。
    - `ts_std_dev(x, d)`：计算x在过去d天内的标准差。
    - `ts_corr(x, y, d)`：计算x和y在过去d天内的相关性。
    - `signed_power(x, y)`：计算x的y次方，并保留x的符号。
    - `ts_delta(x, d)`：计算x与d天前x的差值。
    - `adv(amount, d)`：计算d天平均成交额。
    - `ts_rank(x, d)`：计算x在过去d天内的排名。
    - `ts_decay_linear(x, d)`：计算x在过去d天内的线性衰减加权和。
    """

    # 第一部分：量价波动与短期VWAP动量融合
    # 1.1 量价波动性捕捉: rank(ts_std_dev(ts_corr(rank(close), rank(vol), 7), 5))
    rank_close = rank(data['close'])
    rank_vol = rank(data['vol'])
    corr_close_vol = ts_corr(rank_close, rank_vol, 7)
    std_dev_corr = ts_std_dev(corr_close_vol, 5)
    ranked_std_dev_corr = rank(std_dev_corr)

    # 1.2 短期VWAP动量细化与强度放大: signed_power(ts_delta(vwap, 3), 2)
    delta_vwap = ts_delta(data['vwap'], 3)
    signed_power_vwap = signed_power(delta_vwap, 2)

    # 1.3 第一部分融合项：multiply(ranked_std_dev_corr, signed_power_vwap)
    part1_fusion = multiply(ranked_std_dev_corr, signed_power_vwap)

    # 第二部分：短期高点趋势与平均成交额排名的结合
    # 2.1 短期高点趋势: sign(ts_delta(high, 5))
    delta_high = ts_delta(data['high'], 5)
    sign_delta_high = sign(delta_high)

    # 2.2 平均成交额排名: ts_rank(adv(amount, 15), 10)
    avg_daily_amount_15 = adv(data['amount'], 15)
    ts_rank_avg_amount_10 = ts_rank(avg_daily_amount_15, 10)

    # 2.3 第二部分融合项：multiply(sign_delta_high, ts_rank_avg_amount_10)
    part2_fusion = multiply(sign_delta_high, ts_rank_avg_amount_10)

    # 第三部分：风险调整后的收益率与成交额协同性
    # 3.1 收益率线性衰减: ts_decay_linear(returns, 20)
    decay_returns_20 = ts_decay_linear(data['returns'], 20)

    # 3.2 平均成交额: adv(amount, 10)
    avg_daily_amount_10 = adv(data['amount'], 10)

    # 3.3 收益率与成交额相关性排名: rank(ts_corr(decay_returns_20, avg_daily_amount_10, 8))
    corr_decay_vol_sum = ts_corr(decay_returns_20, avg_daily_amount_10, 8)
    part3_ranked_corr = rank(corr_decay_vol_sum)

    # 分子部分：三部分求和
    numerator_middle = add(part1_fusion, part2_fusion)
    numerator = add(numerator_middle, part3_ranked_corr)

    # 分母：更长周期波动率风险规避
    std_dev_returns_30 = ts_std_dev(data['returns'], 30)
    denominator = add(1, std_dev_returns_30)

    # 最终因子值
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()