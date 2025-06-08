import inspect
import numpy as np
from operators import ts_scale, divide, subtract, ts_std_dev, rank, ts_corr, ts_delta, add, adv, ts_rank, ts_decay_linear, multiply

def factor_0290(data, **kwargs):
    """
    数学表达式: (ts_scale(divide(subtract(close, vwap), ts_std_dev(high - low, 10))) + rank(ts_corr(ts_delta(add(open, low), 1), adv(vol, 15), 10.0))) - ts_rank(ts_decay_linear(ts_std_dev(multiply(returns, total_mv), 15), 5), 20)
    中文描述: 本创新因子“Volatility_Trend_Reversal_Opportunity”旨在捕捉市场中更为细致的价格波动、特定量价趋势协同以及风险抑制的多维度信号，以识别市场可能存在的反转或持续动量机会。该因子由三部分构成，通过加减运算整合这些信号：

    第一部分：价格偏离标准化与日内波动调整
    1. `subtract(close, vwap)`：计算当日收盘价与成交量加权平均价（VWAP）的差值，反映了收盘价相对于当日平均交易成本的偏离。这可以捕捉日内价格走势的强弱，正值表示收盘价高于平均，可能显示买方力量占据主导；负值反之。
    2. `ts_std_dev(high - low, 10)`：计算过去10天内日内波动幅度（最高价-最低价）的标准差。这衡量了股票在历史上的日内价格波动活跃度。
    3. `divide(subtract(close, vwap), ts_std_dev(high - low, 10))`：将收盘价与VWAP的偏离除以标准化后的日内波动性。这使得偏离度在不同波动水平的股票之间更具可比性，突出那些相对于自身“正常”日内波动区间，收盘价偏离VWAP较大的股票。
    4. `ts_scale(...)`：对上述标准化后的价格偏离指标进行时间序列缩放，将其值归一化到一定区间，便于与其他部分组合。这一部分旨在识别收盘价相对于当日平均交易价格的异常偏离，并考虑到其自身的日内波动特征进行调整，从而捕捉潜在的即时买卖信号或日内趋势强度。

    第二部分：趋势动量与成交量协同
    1. `add(open, low)`：计算当日开盘价和最低价之和。这可以衡量开盘后股价的承受能力，开盘后价格距离当日最低点的距离，若差值越大，表明开盘后买方力量越强，提供了日内反转信号或支撑强度。
    2. `ts_delta(add(open, low), 1)`：计算日内初级价格区间（开盘+最低价）的一日差分，反映了短期内的价格动量。
    3. `adv(vol, 15)`：计算过去15天的平均成交量，衡量市场活跃程度，作为量价关系的基础。
    4. `ts_corr(ts_delta(add(open, low), 1), adv(vol, 15), 10.0)`：计算过去10天内，日内初级价格区间动量与平均成交量之间的时序相关性。高相关性可能表明价格的波动或趋势得到了成交量的确认与支撑。
    5. `rank(...)`：对上述相关性进行横截面排名，识别那些量价关系协同性强的股票。这一部分旨在评估价格变化是否得到成交量的有效确认，识别短期内量价配合的趋势信号。

    第三部分：风险波动与市场情绪抑制
    1. `multiply(returns, total_mv)`：将股票收益率与总市值相乘，生成一个市值加权的收益率指标。这不仅考虑了收益率，也反映了市值的影响，可以捕捉市场对大型股票的整体情绪和这些股票的风险暴露。
    2. `ts_std_dev(multiply(returns, total_mv), 15)`：计算过去15天市值加权收益率的标准差，用以衡量该指标的波动性。高波动性可能意味着较高的不确定性和风险。
    3. `ts_decay_linear(ts_std_dev(multiply(returns, total_mv), 15), 5)`：对上述标准差进行线性衰减加权，使得近期波动数据对因子结果的影响更大，增强因子的时效性。
    4. `ts_rank(ts_decay_linear(...), 20)`：对衰减后的波动性在过去20天内进行时间序列排名，进一步标准化其历史表现。这一部分通过衡量总市值加权收益的波动性，对因子结果进行风险调整，旨在抑制过度波动或市场情绪不稳的股票。

    最终因子值：
    因子值 = (第一部分值 + 第二部分值) - 第三部分值。较高的因子值表明：股票具有以下特点：
    - 收盘价相对于当日VWAP存在显著且风险调整后的偏离，暗示短期价格强势或异常。
    - 日内初级价格区间动量与成交量之间存在积极的协同作用（例如，放量上涨暗示强劲趋势，或缩量上涨暗示强势反转）。
    - 以市值加权收益率衡量的波动性相对较低且趋于稳定，表明其风险相对可控。

    应用场景：
    1. **短期趋势与反转识别**：结合日内价格偏离、量价协同，捕捉短期内可能出现趋势延续或反转的交易机会。
    2. **风险调整选股**：通过引入市值加权收益率波动性进行风险调整，筛选出在短期价格变动中风险相对可控的股票。
    3. **多维信号融合**：融合了日内价格行为、短期量价关系和风险指标，可作为构建复杂量化策略的基石，与其他因子互补，提升选股效果。
    """

    # 第一部分：价格偏离标准化与日内波动调整
    # 1. 计算 subtract(close, vwap)
    close_minus_vwap = subtract(data['close'], data['vwap'])

    # 2. 计算 (high - low)
    high_minus_low = subtract(data['high'], data['low'])

    # 3. 计算 ts_std_dev(high - low, 10)
    std_dev_high_low = ts_std_dev(high_minus_low, d=10)

    # 4. 计算 divide(subtract(close, vwap), ts_std_dev(high - low, 10))
    normalized_price_deviation = divide(close_minus_vwap, std_dev_high_low)

    # 5. 计算 ts_scale(...)
    part1 = ts_scale(normalized_price_deviation)

    # 第二部分：趋势动量与成交量协同
    # 1. 计算 add(open, low)
    open_plus_low = add(data['open'], data['low'])

    # 2. 计算 ts_delta(add(open, low), 1)
    delta_open_low = ts_delta(open_plus_low, d=1)

    # 3. 计算 adv(vol, 15)
    adv_vol_15 = adv(data['vol'], d=15)

    # 4. 计算 ts_corr(ts_delta(add(open, low), 1), adv(vol, 15), 10.0)
    ts_corr_result = ts_corr(delta_open_low, adv_vol_15, d=10)

    # 5. 计算 rank(...)
    part2 = rank(ts_corr_result)

    # 第三部分：风险波动与市场情绪抑制
    # 1. 计算 multiply(returns, total_mv)
    returns_total_mv = multiply(data['returns'], data['total_mv'])

    # 2. 计算 ts_std_dev(multiply(returns, total_mv), 15)
    std_dev_returns_total_mv = ts_std_dev(returns_total_mv, d=15)

    # 3. 计算 ts_decay_linear(ts_std_dev(...), 5)
    decay_linear_std_dev = ts_decay_linear(std_dev_returns_total_mv, d=5)

    # 4. 计算 ts_rank(...)
    part3 = ts_rank(decay_linear_std_dev, d=20)

    # 最终因子值：(Part1 + Part2) - Part3
    factor = subtract(add(part1, part2), part3)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()