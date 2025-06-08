import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, adv, add, subtract, ts_rank, ts_decay_linear, ts_std_dev, multiply

def factor_0264(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(ts_delta(add(open, close), 1), adv(vol, 15), 10.0)) + rank(open - low)) - ts_rank(ts_decay_linear(ts_std_dev(multiply(returns, total_mv), 10), 5), 15)
    中文描述: 本创新因子“Momentum_Reversal_Volume_Correlation”旨在捕捉市场中的多维信号，结合了价格动量、成交量支撑以及市场情绪和风险波动。因子计算分为两个主要部分，最终取差值以突出股票的潜在趋势和稳定性。

    第一部分（趋势动量与成交量协同）计算：
    1. `add(open, close)`：计算当日开盘价和收盘价之和，代表日内交易的主要价格区间，结合了价格趋势的始末信息。
    2. `ts_delta(add(open, close), 1)`：计算开盘价和收盘价之和的一阶差分，捕捉其在前后交易日的变动情况，可以初步看作是日内价格动量的延伸。
    3. `adv(vol, 15)`：计算过去15天的平均成交量，衡量市场活跃程度，作为量价关系的基础。
    4. `ts_corr(ts_delta(add(open, close), 1), adv(vol, 15), 10.0)`：计算过去10天内，日内价格动量（开盘价+收盘价之差分）与平均成交量之间的时序相关性。高相关性可能表明价格的波动或趋势得到了成交量的确认与支撑。
    5. `rank(ts_corr(...))`：对上述相关性进行横截面排名，标准化其在不同股票间的相对强度，识别那些量价关系协同性强的股票。
    6. `rank(open - low)`：计算当日开盘价减去最低价的差值，并进行横截面排名。这部分指标可以捕捉开盘后的支撑强度，即开盘后价格距离当日最低点的距离，若差值越大，表明开盘后买方力量越强，提供了日内反转信号或支撑强度。
    7. 第一部分结果是上述两个排名（`rank(ts_corr(...))` 和 `rank(open - low)`）的加和，旨在综合评估股票在价格动量、成交量协同以及日内支撑方面的表现。

    第二部分（风险波动与市场情绪抑制）计算：
    1. `returns * total_mv`：将股票收益率与总市值相乘，生成一个市值加权的收益率指标。这不仅考虑了收益率，也反映了市值的影响，可以捕捉市场对大型股票的整体情绪和这些股票的风险暴露。
    2. `ts_std_dev(returns * total_mv, 10)`：计算过去10天市值加权收益率的标准差，用以衡量该指标的波动性。高波动性可能意味着较高的不确定性和风险。
    3. `ts_decay_linear(ts_std_dev(returns * total_mv, 10), 5)`：对上述标准差进行线性衰减加权，使得近期波动数据对因子结果的影响更大，增强因子的时效性。
    4. `ts_rank(ts_decay_linear(...), 15)`：对衰减后的波动性在过去15天内进行时间序列排名，进一步标准化其历史表现。

    最终因子值为第一部分结果减去第二部分结果。较高的因子值表明：股票在价格动量与成交量协同、日内支撑方面表现强劲，同时市值加权收益率的波动性相对较低且趋于稳定，可能预示着股票具有更强的上涨潜力，且风险相对可控。

    应用场景：
    1. **多维度动量捕捉：** 识别那些不仅有价格动量，且价格动量得到成交量积极支撑的股票。
    2. **风险调整后的价值发现：** 在对市场情绪和风险波动进行一定处理后，筛选出更具投资价值的股票。
    3. **反转与趋势结合：** 因子中的日内开盘-最低价部分可以帮助捕捉日内支撑或反转信号，结合长期量价关系，适用于短线和中长线策略。
    4. **增强因子组合：** 作为互补性因子与其他基本面、估值因子融合，提升量化选股策略的Alpha。
    """

    # 第一部分：趋势动量与成交量协同
    # 1. 计算 (open + close)
    open_plus_close = add(data['open'], data['close'])

    # 2. 计算 ts_delta(add(open, close), 1)
    ts_delta_open_plus_close = ts_delta(open_plus_close, d=1)

    # 3. 计算 adv(vol, 15)
    adv_vol_15 = adv(data['vol'], d=15)

    # 4. 计算 ts_corr(ts_delta(add(open, close), 1), adv(vol, 15), 10.0)
    ts_corr_result = ts_corr(ts_delta_open_plus_close, adv_vol_15, d=10)

    # 5. 计算 rank(ts_corr(...))
    rank_ts_corr = rank(ts_corr_result)

    # 6. 计算 (open - low)
    open_minus_low = subtract(data['open'], data['low'])

    # 7. 计算 rank(open - low)
    rank_open_minus_low = rank(open_minus_low)
    
    # 8. 第一部分结果相加
    part1 = add(rank_ts_corr, rank_open_minus_low)

    # 第二部分：风险波动与市场情绪抑制
    # 1. 计算 (returns * total_mv)
    returns_total_mv = multiply(data['returns'], data['total_mv'])

    # 2. 计算 ts_std_dev(returns * total_mv, 10)
    ts_std_dev_returns_total_mv = ts_std_dev(returns_total_mv, d=10)

    # 3. 计算 ts_decay_linear(ts_std_dev(returns * total_mv, 10), 5)
    ts_decay_linear_std_dev = ts_decay_linear(ts_std_dev_returns_total_mv, d=5)

    # 4. 计算 ts_rank(ts_decay_linear(...), 15)
    part2 = ts_rank(ts_decay_linear_std_dev, d=15)

    # 最终因子值：第一部分减去第二部分
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()