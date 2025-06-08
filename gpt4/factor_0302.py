import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_delta, ts_rank, divide, ts_std_dev, ts_min, add, abs, ts_corr, ts_scale

def factor_0302(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_decay_linear(ts_delta(vwap, 5), 10))) * (ts_rank(divide(ts_std_dev(high, 20), add(ts_min(ts_std_dev(close, 20), 5), 1e-6)), 10) / (1 + ts_scale(abs(ts_corr(rank(free_mv), ts_delta(close, 5), 10)), 5)))
    中文描述: MomentumReversalVolatilityConvergence（动量反转波动率收敛）因子旨在捕捉价格动量反转、波动率异常以及资金在不同市值股票中流动引起的协同效应。该因子结合了VWAP的短期趋势、高点波动率与收盘价波动率的相对强度，以及流通市值排名与短期收盘价变化的非线性相关性。其核心思想是，当VWAP显示出价格超跌或上涨动能衰竭的迹象时，结合高点波动率相对于整体波动率的放大效应（可能预示市场情绪极端化），并通过引入流通市值排名与短期价格动量之间的关系进行调节，以识别具有更强、更稳定的反转潜力或趋势延续的股票。因子值越负（越小），可能意味着股票短期内面临较大卖压或买盘枯竭，但若同时伴随流通市值与价格动量之间的特定关系，可能预示资金正在向特定市值区间流动，从而形成买入机会。高因子值则可能预示着短期内存在显著的抛售压力或潜在的趋势延续，适合进行卖出操作。

    具体而言：
    1. `ts_delta(vwap, 5)`: 计算VWAP在5天内的变化，反映短期成交加权价格趋势，捕捉资金的流入或流出方向。
    2. `ts_decay_linear(..., 10)`: 对上述VWAP变化进行10天线性衰减，强调近期变化的重要性，使其对最新资金流向更敏感。
    3. `-1 * rank(...)`: 对衰减后的VWAP变化进行负向排名，高负排名（即值越低）意味着VWAP短期下跌显著或上涨趋缓，预示可能的反转。
    4. `ts_std_dev(high, 20)`: 计算过去20天最高价的标准差，捕捉高点波动性，反映多头情绪或压力的极端变化。
    5. `ts_min(ts_std_dev(close, 20), 5)`: 计算过去20天收盘价标准差在过去5天内的最小值，代表收盘价的稳健波动率下限，用于衡量整体波动率的健康度。添加一个小常数1e-6避免除零。
    6. `divide(ts_std_dev(high, 20), add(ts_min(ts_std_dev(close, 20), 5), 1e-6))`: 高点波动率与稳健收盘价波动率的比值，该比值越高，表示在相对稳定的波动背景下，高点波动更为显著，暗示市场可能存在恐慌或过度乐观情绪（借鉴factor_0202和factor_0283对波动率的运用，并在此基础上创新性结合不同粒度的波动率）。
    7. `ts_rank(..., 10)`: 对上述比值在10天内进行排名，量化其相对强度，排名越高，高点波动率的相对重要性越大。
    8. `rank(free_mv)`: 对流通市值进行排名，以衡量股票在市场中的规模相对位置。这取代了原始因子中`rank(vol)`，引入了规模效应的考量，即资金流向对不同市值股票的影响差异。
    9. `ts_delta(close, 5)`: 计算收盘价在5天内的变化，代表短期价格动量。
    10. `ts_corr(rank(free_mv), ts_delta(close, 5), 10)`: 计算过去10天基于流通市值排名与5日收盘价变化的相关性。衡量不同市值股票的活跃度与价格短期动量之间的关系。强正相关可能意味着资金在某种市值股票中流入并推动价格上涨，反之则可能在下跌时资金流出，反映了资金对不同市值趋势的态度。这部分创新性地引入了流通市值而非成交量与价格动量的相关性，以更好地捕捉不同市值股票的资金偏好和交易行为（参考factor_0186中对total_mv的应用，但这里更侧重free_mv）。
    11. `abs(...)`, `ts_scale(..., 5)`, `1 + ...`: 对流通市值与价格动量相关性的绝对值进行5天标准化，并加1作为分母。这使得强烈的市值-价格偏离（无论是正负相关）对因子产生“抑制”作用，确保该部分为正且避免除零。该结构来源于对先前反馈中分母部分的改进，旨在更有效地调节因子强度，避免异常值对结果造成过大影响。
    
    应用场景：
    *   **捕捉不同市值股票的反转与趋势机会：** 通过融入`free_mv`因子相关性，该因子能更细致地识别在不同市值风格下的超卖或超买机会，例如，是否资金正从大市值流向小市值，或者反之。
    *   **风险预警与情绪指标：** 高点波动率与收盘价波动率的比值结合，可以作为市场恐慌或过度乐观的信号，辅助风险管理。
    *   **高阶量价关系异动监测：** 因子深入挖掘了VWAP、波动性、流通市值和短期价格动量之间的复杂动态，能够识别更微妙的资金流向和市场结构变化，有助于区分真实反转和短暂波动。
    *   **结合宏观环境进行择时：** 在市场风格切换（如大小盘轮动）时期，该因子可能表现更佳，因为它侧重于捕捉不同市值股票的资金偏好和动能变化。
    """

    # Part 1: VWAP动量衰减与排名  (借鉴并改进自前几次反馈的第一部分)
    delta_vwap = ts_delta(data['vwap'], 5)
    decay_linear_vwap = ts_decay_linear(delta_vwap, 10)
    # 负向排名，值越低（越负），因子值越大，指示反转。
    part1 = -1 * rank(decay_linear_vwap)

    # Part 2: 波动率比值与流通市值-价格动量相关性的乘积

    # 2.1 波动率比值部分 (借鉴并改进自前几次反馈的第二部分)
    high_std_dev_20d = ts_std_dev(data['high'], 20)
    close_std_dev_20d = ts_std_dev(data['close'], 20)
    min_close_std_dev_5d = ts_min(close_std_dev_20d, 5)
    # 避免除零，添加小常数
    volatility_ratio = divide(high_std_dev_20d, add(min_close_std_dev_5d, 1e-6))
    ts_rank_volatility_ratio = ts_rank(volatility_ratio, 10)


    # 2.2 流通市值-价格动量相关性调节器 (创新部分，借鉴factor_0186和factor_0283的思路，但聚焦free_mv)
    rank_free_mv = rank(data['free_mv'])
    delta_close_5d = ts_delta(data['close'], 5)
    corr_free_mv_delta_close = ts_corr(rank_free_mv, delta_close_5d, 10)
    
    # 对相关性绝对值进行标准化，并加1作为分母，作为调节器
    # 考虑到相关性可以是负值，取绝对值并标准化后加1，确保分母为正且在0-2之间
    # 强的相关性（无论是正负）会使得分母变大，从而抑制因子值，避免极端情况下的过度交易信号
    regulator_denominator = add(1, ts_scale(abs(corr_free_mv_delta_close), 5))
    
    # 将波动率比值排名除以调节器
    part2 = divide(ts_rank_volatility_ratio, regulator_denominator)
    
    # 最终因子计算：Part1 和 Part2 的乘积
    factor = part1.multiply(part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()