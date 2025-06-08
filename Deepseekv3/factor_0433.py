import inspect
from Deepseekv3.operators import rank, ts_corr, ts_delta, ts_std_dev, ts_rank, ts_decay_linear, ts_arg_max, multiply

def factor_0433(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_corr(rank(ts_delta(close, 5)), ts_std_dev(vwap, 20), 10))) * ts_rank(ts_decay_linear(ts_arg_max(ts_corr(rank(open), rank(volume), 15), 10), 5), 15)
    中文描述: 该创新因子结合了短期价格动量、成交量加权平均价(VWAP)的波动性以及开盘价与成交量的关联性，旨在捕捉市场情绪的深层次变化和资产固有的波动特性，并对其进行反向操作。因子分为两部分：

    1. **短期动量与VWAP波动性相关性**: 首先计算过去5天收盘价变化的排序，以及过去20天VWAP的标准差，然后计算这两者在过去10天内的相关性，并对结果取反后进行排序。这部分试图捕捉价格短期变化与成交密集区域波动之间的关系，高负相关性可能指示市场情绪的剧烈波动或潜在的反转。
    2. **开盘价与成交量相关性衰减位置的排序**: 计算开盘价和成交量的排序，并计算它们在过去15天的相关性；接着，找出过去10天相关性最大值出现的时间位置；然后对该位置进行5天的线性衰减处理；最后，对此衰减后的结果进行过去15天的排名。这部分旨在衡量市场在开盘时段的情绪驱动与交易活跃度之间的关系，以及其持续性和极端性。

    最后，将两部分的结果相乘，并对最终因子值取负，以产生反向操作信号。该因子适用于捕捉市场短期情绪反转、价格波动性特征以及开盘时段的市场行为异常情况。旨在修正上次因子IC不足的问题，通过引入更复杂且多维的量价关系和时间序列特性，期望能从不同角度捕捉市场信号。

    **应用场景**:
    *   **短期反转与波动性策略**: 当因子值较低（负向较大）时，可能预示着短期价格过度波动或情绪驱动的回调机会，可考虑买入。当因子值较高（正向较大）时，可能指示价格过度上涨或波动率收敛，可考虑卖出。
    *   **情绪指标**: 因子结合了排序、相关性、衰减和波动率等多种操作，能够有效过滤市场噪音，提炼出更纯粹的情绪信号。
    *   **风险管理**: 因子值的剧烈变动可作为市场异常或潜在风险的预警信号。
    """
    # 第一部分：短期动量与VWAP波动性相关性
    # 1. 计算 ts_delta(close, 5)
    delta_close = ts_delta(data['close'], d=5)
    # 2. 计算 rank(ts_delta(close, 5))
    rank_delta_close = rank(delta_close)

    # 3. 计算 ts_std_dev(vwap, 20)
    std_dev_vwap = ts_std_dev(data['vwap'], d=20)

    # 4. 计算 ts_corr(rank(ts_delta(close, 5)), ts_std_dev(vwap, 20), 10)
    corr_momentum_volatility = ts_corr(rank_delta_close, std_dev_vwap, d=10)

    # 5. 计算 rank(ts_corr(...)) 并乘以 -1
    part1 = multiply(-1, rank(corr_momentum_volatility))

    # 第二部分：开盘价与成交量相关性衰减位置的排序
    # 1. 计算 rank(open)
    rank_open = rank(data['open'])

    # 2. 计算 rank(volume)
    rank_volume = rank(data['vol'])

    # 3. 计算 ts_corr(rank(open), rank(volume), 15)
    corr_open_volume = ts_corr(rank_open, rank_volume, d=15)

    # 4. 计算 ts_arg_max(ts_corr(...), 10)
    arg_max_corr = ts_arg_max(corr_open_volume, d=10)

    # 5. 计算 ts_decay_linear(ts_arg_max(...), 5)
    decay_linear_arg_max = ts_decay_linear(arg_max_corr, d=5)

    # 6. 计算 ts_rank(ts_decay_linear(...), 15)
    part2 = ts_rank(decay_linear_arg_max, d=15)

    # 最终因子：两部分的乘积
    factor = multiply(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
