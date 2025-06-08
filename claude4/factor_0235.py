import inspect
import numpy as np
from operators import log, ts_delta, rank, subtract, add, ts_corr, ts_std_dev, ts_delay, inverse, ts_max, ts_rank, ts_scale, multiply

def factor_0235(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_delta(log(vol), d1)), add(rank(ts_std_dev(close - open, d2)), rank(ts_delay(high, d3))), d4) + (inverse(rank(ts_max(ts_corr(ts_rank(close, d5), ts_rank(low, d5), d6), d7))) * ts_scale(subtract(vwap, ts_delay(vwap, d8)), d9)))
    中文描述: 本创新因子“VolPriceVolatilityReversal”旨在捕捉成交量变化、市场整体波动性与均值回归的复合信号。它整合了成交量对数变化与反映市场日内、短期价格波动的两个指标（日内波动幅度和延时最高价）之间的相关性，并结合了近期收盘价与最低价排名相关性极值以及成交量加权平均价变化的标准化。因子设计理念基于以下观察：
    1. 成交量的异常变化（如突然放大）往往伴随着价格的剧烈波动，这可能预示着短期趋势的形成或反转。
    2. 日内价格波动性（收盘价减开盘价的标准差）反映了日内交易的活跃度和不确定性。高波动性可能意味着市场情绪的剧烈变化。
    3. 延时最高价反映了近期市场对高点的认可或市场压力，其变化排名可以辅助判断市场冲高回落或突破的持续性信号。
    4. 收盘价与最低价排名相关性（例如，收盘价与最低价的排名相关性）的极端值，尤其是其最大值的排名，可以作为市场共识与价格下方支撑的衡量，其反向信号可能指示均值回归机会。
    5. 成交量加权平均价（VWAP）的变化幅度（当日VWAP与前d8日VWAP的差值）的标准化处理，有助于衡量这种波动强度，捕捉短期均值回归的潜力。

    该因子由两部分组成，并取负使其成为一个反转型因子：
    第一部分：计算过去d1天成交量（取log以平滑极端值）变化排名的序列与过去d2天日内价格波动（close-open）标准差排名和d3天前最高价排名之和的序列之间的d4天相关性。这部分旨在捕捉成交量和市场波动性的协同效应，其负值可能指示量价背离。
    第二部分：计算过去d6天收盘价排名与最低价排名相关性的d7天最大值的排名，并计算其倒数，然后乘以过去d9天当日VWAP与d8天前VWAP差值的标准化值。这部分引入了类似Alpha0025的量价背离反转信号，同时结合了反映市场波动性的量价排名相关性，以及指示均值回归的市场均价变化量化。

    当因子值为正时，可能预示着短期内价格有下跌的可能性（即反转看跌）；当因子值为负时，可能预示着短期内价格有上涨的可能性（即反转看涨）。这使得该因子在极端值时可能指示潜在的反转机会。

    **应用场景：**
    1. **短线反转策略：** 因子值极高可能预示超买，适合做空或减仓；因子值极低可能预示超卖，适合做多或加仓。
    2. **多因子模型：** 作为捕捉短期量价关系、市场波动性和均值回归的信号，可与其他基本面或趋势因子结合，构建更全面的投资组合。
    3. **异常监测：** 异常大的因子波动可能暗示市场情绪或交易行为的异常，可作为预警信号。

    **参数介绍：**
    - `d1`: 计算成交量差分周期的天数 (默认值: 2)。
    - `d2`: 计算日内价格波动标准差的周期 (默认值: 5)。
    - `d3`: 计算最高价滞后周期的天数 (默认值: 1)。
    - `d4`: 计算第一部分相关性的周期 (默认值: 6)。
    - `d5`: 计算ts_rank内部排名的周期 (默认值: 5)。
    - `d6`: 计算收盘价与最低价相关性的周期 (默认值: 5)。
    - `d7`: 计算量价相关性最大值的周期 (默认值: 3)。
    - `d8`: 计算VWAP变化幅度的滞后周期 (默认值: 1)。
    - `d9`: 计算VWAP变化幅度标准化值的周期 (默认值: 15)。
    """
    # 设置默认参数
    d1 = kwargs.get('d1', 2)
    d2 = kwargs.get('d2', 5)
    d3 = kwargs.get('d3', 1)
    d4 = kwargs.get('d4', 6)
    d5 = kwargs.get('d5', 5)
    d6 = kwargs.get('d6', 5)
    d7 = kwargs.get('d7', 3)
    d8 = kwargs.get('d8', 1)
    d9 = kwargs.get('d9', 15)

    # 第一部分计算
    # log(vol)
    log_vol = log(data['vol'])
    # ts_delta(log(vol), d1)
    delta_log_vol = ts_delta(log_vol, d1)
    # rank(ts_delta(log(vol), d1))
    rank_delta_log_vol = rank(delta_log_vol, rate=2)

    # ts_std_dev(close - open, d2)
    std_dev_close_open = ts_std_dev(subtract(data['close'], data['open']), d2)
    # rank(ts_std_dev(close - open, d2))
    rank_std_dev_close_open = rank(std_dev_close_open, rate=2)

    # ts_delay(high, d3)
    delay_high = ts_delay(data['high'], d3)
    # rank(ts_delay(high, d3))
    rank_delay_high = rank(delay_high, rate=2)

    # add(rank(ts_std_dev(close - open, d2)), rank(ts_delay(high, d3)))
    combined_rank_part1 = add(rank_std_dev_close_open, rank_delay_high)

    # ts_corr(rank(ts_delta(log(vol), d1)), combined_rank_part1, d4)
    corr_part1 = ts_corr(rank_delta_log_vol, combined_rank_part1, d4)

    # 第二部分计算
    # ts_rank(close, d5)
    ts_rank_close = ts_rank(data['close'], d5)
    # ts_rank(low, d5)
    ts_rank_low = ts_rank(data['low'], d5)
    # ts_corr(ts_rank(close, d5), ts_rank(low, d5), d6)
    corr_close_low = ts_corr(ts_rank_close, ts_rank_low, d6)
    # ts_max(ts_corr(ts_rank(close, d5), ts_rank(low, d5), d6), d7)
    max_corr_close_low = ts_max(corr_close_low, d7)
    # rank(ts_max(ts_corr(ts_rank(close, d5), ts_rank(low, d5), d6), d7))
    rank_max_corr = rank(max_corr_close_low, rate=2)
    # inverse(rank(ts_max(...)))
    inverse_rank_max_corr = inverse(rank_max_corr)

    # subtract(vwap, ts_delay(vwap, d8))
    delta_vwap = subtract(data['vwap'], ts_delay(data['vwap'], d8))
    # ts_scale(subtract(vwap, ts_delay(vwap, d8)), d9)
    ts_scale_delta_vwap = ts_scale(delta_vwap, d9)

    # multiply(inverse_rank_max_corr, ts_scale_delta_vwap)
    part2 = multiply(inverse_rank_max_corr, ts_scale_delta_vwap)

    # 最终因子计算
    factor = add(multiply(-1, corr_part1), part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()