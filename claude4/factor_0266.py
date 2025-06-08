import inspect
import numpy as np
from operators import log, ts_delta, rank, subtract, add, ts_corr, ts_std_dev, ts_delay, inverse, ts_max, ts_rank, ts_scale, multiply, ts_min, ts_decay_linear, adv

def factor_0266(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_delta(log(vol), d1)), add(rank(ts_std_dev(close - open, d2)), rank(ts_delay(high, d3))), d4) + (inverse(rank(ts_max(ts_corr(ts_rank(close, d5), ts_rank(low, d5), d6), d7))) * ts_scale(subtract(vwap - ts_delay(vwap, d8), ts_delta(adv(amount, 20), d8_adv_delta)), d9)) + 0.5 * rank(ts_decay_linear(vwap_change_momentum, 10)) - 0.3 * rank(open_price_strength))
    中文描述: 本创新因子“MomentumReversalVolatilityFactor”融合了动量、反转和波动率信号，并加入了基于开盘价相对于近期最低价的强度以及VWAP动量衰减的新元素，以更全面地捕捉市场动态。该因子旨在识别市场情绪变化、价格趋势逆转以及衡量开盘价的相对强势。

    因子设计理念基于以下观察：
    1. 结合成交量的对数变化、日内波动率和高点延迟，这部分延续了对市场异动、价格波动和压力信号的捕捉，但通过取负值，使其更偏向于反转信号。
    2. 引入了增强的VWAP变化信号，即不仅关注VWAP的短期变化，还结合了20日平均成交额的延迟变化，并对其进行标准化处理。这有助于衡量市场中长期资金流向和价格均值回归的潜力，并且通过取其与收盘价/最低价相关性极值的倒数排名相乘，加强了反转效应。
    3. **创新点一（结构创新）**：增加了基于开盘价相对近期最低价的强势指标（`rank((open - ts_min(open, d_open_min)))`），用于衡量开盘价的初始强弱。较高的值可能表示多头力量在开盘时占据优势，预示日内强势或反弹潜力。这部分是对`factor_0094`中开盘价强弱概念的借鉴和简化。
    4. **创新点二（逻辑创新）**：增加了基于VWAP变化动量的线性衰减排名（`rank(ts_decay_linear(vwap_change_momentum, 10))`）。`vwap_change_momentum`定义为`ts_delta(vwap, 1) * ts_corr(close, vol, 5)`，旨在捕捉VWAP变化与量价关系的联动，并通过线性衰减和平滑，识别持续性的VWAP驱动力。

    该因子通过加权组合上述多个维度的信号。当因子值为负时，可能预示着短期内价格有上涨的可能性（即反转看涨）；当因子值为正时，可能预示着短期内价格有下跌的可能性（即反转看跌）。这使得该因子在极端值时可能指示潜在的反转机会。

    **应用场景：**
    1. **短线反转与趋势判断：** 因子值极低可能预示超卖反弹机会，结合开盘价的强势信号，可用于积极的多头开仓；因子值极高可能预示超买回调风险，可用于空头开仓或减仓。
    2. **多因子模型构建：** 作为捕捉短期量价关系、市场波动性、均值回归和开盘价情绪的综合信号，可与其他基本面或趋势因子结合，构建更全面的投资组合。
    3. **市场情绪监控：** 因子各组成部分的动态变化可为市场情绪和资金流向提供洞察。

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
    - `d8_adv_delta`: 计算adv20变化幅度的滞后周期 (默认值: 1)。
    - `d_open_min`: 计算开盘价最低值的周期 (默认值: 12)。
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
    d8_adv_delta = kwargs.get('d8_adv_delta', 1)
    d_open_min = kwargs.get('d_open_min', 12)

    # 第一部分（反转波动率部分，受factor_0235启发）
    log_vol = log(data['vol'])
    delta_log_vol = ts_delta(log_vol, d1)
    rank_delta_log_vol = rank(delta_log_vol, rate=2)

    std_dev_close_open = ts_std_dev(subtract(data['close'], data['open']), d2)
    rank_std_dev_close_open = rank(std_dev_close_open, rate=2)

    delay_high = ts_delay(data['high'], d3)
    rank_delay_high = rank(delay_high, rate=2)

    combined_rank_part1 = add(rank_std_dev_close_open, rank_delay_high)
    corr_part1 = ts_corr(rank_delta_log_vol, combined_rank_part1, d4)

    # 第二部分（增强VWAP均值回归，受factor_0235和factor_0035的adv影响）
    ts_rank_close = ts_rank(data['close'], d5)
    ts_rank_low = ts_rank(data['low'], d5)
    corr_close_low = ts_corr(ts_rank_close, ts_rank_low, d6)
    max_corr_close_low = ts_max(corr_close_low, d7)
    rank_max_corr = rank(max_corr_close_low, rate=2)
    inverse_rank_max_corr = inverse(rank_max_corr)

    # 综合VWAP变化和成交额平均变化
    delta_vwap = subtract(data['vwap'], ts_delay(data['vwap'], d8))
    adv20 = adv(data['amount'], d=20)
    delta_adv20 = ts_delta(adv20, d8_adv_delta)
    combined_vwap_signal = subtract(delta_vwap, delta_adv20) # 进一步结合VWAP变化与ADV变化
    ts_scale_combined_vwap_signal = ts_scale(combined_vwap_signal, d9)

    part2 = multiply(inverse_rank_max_corr, ts_scale_combined_vwap_signal)


    # 第三部分（开盘价相对强势，受factor_0094启发）
    ts_min_open = ts_min(data['open'], d = d_open_min)
    open_price_strength_raw = subtract(data['open'], ts_min_open)
    open_price_strength = rank(open_price_strength_raw, rate=2)

    # 第四部分（VWAP变化动量，受factor_0035和factor_0092启发）
    vwap_delta_1 = ts_delta(data['vwap'], 1)
    # 假设一个短期量价相关性作为动量因子的一部分
    close_vol_corr_short = ts_corr(data['close'], data['vol'], 5)
    vwap_change_momentum_raw = multiply(vwap_delta_1, close_vol_corr_short)
    vwap_change_momentum = ts_decay_linear(vwap_change_momentum_raw, 10)
    rank_vwap_change_momentum = rank(vwap_change_momentum, rate=2)

    # 最终因子组合
    # 原始反转部分取负，表示高值预期下跌
    factor = add(multiply(-1, corr_part1), part2)
    # 叠加开盘价强势因子，如果开盘强势，则增加买入信号（负号表示反转看涨）
    factor = subtract(factor, multiply(0.3, open_price_strength))
    # 叠加VWAP变化动量因子，如果VWAP动量强劲，增加买入信号
    factor = add(factor, multiply(0.5, rank_vwap_change_momentum))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
