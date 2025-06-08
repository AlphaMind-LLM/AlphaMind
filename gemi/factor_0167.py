import inspect
import numpy as np
from operators import divide, subtract, add, rank, ts_rank, ts_corr, ts_sum, ts_decay_linear, adv, multiply, ts_std_dev

def factor_0167(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(multiply(ts_rank(divide(subtract(close, open), add(subtract(high, low), 0.001)), 5), (1 + rank(ts_corr(ts_sum(returns, 60), rank(ts_decay_linear(divide(vol, adv(vol, 20)), 9)), 10)))), divide(ts_sum(multiply(rank(vwap), ts_corr(vol, close, 5)), 20), ts_std_dev(vwap, 20)))))
    中文描述: PriceMomentumVolatilityTrendSynergy旨在捕捉短期价格动能、长期波动趋势与资金流向的综合协同效应。该因子结合了日内价格能量、超长期收益率趋势与成交量价关系，以及VWAP与成交量/收盘价相关性，以识别市场中具有强大多维度共振信号的股票。其核心思想是：1. **短期价格能量与长期趋势协同**：计算日的“价格能量比”（收盘价-开盘价 / (最高价-最低价+0.001)），并对其进行5日时间序列排名，强调日内动能。同时，计算过去60天收益率之和与过去20天平均成交额加权线性衰减排名之间的10日相关性，该相关性再进行排名并加1，用于捕捉长期趋势与成交量活跃度的共振。两者相乘，形成对短期爆发力和长期趋势的综合考量。2. **VWAP与量价相关性趋势**：计算成交量加权平均价（VWAP）的排名，并与成交量和收盘价的5日相关性进行乘积，再计算其20日总和，并除以20日VWAP标准差。这部分旨在识别VWAP与交易量、收盘价之间的短期关系及其长期稳定性。3. **多维度协同效应排名**：将上述两部分的结果相加，并对其进行整体排名，最后取负。取负操作旨在使因子值越高代表综合信号越强，预示着潜在的超额收益。高因子值代表短期价格强势、长期趋势健康且得到资金流与成交量有效验证的股票。
    应用场景：1. **趋势增强策略**：寻找短期内具有正面价格动能，且长期趋势和资金流支持的股票，以增强趋势跟随策略的效果。2. **量价共振识别**：识别价格、成交量和VWAP之间形成积极共振的交易机会。3. **多因子模型核心组件**：作为综合多因子模型中的一个关键组成部分，提供包含日内、短期和长期多时间粒度的信息，以提高选股和资产配置的准确性。
    """

    # 部分1: 短期价格能量与长期趋势协同 (借鉴 factor_0124 思想并进行调整)
    # 1.1 计算价格能量比: (close - open) / ((high - low) + .001)
    close_minus_open = subtract(data['close'], data['open'])
    high_minus_low_plus_001 = add(subtract(data['high'], data['low']), 0.001)
    price_energy_ratio = divide(close_minus_open, high_minus_low_plus_001)

    # 1.2 对价格能量比进行5日时间序列排名
    ts_rank_price_energy = ts_rank(price_energy_ratio, d=5)

    # 1.3 计算过去60天收益率之和 (缩短周期以捕捉更近期的趋势，原为250天)
    ts_sum_returns_60 = ts_sum(data['returns'], d=60)

    # 1.4 计算过去20天平均成交额 (adv20)
    adv20_vol = adv(data['vol'], d=20)

    # 1.5 计算 (volume / adv20) 的线性衰减排名
    volume_over_adv20 = divide(data['vol'], adv20_vol)
    rank_ts_decay_linear_volume_adv20 = rank(ts_decay_linear(volume_over_adv20, d=9))

    # 1.6 计算ts_sum_returns_60与rank_ts_decay_linear_volume_adv20的10日相关性
    corr_long_trend_volume = ts_corr(ts_sum_returns_60, rank_ts_decay_linear_volume_adv20, d=10)

    # 1.7 对相关性结果进行排名并加1
    rank_corr_long_trend_volume = add(1, rank(corr_long_trend_volume))

    # 1.8 将短期价格能量的排名与长期趋势及成交量关系的排名进行乘积
    part1 = multiply(ts_rank_price_energy, rank_corr_long_trend_volume)

    # 部分2: VWAP与量价相关性趋势 (借鉴 factor_0026, factor_0158 思想并进行调整)
    # 2.1 计算 rank(vwap) 与 ts_corr(vol, close, 5) 的乘积
    # 使用 VWAP 排名与成交量和收盘价相关性的乘积来捕捉更精细的资金流信号
    vwap_rank = rank(data['vwap'])
    vol_close_corr = ts_corr(data['vol'], data['close'], d=5)
    vwap_corr_product = multiply(vwap_rank, vol_close_corr)

    # 2.2 计算其20日总和 (捕捉更长期一点的累计效应)
    ts_sum_vwap_corr_product = ts_sum(vwap_corr_product, d=20)

    # 2.3 计算20日VWAP标准差，对累计值进行标准化，去除波动性影响
    ts_std_dev_vwap_20 = ts_std_dev(data['vwap'], d=20)

    # 2.4 计算 VWAP与量价相关性趋势 部分因子值
    # 避免除以零的情况（虽然ts_std_dev通常不会是零，但加上一个小常数提高鲁棒性）
    part2 = divide(ts_sum_vwap_corr_product, add(ts_std_dev_vwap_20, 1e-6))

    # 整体因子: 将两部分结果相加，并进行排名，最后取负
    # 将两个不同维度的信号进行叠加，再进行整体排名，以捕捉协同效应
    combined_result = add(part1, part2)
    factor = multiply(-1, rank(combined_result))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
