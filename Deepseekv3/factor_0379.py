import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_scale, ts_sum, subtract, multiply, ts_corr, add, rank, signed_power, ts_delta, ts_decay_linear, \
    ts_rank, adv, indneutralize


def factor_0379(data, **kwargs):
    """
    数学表达式: ts_scale(add(multiply(rank(ts_corr(ts_delta(add(close, vwap), 3), ts_decay_linear(vol, 7), 5)), signed_power(ts_sum(subtract(high, low), 5), 1.5)), multiply(signed_power(ts_delta(vol, 1), 0.5), ts_rank(ts_corr(indneutralize(close, data['industry']), indneutralize(adv20, data['industry']), 10), 8.0))))
    中文描述: AlphaVolumeFlow因子旨在捕捉短期价格波动与成交量流向的协同效应，以及长期市场宽度与行业资金分布的深层联系。该因子由两部分加权求和并标准化构成。第一部分侧重于价格与成交量的短期共振：计算过去5天内，(收盘价+成交量加权平均价)3日变化量与过去7天成交量线性衰减值的相关性，并进行排名；然后将此排名与过去5天(最高价-最低价)波动幅度累积和的1.5次方相乘。这部分旨在识别短期内由高波动和活跃成交量共同驱动的价格趋势。第二部分则关注成交量异动和价格与资金流向的关系：计算成交量日变化的0.5次方（引入非线性效应，强调成交量爆发），并与行业中性化的收盘价和行业中性化的20日平均成交额（adv20）在过去10天内的相关性排名相乘。这部分旨在捕捉市场更深层次的资金流动和价格的行业中性关系。通过融合不同时间尺度的量价信息、非线性波动信号，以及行业中性化的资金流向，AlphaVolumeFlow期望能更全面、更动态地反映股票的投资价值。应用场景包括：1. 捕捉短期复合动量与资金流向：结合短期价格形态和成交量趋势，识别具有持续动量或资金流入的股票。2. 增强选股策略：作为多因子模型中的高级因子，提高选股的准确性和鲁棒性，特别是对于捕捉资金异动引起的短期机会。3. 市场微观结构分析：深入探索价格波动和成交量行为之间的非线性关联，识别市场中非传统信号。参数：ts_corr中d1为收盘价/vwap变化的周期，d2为成交量衰减计算的周期，corr_d为相关性计算周期；ts_delta中d为价格/成交量变化周期；ts_sum中d为波动幅度累积和周期；indneutralize用于行业中性化处理。
    """

    # 第一部分: 短期价格与成交量的共振
    # 1. 计算 add(close, vwap)
    price_vwap_sum = add(data['close'], data['vwap'])

    # 2. 计算 ts_delta(price_vwap_sum, 3)
    price_delta_3 = ts_delta(price_vwap_sum, d=3)

    # 3. 计算 ts_decay_linear(vol, 7)
    vol_decay_7 = ts_decay_linear(data['vol'], d=7)

    # 4. 计算 ts_corr(price_delta_3, vol_decay_7, 5)
    corr_part1_sub = ts_corr(price_delta_3, vol_decay_7, d=5)

    # 5. 计算 rank(corr_part1_sub)
    rank_corr_part1_sub = rank(corr_part1_sub)

    # 6. 计算 subtract(high, low) (价格波动幅度)
    price_range = subtract(data['high'], data['low'])

    # 7. 计算 ts_sum(price_range, 5)
    sum_price_range = ts_sum(price_range, d=5)

    # 8. 计算 signed_power(sum_price_range, 1.5)
    powered_sum_price_range = signed_power(sum_price_range, 1.5)

    # 9. 计算 multiply(rank_corr_part1_sub, powered_sum_price_range)
    part1_raw = multiply(rank_corr_part1_sub, powered_sum_price_range)

    # 第二部分: 成交量异动和价格与资金流向的关系
    # 1. 计算 ts_delta(vol, 1)
    delta_vol = ts_delta(data['vol'], d=1)

    # 2. 计算 signed_power(delta_vol, 0.5)
    powered_delta_vol = signed_power(delta_vol, 0.5)

    # 3. 行业中性化收盘价
    neutralized_close = indneutralize(data['close'], data['industry'])

    # 4. 计算 adv20
    data['adv20_calc'] = adv(data['amount'], 20)

    # 5. 行业中性化adv20
    neutralized_adv20 = indneutralize(data['adv20_calc'], data['industry'])

    # 6. 计算 ts_corr(neutralized_close, neutralized_adv20, 10)
    corr_part2_sub = ts_corr(neutralized_close, neutralized_adv20, d=10)

    # 7. 计算 ts_rank(corr_part2_sub, 8.0)
    rank_corr_part2_sub = ts_rank(corr_part2_sub, d=8)

    # 8. 计算 multiply(powered_delta_vol, rank_corr_part2_sub)
    part2_raw = multiply(powered_delta_vol, rank_corr_part2_sub)

    # 最终因子: 两部分相加并标准化
    factor = ts_scale(add(part1_raw, part2_raw))

    # 清理中间计算变量
    del data['adv20_calc']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()