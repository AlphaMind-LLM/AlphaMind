import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_scale, ts_sum, subtract, multiply, ts_corr, add, rank, signed_power, ts_delta, ts_decay_linear, ts_std_dev, ts_rank, adv


def factor_0330(data, **kwargs):
    """
    数学表达式: ts_scale(add(multiply(rank(ts_corr(ts_delta(add(close, open), 5), ts_decay_linear(vol, 15), 10)), signed_power(ts_sum(subtract(high, low), 7), 2)), multiply(ts_corr(rank(vwap), ts_corr(ts_rank(vwap, 3.60973), ts_rank(adv150, 9.18637), 14.6644), 5), signed_power(ts_std_dev(returns, 15), 3))))
    中文描述: AlphaTrendMomentum因子旨在捕捉多时间尺度、多维度量价动量与趋势反转信号。该因子由两部分加权求和并标准化构成。第一部分侧重于短期趋势与成交量的协同效应：计算过去10天内，(收盘价+开盘价)5日变化量与过去15天成交量线性衰减值的相关性，并进行排名；然后将此排名与过去7天(最高价-最低价)波动幅度累积和的平方相乘。这部分旨在识别短期内由高波动和成交量共同驱动的价格趋势。第二部分则关注长期价量关系和波动率：计算过去5天内，加权平均价(vwap)排名与因子0078中vwap和adv150相关性排名之间的相关性；然后将此结果与过去15天收益率标准差的三次方相乘。这部分旨在捕捉市场深层结构与波动率的非线性联系。通过融合不同时间尺度的动量信息、基于价格幅度的波动信号，以及借鉴现有因子中的稳健量价关系，AlphaTrendMomentum期望能更全面、更动态地反映股票的投资价值。应用场景包括：1. 捕捉复合动量与潜在反转：结合短期价格形态和长期量价趋势，识别具有持续动量或即将反转的股票。2. 增强选股策略：作为多因子模型中的高级因子，提高选股的准确性和鲁棒性。3. 市场微观结构分析：深入探索价格波动和成交量行为之间的非线性关联，识别市场中非传统信号。4. 风险预警：因子值的异常波动可能预示市场情绪或股票内在价值的剧烈变化。
    """

    # 第一部分: 短期趋势与成交量的协同效应
    # 1. 计算 ts_delta(add(close, open), 5)
    price_sum = add(data['close'], data['open'])
    price_delta_5 = ts_delta(price_sum, d=5)

    # 2. 计算 ts_decay_linear(vol, 15)
    vol_decay_15 = ts_decay_linear(data['vol'], d=15)

    # 3. 计算 ts_corr(price_delta_5, vol_decay_15, 10)
    corr_part1_sub = ts_corr(price_delta_5, vol_decay_15, d=10)

    # 4. 计算 rank(corr_part1_sub)
    rank_corr_part1_sub = rank(corr_part1_sub)

    # 5. 计算 subtract(high, low) (价格波动幅度)
    price_range = subtract(data['high'], data['low'])

    # 6. 计算 ts_sum(price_range, 7)
    sum_price_range = ts_sum(price_range, d=7)

    # 7. 计算 signed_power(sum_price_range, 2)
    powered_sum_price_range = signed_power(sum_price_range, 2)

    # 8. 计算 multiply(rank_corr_part1_sub, powered_sum_price_range)
    part1_raw = multiply(rank_corr_part1_sub, powered_sum_price_range)

    # 第二部分: 长期价量关系和波动率
    # 1. 计算 rank(vwap)
    rank_vwap = rank(data['vwap'])

    # 2. 计算 adv150 (需要使用adv函数来计算)
    data['adv150_calc'] = adv(data['vol'], 150)

    # 3. 计算 ts_rank(vwap, 3.60973) (取整到4)
    ts_rank_vwap_078 = ts_rank(data['vwap'], d=4)

    # 4. 计算 ts_rank(adv150, 9.18637) (取整到9)
    ts_rank_adv150_078 = ts_rank(data['adv150_calc'], d=9)

    # 5. 计算 ts_corr(ts_rank(vwap, 3.60973), ts_rank(adv150, 9.18637), 14.6644) (取整到15)
    corr_078_term = ts_corr(ts_rank_vwap_078, ts_rank_adv150_078, d=15)

    # 6. 计算 ts_corr(rank(vwap), corr_078_term, 5)
    corr_part2_sub = ts_corr(rank_vwap, corr_078_term, d=5)

    # 7. 计算 ts_std_dev(returns, 15)
    std_dev_returns_15 = ts_std_dev(data['returns'], d=15)

    # 8. 计算 signed_power(std_dev_returns_15, 3)
    powered_std_dev_returns = signed_power(std_dev_returns_15, 3)

    # 9. 计算 multiply(corr_part2_sub, powered_std_dev_returns)
    part2_raw = multiply(corr_part2_sub, powered_std_dev_returns)

    # 最终因子: 两部分相加并标准化
    factor = ts_scale(add(part1_raw, part2_raw))

    # 清理中间计算变量
    del data['adv150_calc']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()