import inspect
import numpy as np
from operators import *

def factor_0353(data, **kwargs):
    """
    数学表达式: (-1 * rank(multiply(ts_rank(ts_corr(close, ts_std_dev(vol, 15), 5), 7), divide(1, add(ts_max(subtract(high, low), 10), 0.001))))) + (-1 * rank(add(rank(ts_decay_linear(divide(ts_corr(open, ts_delta(vwap, 3), 7), adv(vol, 20)), 9)), ts_rank(ts_decay_linear(indneutralize(vwap, IndClass.industry), 10), 15)))))
    中文描述: VolWeightedPriceMomentumAlpha 因子旨在捕捉短期价格动量、日内波动、成交量波动与行业中性化开盘价趋势之间的复杂关系，并识别这些多维度信息的聚合效应。该因子由两部分加和后取负排名构成。第一部分衡量价格与成交量波动性的相关性，并将其除以日内波动幅度的最大值，再进行时间序列排名，以捕捉价格波动与成交量配合的有效性以及日内波动的强度。这部分借鉴了factor_0295和上次生成因子的元素。第二部分是开盘价与VWAP变化相关性与平均成交额比值的线性衰减的时间序列排名，同时纳入了行业中性化VWAP线性衰减的排名，以反映更纯粹的资金流向趋势。这部分融合了factor_0088、factor_0124、factor_0295和factor_0065中对VWAP、开盘价、成交量和行业中性化处理的思考。最终，因子值取负排名，使得高因子值代表短期内价格动量得到成交量和日内波动的支撑，并且开盘价在行业中性化后的趋势呈现出健康的资金流向，预示着股票具有较强的趋势延续性或潜在的估值修复。应用场景包括：1. 趋势跟踪策略：寻找短期动量与长期趋势结合，同时量价配合良好的股票。2. 市场情绪量化：通过结合价格、成交量和行业中性化数据，更全面地反映市场对特定股票的情绪。3. 多因子模型构建：作为一个捕捉复合市场信号的因子，与其他互补因子结合使用，提升选股模型的准确性。
    """

    # 第一部分：价格与成交量波动性相关性 / 日内波动幅度最大值
    # （为解决上次的逻辑矛盾，此部分设计为：当信号好时，其值更大，方便后续取排名并取负）
    # 1. 计算 ts_corr(close, ts_std_dev(vol, 15), 5)
    corr_close_std_vol = ts_corr(data['close'], ts_std_dev(data['vol'], d=15), d=5)

    # 2. 计算 (high - low)
    high_minus_low = subtract(data['high'], data['low'])

    # 3. 计算 ts_max(subtract(high, low), 10) + 0.001 （分母）
    #    这次将分母设为倒数，使得大的日内波动（趋势爆发信号）导致该部分值增大，而不是减小。
    #    逻辑修改为：日内波动越大，越能支撑动量，因此分母应该变小或取倒数
    #    这里将其取倒数，即 (1 / (ts_max + 0.001))，这样在ts_max较大时，1/ts_max较小，在最终乘以-1 rank时，数值会变大，符合预期。
    inverted_ts_max_high_low = divide(1, add(ts_max(high_minus_low, d=10), 0.001))

    # 4. 将量价相关性乘以日内波动倒数，并进行7天时间序列排名
    part1_intermediate = multiply(corr_close_std_vol, inverted_ts_max_high_low)
    part1 = ts_rank(part1_intermediate, d=7)


    # 第二部分：开盘价与VWAP变化相关性 / 平均成交额的线性衰减排名 + 行业中性化VWAP线性衰减排名
    # 这部分从上次的复杂乘法改为加法结构，并简化了权重，使其逻辑更直接，避免嵌套混乱。
    # 1. 计算 ts_corr(open, ts_delta(vwap, 3), 7)
    corr_open_delta_vwap = ts_corr(data['open'], ts_delta(data['vwap'], d=3), d=7)

    # 2. 计算 adv(vol, 20)
    adv_vol_20 = adv(data['vol'], d=20)

    # 3. 计算 divide(corr_open_delta_vwap, adv_vol_20) 并线性衰减后排名
    # 同样地，这里将流动性作为分母，意味着流动性越低，此项值越大，有助于捕捉在低流动性下的异动。
    # 若希望捕捉流动性好的情况，则应将adv_vol_20作为乘数或放在分子，此处维持上次的假设。
    decay_rank_open_vwap_adv = rank(ts_decay_linear(divide(corr_open_delta_vwap, adv_vol_20), d=9))

    # 4. 计算 indneutralize(vwap, IndClass.industry) 的线性衰减排名
    # 引入 factor_0088 和 factor_0065 对 vw_ap 的行业中性化和线性衰减的应用
    ind_neutralize_vwap = indneutralize(data['vwap'], data['industry'])
    ts_decay_linear_ind_vwap = ts_decay_linear(ind_neutralize_vwap, d=10)
    ts_rank_decay_ind_vwap = ts_rank(ts_decay_linear_ind_vwap, d=15)

    # 5. 加和两部分
    part2_sum = add(decay_rank_open_vwap_adv, ts_rank_decay_ind_vwap)
    part2 = rank(part2_sum)

    # 最终因子值：两部分加和后取负排名
    # 由于上面我们重新调整了part1和part2的贡献方向，使得“好”的信号对应更大的值。
    # 所以，将两部分加和后直接取负排名，以使得在最终因子值上，“好”的信号对应更大的绝对值。
    factor = multiply(-1, add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
