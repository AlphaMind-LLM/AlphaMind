import inspect
import numpy as np
from operators import *

def factor_0383(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(multiply(ts_rank(ts_decay_linear(ts_corr(rank(vol), ts_delta(vwap, 7), 5.0), 10.0), 15.0), 0.7), multiply(ts_rank(ts_decay_linear(ts_arg_max(ts_corr(ts_std_dev(close, 20), sign(ts_delta(amount, 1)), 5.0), 12.0), 8.0), 10.0), 0.3))))
    中文描述: VolPriceMomentum 因子旨在捕捉成交量与价格动能之间的深层协同效应，并结合市场活跃度和波动性，以识别具有持续上涨潜力或即将反转的股票。该因子由两部分组成：第一部分侧重于成交量排名与VWAP短期 Delta 之间的相关性，通过时间衰减和时间序列排名来衡量量价协同的稳定性和趋势的延续性。高排名成交量与VWAP正向变动相关性强的股票可能表明有健康的价格上涨。第二部分则关注收盘价标准差与成交额日变化方向的相关性，通过寻找相关性最大值的出现位置，再进行时间衰减和时间序列排名，以捕捉价格波动与资金流向的一致性对价格动量的影响。最后，将两部分结果加权求和并进行负向排名，使得因子值越高，表示因子值越高，表示量价动能越健康、稳定且可能预示着积极的市场表现。
    """

    # 第一部分: 量价协同与趋势延续 (Weight: 0.7)
    # ts_rank(ts_decay_linear(ts_corr(rank(vol), ts_delta(vwap, 7), 5.0), 10.0), 15.0)

    # 1. 对成交量进行排名
    rank_vol = rank(data['vol'])

    # 2. 计算VWAP的7日变化
    delta_vwap_7 = ts_delta(data['vwap'], d=7)

    # 3. 计算成交量排名与VWAP变化的5日相关性
    corr_vol_vwap_delta = ts_corr(rank_vol, delta_vwap_7, d=5.0)

    # 4. 对相关性进行10日线性衰减加权
    decay_corr_vol_vwap_delta = ts_decay_linear(corr_vol_vwap_delta, d=10.0)

    # 5. 对衰减后的结果进行15日时间序列排名
    ts_rank_part_one = ts_rank(decay_corr_vol_vwap_delta, d=15.0)

    # 6. 第一部分结果乘以权重 0.7
    part_one_weighted = multiply(ts_rank_part_one, 0.7)

    # 第二部分: 价格波动与资金流向一致性 (Weight: 0.3)
    # ts_rank(ts_decay_linear(ts_arg_max(ts_corr(ts_std_dev(close, 20), sign(ts_delta(amount, 1)), 5.0), 12.0), 8.0), 10.0)

    # 1. 计算收盘价的20日标准差
    std_dev_close_20 = ts_std_dev(data['close'], d=20)

    # 2. 计算成交额的1日变化方向 (sign)
    sign_delta_amount_1 = sign(ts_delta(data['amount'], d=1))

    # 3. 计算收盘价标准差与成交额方向的5日相关性
    corr_std_dev_sign_amount = ts_corr(std_dev_close_20, sign_delta_amount_1, d=5.0)

    # 4. 找到过去12天相关性最大值出现的相对位置
    arg_max_corr = ts_arg_max(corr_std_dev_sign_amount, d=12.0)

    # 5. 对位置结果进行8日线性衰减加权
    decay_arg_max_corr = ts_decay_linear(arg_max_corr, d=8.0)

    # 6. 对衰减后的结果进行10日时间序列排名
    ts_rank_part_two = ts_rank(decay_arg_max_corr, d=10.0)

    # 7. 第二部分结果乘以权重 0.3
    part_two_weighted = multiply(ts_rank_part_two, 0.3)

    # 组合两部分并最终计算因子值
    # 1. 加权求和
    combined_result = add(part_one_weighted, part_two_weighted)

    # 2. 对加权求和结果进行排名并取负，使得因子值越高，表示股票表现越好
    factor = multiply(-1, rank(combined_result))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
