import inspect
import numpy as np
from operators import *

def factor_0127(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(divide(ts_rank(ts_decay_linear(ts_corr(rank(vol), rank(vwap), 7.23), 10.11), 15.67), 2), multiply(ts_rank(ts_decay_linear(ts_arg_max(ts_corr(ts_std_dev(returns, 30), ts_delta(close, 2), 5.43), 18.77), 12.55), 20.33), 0.5))))
    中文描述: VolCorrStability 因子旨在捕捉成交量与成交量加权平均价的相关性、波动性趋势以及价格动量的复合效应，以识别在量价关系和市场活跃度方面表现稳定的股票。该因子由两部分组成：第一部分关注短期成交量与成交量加权平均价的排名相关性，并结合时间衰减和时间序列排名，旨在衡量量价配合的稳定性和趋势的延续性。第二部分则通过计算收益率标准差与价格日差的相关性，找到相关性最大值出现的时间点，再进行时间衰减和时间序列排名，以捕捉波动趋势的变化对价格动量的影响。最后，将两部分经过处理后的结果加权求和后进行排名并取负，使得因子值越高，表示在量价关系、波动性及价格动量方面越稳定且一致。金融意义在于寻找在市场交易活跃度与价格趋势之间具备内在一致性和稳定性的标的。应用场景包括：1. 机构资金追踪：高因子值可能指示有稳定机构资金流入，量价配合良好。2. 组合风险控制：当因子值显著下降时，可能预示着量价背离或波动性增加，需注意风险。3. 市场情绪度量：在不同市场环境下，可以通过该因子衡量投资者对量价关系的认可程度。
    """

    # Factor_0095的元素借鉴: ts_rank, ts_decay_linear, ts_corr, rank, ts_arg_max
    # Factor_0086的元素借鉴: ts_decay_linear, ts_delta, ts_corr, rank, ts_max (虽然这里用的是加权和，但思路是融合不同维度)
    # Factor_0124的元素借鉴: ts_rank(X, d) * (1 + rank(Y)) 的结构，这里改为加权和

    # 第一部分: (ts_rank(ts_decay_linear(ts_corr(rank(vol), rank(vwap), 7.23), 10.11), 15.67) / 2)
    # 1. 计算 rank(vol) 和 rank(vwap)
    rank_vol = rank(data['vol'])
    rank_vwap = rank(data['vwap'])

    # 2. 计算 ts_corr(rank(vol), rank(vwap), 7.23)
    corr_vol_vwap = ts_corr(rank_vol, rank_vwap, d=7.23)

    # 3. 对相关性进行线性衰减加权: ts_decay_linear(..., 10.11)
    decay_corr_vol_vwap = ts_decay_linear(corr_vol_vwap, d=10.11)

    # 4. 对衰减后的结果进行时间序列排名: ts_rank(..., 15.67)
    ts_rank_decay_corr = ts_rank(decay_corr_vol_vwap, d=15.67)

    # 5. 第一部分结果: ts_rank_decay_corr / 2
    part_one = divide(ts_rank_decay_corr, 2)

    # 第二部分: (ts_rank(ts_decay_linear(ts_arg_max(ts_corr(ts_std_dev(returns, 30), ts_delta(close, 2), 5.43), 18.77), 12.55), 20.33) * 0.5)
    # 1. 计算 ts_std_dev(returns, 30) 和 ts_delta(close, 2)
    std_dev_returns = ts_std_dev(data['returns'], d=30)
    delta_close = ts_delta(data['close'], d=2)

    # 2. 计算 ts_corr(ts_std_dev(returns, 30), ts_delta(close, 2), 5.43)
    corr_std_delta = ts_corr(std_dev_returns, delta_close, d=5.43)

    # 3. 找到过去一段时间内相关性最大值出现的位置: ts_arg_max(..., 18.77)
    arg_max_corr_std_delta = ts_arg_max(corr_std_delta, d=18.77)

    # 4. 对位置结果进行线性衰减加权: ts_decay_linear(..., 12.55)
    decay_arg_max = ts_decay_linear(arg_max_corr_std_delta, d=12.55)

    # 5. 对衰减后的结果进行时间序列排名: ts_rank(..., 20.33)
    ts_rank_decay_arg_max = ts_rank(decay_arg_max, d=20.33)

    # 6. 第二部分结果: ts_rank_decay_arg_max * 0.5
    part_two = multiply(ts_rank_decay_arg_max, 0.5)

    # 组合两部分并最终计算因子值
    # 1. 加权求和: add(part_one, part_two)
    combined_result = add(part_one, part_two)

    # 2. 对加权求和结果进行排名并取负
    factor = multiply(-1, rank(combined_result))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
