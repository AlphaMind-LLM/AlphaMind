import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, ts_delta, rank, log, signed_power, adv, add, multiply, divide

def factor_0196(data, **kwargs):
    # 参考 factor_0092 和 factor_0025 的相关性与衰减排名思想
    # 参考 factor_0142 的量价结合和反转逻辑

    # 第一部分：捕捉成交量与对数收益率变化的反向相关性
    # 1. 计算对数收盘价的5天差分，表示价格波动速度
    log_close_delta = ts_delta(log(data['close']), 5)
    # 2. 对价格波动速度进行10天排名
    rank_log_close_delta = ts_rank(log_close_delta, 10)
    # 3. 对成交量进行10天排名
    rank_vol = ts_rank(data['vol'], 10)
    # 4. 计算价格波动排名和成交量排名在过去15天的相关性
    corr_price_vol_rank = ts_corr(rank_log_close_delta, rank_vol, 15)
    # 5. 对相关性进行20天线性衰减
    decay_corr = ts_decay_linear(corr_price_vol_rank, 20)
    # 6. 对衰减后的相关性进行7天时间序列排名，并取负，负号参考 factor_0025
    part1 = multiply(-1, ts_rank(decay_corr, 7))

    # 第二部分：捕捉收益率动量与流动性的关系
    # 1. 计算收益率的三次方，放大趋势
    signed_power_returns = signed_power(data['returns'], 3)
    # 2. 对收益率三次方进行10天线性衰减
    decay_signed_power_returns = ts_decay_linear(signed_power_returns, 10)
    # 3. 对衰减后的收益率三次方进行排名
    rank_decay_signed_power_returns = rank(decay_signed_power_returns)
    # 4. 计算20天平均成交额
    adv20 = adv(data['vol'], 20)
    # 5. 对平均成交额进行排名
    rank_adv20 = rank(adv20)
    # 6. 将排名后的衰减收益率三次方除以排名后的平均成交额，参考 factor_0092 的除法结构，并结合 factor_0020 的量价关系
    part2 = divide(rank_decay_signed_power_returns, rank_adv20)

    # 结合两部分
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
