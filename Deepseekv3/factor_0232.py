import inspect
from Deepseekv3.operators import ts_decay_linear, ts_corr, rank, multiply, log, ts_covariance, ts_std_dev

def factor_0232(data, **kwargs):
    """
    数学表达式: (-1 * ts_corr(rank(ts_std_dev(log(volume), 10)), rank(close), 7)) / rank(ts_decay_linear(ts_covariance(rank(high), rank(amount), 5), 10))
    中文描述: 该因子旨在捕捉市场中成交量波动、价格动量与高低价-成交额关系之间的复杂动态。它通过计算交易量对数标准差的排名与收盘价排名的负相关性，并将其除以最高价-成交额排方差的线性衰减排名。该因子综合了参考因子 factor_0001 的成交量-收益率相关性思想、factor_0015 的高低价-成交额关系，以及 factor_0092/factor_0090 中的时间衰减和排名处理。更具体地说，分子部分关注成交量波动与收盘价动量之间的反向关系，负相关性越强，表明在成交量波动较大的情况下，价格出现反转的可能性越高。分母部分则侧重于衡量高价与成交额排名之间协方差的线性衰减排名，这可以看作是衡量价格高位时的资金活跃程度。较低的分母值可能意味着高价位的资金活跃度相对较低或稳定。最终，因子值越高，可能预示着市场存在反转机会，或者某种异动行为。
    应用场景：
    1. 短线反转策略：当因子值较高时，可能预示着短期内价格反转的可能性增大，可作为买入或卖出信号。
    2. 趋势强度判断：因子值较低时，可能表明市场趋势较为稳定，或动量效应延续。
    3. 量价异动识别：通过成交量波动、价格偏离以及高价位资金活跃度的综合考量，识别出潜在的市场异动行为。
    """
    # 分子部分：
    # 1. 计算 log(volume)
    log_volume = log(data['vol'])
    # 2. 计算 ts_std_dev(log(volume), 10)
    std_dev_log_volume = ts_std_dev(log_volume, 10)
    # 3. 计算 rank(ts_std_dev(log(volume), 10))
    rank_std_dev_log_volume = rank(std_dev_log_volume, rate=2)
    # 4. 计算 rank(close) (更改为收盘价排名，而不是日内收益率)
    rank_close = rank(data['close'], rate=2)
    # 5. 计算 ts_corr(rank(ts_std_dev(log(volume), 10)), rank(close), 7)
    corr_result = ts_corr(rank_std_dev_log_volume, rank_close, 7)
    # 6. 计算 -1 * ts_corr(...)
    numerator = multiply(-1, corr_result)

    # 分母部分：
    # 1. 计算 rank(high)
    rank_high = rank(data['high'])
    # 2. 计算 rank(amount)
    rank_amount = rank(data['amount'])
    # 3. 计算 ts_covariance(rank(high), rank(amount), 5)
    covariance_rank_high_rank_amount = ts_covariance(rank_high, rank_amount, 5)
    # 4. 计算 ts_decay_linear(ts_covariance(...), 10)
    decay_linear_covariance = ts_decay_linear(covariance_rank_high_rank_amount, 10)
    # 5. 计算 rank(ts_decay_linear(...))
    denominator = rank(decay_linear_covariance, rate=2)
    
    # 最终因子值
    factor = numerator / denominator

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data