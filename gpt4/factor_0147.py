import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_rank, multiply, log, ts_std_dev, divide, subtract

def factor_0147(data, **kwargs):
    """
    数学表达式: (-1 * multiply(ts_rank(ts_decay_linear(ts_corr(rank(multiply(returns, vol)), log(vwap)), 15), 20), ts_rank(ts_std_dev(divide(subtract(high, low), close), 30), 10)))
    中文描述: 本因子旨在捕捉市场在价格动量、成交量变化以及波动性趋势中的复合信号。其核心思想是，将股价日内动量与成交量放大结合，再以成交量加权平均价的对数变化作为辅助判断，并通过长期波动率的排名来评估市场风险。具体计算步骤如下：首先，计算日收益率与成交量的乘积，并对其进行截面排名，以捕捉价格和成交量的短期爆发力。接着，将这个排名结果与成交量加权平均价的自然对数变化进行20天的相关性分析，并施加15天的线性时间衰减，最后计算其在20天内的时间序列排名。同时，计算日内高低价差占收盘价的比例（作为波动率衡量），并在30天内计算其标准差，再进行10天内的时间序列排名。最后，将上述两部分的排名结果相乘，并取负数。因子值越小（负值绝对值越大）可能意味着市场存在较强的下跌动能和不确定性，例如价格下跌量增加，或波动率持续走高；反之，因子值越大（负值绝对值越小），可能预示着市场上行潜力与波动性趋于稳定。该因子可应用于趋势跟踪和反转交易策略。
    """
    # 1. 计算日收益率与成交量的乘积
    returns_vol_product = multiply(data['returns'], data['vol'])

    # 2. 对乘积进行截面排名
    rank_returns_vol = rank(returns_vol_product)

    # 3. 计算vwap的自然对数
    log_vwap = log(data['vwap'])

    # 4. 计算rank_returns_vol与log_vwap过去20天的相关性
    corr_rank_vol_log_vwap = ts_corr(rank_returns_vol, log_vwap, 20)

    # 5. 对相关性进行15天线性衰减
    decay_corr = ts_decay_linear(corr_rank_vol_log_vwap, 15)

    # 6. 对衰减后的相关性在过去20天进行时间序列排名
    ts_rank_decay_corr = ts_rank(decay_corr, 20)
    
    # 7. 计算日内高低价差占收盘价的比例作为波动率衡量
    daily_range_ratio = divide(subtract(data['high'], data['low']), data['close'])
    
    # 8. 计算日内波动率比例在过去30天内的标准差
    std_dev_volatility = ts_std_dev(daily_range_ratio, 30)

    # 9. 对标准差在过去10天进行时间序列排名
    ts_rank_std_dev_volatility = ts_rank(std_dev_volatility, 10)

    # 10. 将两个排名结果相乘
    factor_pre = multiply(ts_rank_decay_corr, ts_rank_std_dev_volatility)

    # 11. 取负数
    factor = multiply(-1, factor_pre)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()