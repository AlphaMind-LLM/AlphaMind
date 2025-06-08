import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_rank, ts_corr, ts_delay, ts_delta, log, ts_std_dev, multiply, add, divide

def factor_0350(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_corr(close, ts_delay(vol, 1), 10), 5) * 0.7) + (ts_rank(ts_delta(log(close), 5), 5) * 0.3)) * (1 / (ts_std_dev(returns, 20) + 0.001))
    中文描述: 自适应波动率加权动量因子综合了短期量价关系的排序、短期价格趋势的对数变化排序，并以股票的波动率作为自适应的权重。该因子旨在捕获股票的短期强势或弱势，同时通过波动率进行风险调整。具体来说，它首先计算收盘价与滞后成交量在10天内的相关性并进行5天排名，这部分旨在捕捉量价配合的强度和持续性。其次，它计算收盘价对数在5天内的Δ值并进行5天排名，这部分关注价格的短期趋势。最后，将这两部分加权求和后，乘以收益率20天标准差的倒数，从而使得低波动率股票在因子中的权重更高，高波动率股票的权重更低。
    因子应用场景:
    1. 短期趋势跟踪：因子值较高可能预示着股票具有较强的短期上涨动能，适合短线买入。
    2. 风险调整策略：通过波动率加权，可以更好地识别出在动量持续性和趋势强度方面表现优秀、同时风险相对较低的股票。
    3. 量化选股：可作为多因子模型中的一个组成部分，用于筛选具有稳健上涨潜力和较低波动风险的股票。
    参数:
    - corr_d: ts_corr的窗口期，默认为10
    - ts_rank_d1: 第一个ts_rank的窗口期，默认为5
    - delta_d: ts_delta的窗口期，默认为5
    - ts_rank_d2: 第二个ts_rank的窗口期，默认为5
    - std_dev_d: ts_std_dev的窗口期，默认为20
    - weight1: 第一个子因子的权重，默认为0.7
    - weight2: 第二个子因子的权重，默认为0.3
    - epsilon: 避免除以零的小常数，默认为0.001
    """
    corr_d = kwargs.get('corr_d', 10)
    ts_rank_d1 = kwargs.get('ts_rank_d1', 5)
    delta_d = kwargs.get('delta_d', 5)
    ts_rank_d2 = kwargs.get('ts_rank_d2', 5)
    std_dev_d = kwargs.get('std_dev_d', 20)
    weight1 = kwargs.get('weight1', 0.7)
    weight2 = kwargs.get('weight2', 0.3)
    epsilon = kwargs.get('epsilon', 0.001)

    # 1. 计算 ts_delay(vol, 1)
    delayed_vol = ts_delay(data['vol'], 1)

    # 2. 计算 ts_corr(close, ts_delay(vol, 1), corr_d)
    corr_close_vol = ts_corr(data['close'], delayed_vol, corr_d)

    # 3. 计算 ts_rank(ts_corr(close, ts_delay(vol, 1), corr_d), ts_rank_d1)
    rank_corr = ts_rank(corr_close_vol, ts_rank_d1)

    # 4. 计算 rank_corr * weight1
    weighted_rank_corr = multiply(rank_corr, weight1)

    # 5. 计算 log(close)
    log_close = log(data['close'])

    # 6. 计算 ts_delta(log(close), delta_d)
    delta_log_close = ts_delta(log_close, delta_d)

    # 7. 计算 ts_rank(ts_delta(log(close), delta_d), ts_rank_d2)
    rank_delta_log_close = ts_rank(delta_log_close, ts_rank_d2)

    # 8. 计算 rank_delta_log_close * weight2
    weighted_rank_delta_log_close = multiply(rank_delta_log_close, weight2)

    # 9. 计算 (weighted_rank_corr + weighted_rank_delta_log_close)
    momentum_component = add(weighted_rank_corr, weighted_rank_delta_log_close)

    # 10. 计算 ts_std_dev(returns, std_dev_d)
    std_dev_returns = ts_std_dev(data['returns'], std_dev_d)

    # 11. 计算 (std_dev_returns + epsilon)
    std_dev_returns_plus_epsilon = add(std_dev_returns, epsilon)

    # 12. 计算 1 / (std_dev_returns + epsilon)
    inv_std_dev_returns = divide(1, std_dev_returns_plus_epsilon)

    # 13. 计算 momentum_component * inv_std_dev_returns
    factor = multiply(momentum_component, inv_std_dev_returns)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()