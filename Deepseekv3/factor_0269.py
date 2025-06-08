import inspect
import os
import sys
pd = __import__('pandas')
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_decay_linear, ts_corr, ts_rank, ts_delta, divide, multiply, subtract, ts_delay

def factor_0269(data, **kwargs):
    # 参考 factor_0133 中的 ts_decay_linear 和 ts_corr
    # 参考 factor_0046 中的 rank 和 divide
    # 参考 factor_0050 中的 ts_delay
    # 参考 factor_0094 中的 ts_rank 和 ts_min (虽然这里不直接用 ts_min，但其思路由此而来)

    # 1. 计算高低价相关性衰减的倒数排序
    # ts_corr(data['high'], data['low'], 10) 衡量高低价波动的一致性
    corr_high_low = ts_corr(data['high'], data['low'], d=10)
    # ts_decay_linear 对相关性进行线性衰减处理
    decay_corr_high_low = ts_decay_linear(corr_high_low, d=5)
    # divide(1, ...) 取倒数，意味着相关性越低（波动越大），倒数越大
    inv_decay_corr = divide(1, decay_corr_high_low)
    # rank 对其进行排序
    rank_inv_decay_corr = rank(inv_decay_corr)

    # 2. 计算成交量日间变化的动量
    # ts_delta(data['vol'], 1) 计算日成交量变化
    delta_vol = ts_delta(data['vol'], d=1)

    # 3. 计算短期价格反转的趋势度
    # ts_delay(data['close'], 10) 10天前收盘价
    close_delay_10 = ts_delay(data['close'], d=10)
    # subtract 计算价格反转的幅度
    price_reversal_magnitude = subtract(close_delay_10, data['close'])
    # ts_rank 对反转幅度进行时间序列排名
    ts_rank_price_reversal = ts_rank(price_reversal_magnitude, d=7)

    # 4. 综合因子计算: (rank_inv_decay_corr * delta_vol) - ts_rank_price_reversal
    term1 = multiply(rank_inv_decay_corr, delta_vol)
    factor = subtract(term1, ts_rank_price_reversal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
