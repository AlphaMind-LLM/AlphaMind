import inspect
import numpy as np
from operators import rank, ts_delta, ts_corr, ts_std_dev, add, subtract, multiply, divide

def factor_0226(data, **kwargs):
    # 1. 计算短期VWAP动量反转 (Component A)
    # ts_delta(vwap, 5)
    vwap_delta_5 = ts_delta(data['vwap'], d=5)
    # rank(vwap_delta_5)
    comp_A = rank(vwap_delta_5, rate=2)

    # 2. 计算收益与成交额相关性 (Component B)
    # ts_corr(returns, amount, 10)
    returns_amount_corr_10 = ts_corr(data['returns'], data['amount'], d=10)
    # multiply(returns_amount_corr_10, 0.5)
    comp_B = multiply(returns_amount_corr_10, 0.5)

    # 3. 计算归一化日内波动率 (Component C)
    # divide(subtract(high, low), close)
    normalized_daily_range = divide(subtract(data['high'], data['low']), data['close'])
    # ts_std_dev(normalized_daily_range, 10)
    std_dev_normalized_range_10 = ts_std_dev(normalized_daily_range, d=10)
    # rank(std_dev_normalized_range_10)
    comp_C = rank(std_dev_normalized_range_10, rate=2)

    # 组合因子: (-1 * rank(comp_A + comp_B)) / comp_C
    # sum_component_AB = add(comp_A, comp_B)
    # rank_sum_component_AB = rank(sum_component_AB, rate=2)
    # numerator = multiply(-1, rank_sum_component_AB)

    # 更简洁的写法，直接在表达式中进行加减乘除
    # Numerator: rank(add(comp_A, comp_B)) * -1
    numerator_core = add(comp_A, comp_B)
    numerator = multiply(-1, rank(numerator_core, rate=2))

    # Denominator: comp_C (already ranked)
    denominator = comp_C

    # Final factor: numerator / denominator
    # Handle potential division by zero or very small numbers in denominator_ranked.
    # Add a small epsilon to the denominator to prevent division by zero.
    # A small constant added to the denominator to prevent division by zero or extreme values.
    factor = divide(numerator, add(denominator, 1e-6))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()